# Birleşik Top ve Oyuncu Takibi Teknik Tasarımı

Bu belge, `Soccer_Analyzer` projesinde **Oyuncu Takibi (`Track-in-3D`)** ve **Top Takibi (`Ball3DUKF + OfflineBallIMM`)** hatlarının tek bir optimize edilmiş çok-kameralı mimaride nasıl birleştirildiğini, yapılan matematiksel/sistem optimizasyonlarını ve Modal A100 üzerinde ölçülen sonuçları özetler.

---

## 1. Genel Mimari

Top ve oyuncu tespiti **aynı YOLO26s modelini** (`{0: "ball", 1: "player"}`, giriş çözünürlüğü `3072×1728`, yerel koordinat uzayı `3840×2160`) paylaşır. Bu sayede üretim hattında **iki kamera için tek GPU çıkarım geçişi** yapılır ve oyuncu tespiti için sıfır ek GPU çıkarım maliyeti oluşur.

```mermaid
flowchart LR
    V1["CAM1 4K MP4\n3840x2160 @ 25fps"] --> NV["NVDEC GPU Decode\nPyNvVideoCodec RGBP"]
    V2["CAM2 4K MP4\n+20ms sync lock"] --> NV
    NV --> PREP["GPU Bilinear Resize\n3072x1728 FP16"]
    PREP --> TRT["TensorRT FP16 batch=1\nsmall.engine (cls 0+1)"]
    TRT --> SPLIT["4K Kutu Ölçekleme (x1.25)\nBall >= 0.50 | Player >= 0.22"]
    SPLIT -->|"mp.Queue (spawn, GIL'siz)"| P3D["Oyuncu Track-in-3D\nviews_from_raw_boxes -> cluster_frame\n-> IMM-UKF -> RTS -> 3B Stitching"]
    SPLIT --> B_IN["Top Gözlemleri +\nStereo Seed"]
    P3D -->|"3B Oyuncu Konumları"| BALL["Oyuncu-Farkındalıklı Top Takibi\nBall3DUKF + 3B Fizik-ORU\n+ 4 Çekirdek OfflineBallIMM + Refit"]
    B_IN --> BALL
    P3D --> OUT["Birleşik 3B Çıktı &\n3 Panelli HD Video"]
    BALL --> OUT
```

### Temel Tasarım İlkeleri
- **Açık kamera kalibrasyonu ve yerel piksel uzayı:** Tüm tespit kutuları ve yeniden-projeksiyonlar kaynağın `3840×2160` piksel uzayında ve orijinal zaman tabanında saklanır (`assets/calibration/adjusted/cameras.json`).
- **2B yerel oyuncu takipçisi (`LocalPlayerTracker`) yok:** `Track-in-3D` kamera-yerel 2B takip kimliklerini kullanmaz; ham YOLO kutuları yalnızca `remove_merged_boxes` süzgecinden geçerek doğrudan 3B kümelemeye girer (`views_from_raw_boxes`).
- **GIL'siz GPU/CPU paralelliği:** GPU çıkarımı (NVDEC + TensorRT) ana süreçte akarken, `Track-in-3D` ayrı bir `spawn` OS sürecinde kareleri eşzamanlı işler. Ardından topun çevrimdışı episode'ları `ProcessPoolExecutor` ile 4 çekirdeğe dağıtılır.

---

## 2. Geometri Katmanı ve Fiziksel Duvar Sınırları

### Kamera Geometrisi Önbellekleme (`src/soccer_analyzer/geometry/__init__.py`)
Statik kameralar için her projeksiyonda tekrar hesaplanan matrisler `Camera.__post_init__` içinde bir kez hesaplanıp önbelleklenir:
- `R`, `R_T`, `t`, `_rvec` (`cv2.Rodrigues`), `_cam_to_world`, `_camera_center_world`, `_projection_norm`, `_projection`.
- Vektörel toplu işlemler: `reproject_points(camera_id, xyz_array)` ve `undistort_image_points(camera_id, xy_array)`.

### Beyaz Saha Çizgileri vs Fiziksel Duvarlar (`assets/scenes/futsal_final_v1/scene.json`)
Halı sahada top beyaz çizgilerin dışındaki kaçış alanına çıkıp fiziksel duvarlara/ağlara çarpabilir:
- **Beyaz çizgiler (`field_points`):** `x ∈ [-0.08, 42.25] m`, `y ∈ [-0.05, 23.33] m`
- **Fiziksel duvar/kale sınırları (`wall_goal_points`):** `x ∈ [-1.67, 43.30] m`, `y ∈ [-0.94, 24.44] m`

`unified.load_wall_bounds(scene.json)` bu gerçek duvar sınırlarını okuyarak hem `Ball3DUKF` sınır kırpmasına (`wall_bounds_xy`) hem de çevrimdışı bumerang korumasına aktarır. Böylece top beyaz çizgi dışındaki gerçek alanda serbestçe takip edilirken, duvar dışına taşan imkânsız sapmalar engellenir.

---

## 3. Oyuncu Takibi (`Track-in-3D`)

### 3 Aşamalı Akış
1. **Aşama 1 — Kare İçi 2B→3B Kümeleme (`player_tracking/multiview.py`):**
   - `views_from_raw_boxes`: Ham YOLO kutularını `remove_merged_boxes` ile temizleyip `View` nesnelerine dönüştürür.
   - `cluster_frame`: Her iki kameradaki kutuları kare içi önbellekli (`_cache`) ışın/kovaryans projeksiyonuyla yere izdüşürür; kapalı-form 2×2 ışın üçgenlemesi + Mahalanobis maliyeti + Macar atamasıyla stereo çiftleri (`Detection3D`) oluşturur.
   - **Uzak kamera hayalet bastırma (`_is_far_camera_phantom`):** Eşleşmeyen tek-kamera kutusu, yakındaki kameranın görebildiği bir stereo tespitin `≤ 1.25 m` yakınındaysa bastırılır.
   - **`ExpA` (`enable_top_fallback=True`):** Bir kamerada ön plan oyuncusu ayağı kestiğinde baş ışını (`top`) ile temiz kameranın ayak ışınını eşleştirir, UKF güncellemesini yalnızca temiz kameradan yapar.
2. **Aşama 2 — Doğrudan 3B IMM-UKF ve Oklüzyon Duyarlı Güncelleme (`tracker_3d.py`, `continuous.py`, `filter.py`):**
   - **İki geçişli atama:** Önce çift-kameralı (`dual`), sonra tek-kameralı tespitler 3B mesafe + 3B hız yönü tutarlılığı (3B OCM) + 2B yeniden-projeksiyon maliyetiyle aktif izlere atanır; dar 2-opt takaslarda zorla değişim yerine süzülme (`coast`) tercih edilir.
   - **Bbox-ölçekli kovaryans ve yakın oyuncu RTS koruması (`continuous.py`):**
     $$\sigma_{\text{eff}} = \max(\sigma_{\text{px}},\; 0.05 \cdot h_{\text{bbox}}), \qquad \text{cov}_{\text{eff}} = \text{cov} \cdot \left(\frac{\sigma_{\text{eff}}}{\sigma_{\text{px}}}\right)^2$$
     - Yakın kamerada (`h ≈ 340 px`) adım salınımı yüzünden `d2`'nin patlayıp yakın kamerayı cezalandırmasını engeller; uzak kamerada (`h ≈ 85 px`) piksel çözünürlüğü baskın kalır.
     - `inflate_prior = d2 > 12 and item["error_m"] > 0.75` koşulu ile yakın oyunculardaki rutin stereo farklarının kovaryansı şişirip RTS yumuşatıcısını saptırması (`G12`: `4.01 m → 0.15 m`) önlenir.
   - **Kayıpsız CPU optimizasyonları:** `PlayerFilter.update` içinde vektörel sigma-noktası projeksiyonu, `v_top` yoksa `head` projeksiyonunun atlanması (~%50 daha az `projectPoints`), 2×2 kapalı-form `solve`/`slogdet`, `scipy.special.logsumexp` yerine doğrudan 2-elemanlı softmax, `copy.deepcopy` yerine `ukf.copy()` ve kare içi `_cache` paylaşımı.
3. **Aşama 3 — Çevrimdışı 3B Segment Birleştirme (`_stitch_3d_segments`):**
   - Çakışmayan onaylı 3B segmentler ileri/geri hız ekstrapolasyonuyla tek kimlik altında birleştirilir.

---

## 4. Top Takibi (`Ball3DUKF` + Çok Çekirdekli `OfflineBallIMM`)

`src/soccer_analyzer/unified.py` (`track_ball_offline`) tüm top hattını alt süreç (`subprocess`) veya disk G/Ç olmadan bellek içinde yürütür:

1. **İleri Yönlü `Ball3DUKF` (`tracking/ball_3d_ukf.py`):**
   - Fiziksel duvar sınırlarıyla (`wall_bounds_xy`) çalışır.
   - **`proposed_airborne` XY+Z kilidi:** İki kamera birden topu havada (`Z > 0.35 m`) üçgenlediğinde hem `Z` hem `XY` konum/hız belirsizliği açılır; yalnızca **her iki kamera** ortak kapıdan geçerse havadaki parabolik moda geçilir. Bu sayede havaya vurulan şutlar anında yakalanıp yer moduna düşme hatası engellenir.
2. **Kısa Boşluk 3B Fizik-ORU (`_apply_short_gap_oru`):**
   - İki gerçek stereo uç nokta arasındaki kısa boşluklarda (`≤ 0.40 sn`) yer modunda doğrusal, hava modunda kapalı-form yerçekimli parabol ($z(t) = z_0 + v_{z0} t - \frac{1}{2} g t^2$) ile sanal yörünge üretir.
   - Ara karelerde tek-kamera gözlemi varsa yeniden-projeksiyon hatasını kontrol eder (`≤ 35 px`); uyuşmazlık varsa (ör. ani sekme) kenara çekilip işi `OfflineBallIMM`'e bırakır.
3. **Çok Çekirdekli Çevrimdışı Episode Çözümü (`ProcessPoolExecutor`, `spawn`):**
   - `annotate_measurements` (`measurement_selection=True`) ile epipolar/çakışma etiketleri çıkarılır.
   - Her bağımsız episode (≥ 4 episode varsa 4 çekirdeğe paralel dağıtılır) üzerinde:
     - **Hipotez A (Geçiş / standart `OfflineBallIMM`):** Tam `local_recovery` (`seed_from_failed_trace`, `refit_segment` — ters/çift yönlü yenileme) çalıştırılır; arka duvardan sekme gibi olaylar eksiksiz kurtarılır.
     - **Hipotez B (3B Oyuncu Teması):** Episode başlangıcında topa `≤ 2.0 m` mesafede bir 3B oyuncu (`Track-in-3D`) varsa hız sıfırlamalı temas hipotezi (`ground` / gerekirse `air`) de ayrı değerlendirilir.
     - **Offline Karar:** Fiziksel duvar dışına taşmayan hipotezler arasında gelecek kamera gözlemlerinde en düşük piksel hatasını veren seçilir, ardından `reassociate_quality_windows` ve `trajectory_quality` uygulanır.
4. **Kayıpsız `OfflineBallIMM` Hızlandırmaları (`ball_imm_offline.py`):**
   - `sigma`: Doğrudan Cholesky denemesi (gereksiz ~40 bin `eigh` çağrısı kaldırıldı).
   - `transition`: `expm(Q*dt)` önbelleklemesi.
   - `update`: Tek-kamera (2×2) ölçümlerde kapalı-form ters ve log-determinant.

---

## 5. Ölçülmüş Performans ve Doğruluk Sonuçları

### A. Lokal CPU — `Track-in-3D` Hız ve Doğruluk (`1500–1530 s`, 751 kare)

| Metrik | Optimizasyon Öncesi | Optimizasyon Sonrası |
|---|---:|---:|
| Süre (`track_3d` + audit) | `44.42 sn` (`16.9 fps`) | **`10.04 – 11.46 sn`** (**`65.5 – 74.8 fps`**) |
| Kimlik / `frames_over_14` | `14` / `0` | **`14` / `0`** |
| `meter_err p50 / p90 / p95` | `0.266 / 0.576 / 0.741 m` | **`0.266 / 0.576 / 0.741 m`** |
| Stereo tutarlılık (`≤ 12`) | `%98.8` | **`%98.8`** |

### B. Modal A100 — 2 Dakikalık Birleşik Test (`1800s–1920s`, 3.000 stereo 4K kare çifti = 6.000 × 4K kare)
Kaynak: `gpu="A100"`, `cpu=4`, `memory=16384`, statik `batch=1` `small.engine` (`3072×1728`), NVDEC.

| Aşama | Tek Çekirdek Top | 4 Çekirdek + Optimizasyon | Hızlanma |
|---|---:|---:|---:|
| GPU Tek Geçiş (NVDEC + TensorRT FP16) | `91.68 sn` (`32.7 pair-fps`) | **`91.10 sn`** (`32.9 pair-fps`) | — |
| Oyuncu `Track-in-3D` (GPU ile eşzamanlı) | `92.76 sn` | **`93.89 sn`** | — |
| Top (`Ball3DUKF + OfflineIMM + local_recovery + ORU`) | `342.37 sn` | **`74.95 sn`** | **4.57×** |
| **Toplam Takip (`wall_s`, video hariç)** | `436.79 sn` (`7 dk 17 sn`) | **`170.70 sn` (`2 dk 51 sn`)** | **2.56×** |
| **Takip Hızı** | `6.9 pair-fps` | **`17.6 pair-fps`** | **2.55×** |
| 3 Panelli HD Video Render (`ffmpeg`, 69.4 MB) | `95.42 sn` | `104.95 sn` | — |
| **Konteyner İçi Toplam (Takip + Video)** | `532.21 sn` (`8 dk 52 sn`) | **`275.65 sn` (`4 dk 36 sn`)** | **1.93×** |
| **Peak Torch VRAM** | `319.8 MiB` | **`319.8 MiB`** | — |
| **Doğruluk (Top / Oyuncu)** | `2.778/3.000` (`%92.6`) / `21 ID, max 15` | **`2.778/3.000` (`%92.6`) / `21 ID, max 15`** | **Birebir** |

---

## 6. Modül Haritası ve Komutlar

### Temel Kaynak Modülleri
- `src/soccer_analyzer/unified.py` — Birleşik tespit ayrıştırma, fiziksel duvar yükleyici, 3B Fizik-ORU, çok çekirdekli top kurtarma ve `track_match` orkestratörü.
- `src/soccer_analyzer/geometry/__init__.py` — Önbellekli kamera geometrisi ve vektörel projeksiyon/undistort.
- `src/soccer_analyzer/player_tracking/` — `multiview.py`, `tracker_3d.py`, `continuous.py`, `filter.py`, `association.py`, `merged_boxes.py`.
- `src/soccer_analyzer/tracking/` — `ball_3d_ukf.py`, `ball_imm_offline.py`, `ball_measurement_selection.py`, `ball_segment_recovery.py`.

### Benchmark ve Doğrulama Komutları
```bash
# Tüm birim testleri (146 test)
pytest -q

# Lokal 30 sn Track-in-3D ölçümü
python tools/player_tracking/track3d_probe.py \
  --input outputs/player_full_v2_1500_1530 \
  --output outputs/player_track3d_1500_1530

# Modal A100 — 10 sn birleşik benchmark + video
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tools/benchmark/modal_a100_unified.py

# Modal A100 — 2 dk birleşik tam hat + 3 panelli HD video
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tools/benchmark/modal_a100_unified_2min.py
```
