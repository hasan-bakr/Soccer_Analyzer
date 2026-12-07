# Çift Kameralı Oyuncu Takibi — Güncel Teknik Tasarım ve Kronik Problemler

Bu belge, `src/soccer_analyzer/player_tracking/` paketindeki güncel çift kameralı çevrimdışı (offline) oyuncu takip hattının tam mimarisini, yeniden üretim adımlarını, sayısal sonuçlarını ve çözüm bekleyen kronik problemleri özetler. Top takibi hattına entegrasyon sonraki aşamadadır.

---

## 1. Problem Tanımı, Girdi, Kalibrasyon ve Senkron

- **Saha ve düzen:** `42,0 × 23,3 m` kapalı/açık halı saha, sahada aynı anda en fazla **14 oyuncu** (7'şerli iki takım; aynı takım oyuncuları aynı formayı giyer). İki sabit 4K kamera sahanın çapraz köşelerinde (`cam1` sağ-üst `~(42,7, 24,2, 6,9 m)`, `cam2` sol-alt `~(-0,7, -1,2, 7,1 m)`).
- **Kaynak kayıtlar:** `data/input_videos/legacy_4k/full_match_cam1.mp4` ve `full_match_cam2.mp4` (`3840×2160`, `25 fps`, kaynak zaman tabanı `1/90000`). Orijinal piksel boyutları ve zaman tabanı korunur.
- **Dedektör:** `assets/models/best_ball_f1_epoch34_inference.pt` (YOLO26 Small ball/player ağırlığından yalnız oyuncu sınıfı). Giriş boyutu `1920`, CUDA FP16, güven tabanı `0,10`, klasik NMS `IoU = 0,70`. Çıktılar ham (distorted) 4K piksel `xyxy` kutularıdır.
- **Senkron kilidi:** `assets/calibration/legacy_reference/camera_sync_lock.json`. Cam 1 kare `37552 / 1500,851 s` ile Cam 2 kare `37552 / 1500,831 s` elle eşitlenmiştir; Cam 2 kaynak zamanına **`+20 ms`** eklenir. Bu sabit ofset artık hem `review.py` (`--stereo-observations`), hem `ground_probe.py` hem de `render_synced_video.py` içinde uygulanır. Referans `1500–1530 s` kesitinde `749` çift kare ve iki uçta `1`'er tek kamera karesi vardır (medyan zaman artığı `0 ms`, maks `1 ms`).
- **Kamera kalibrasyonu:**
  - Şema: `soccer_analyzer_camera_geometry_v1` (5 parametreli OpenCV Brown-Conrady distorsiyonu `k1, k2, p1, p2, k3`, `K`, `world_to_cam`, `height_sign = -1`).
  - Eski `assets/calibration/legacy_reference/cameras.json` dosyasında `CAM2`'nin bu kayıtta `~35–45 px` açı kayması taşıdığı ve iki kamera arasında medyan **`0,894 m`** (`p90 = 2,01 m`) zemin uyuşmazlığı ürettiği doğrulandı.
  - Güncel kalibrasyon: **`assets/calibration/adjusted/cameras.json`**. [tools/calibration/keypoint_app.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/tools/calibration/keypoint_app.py) etkileşimli 4K aracıyla yalnızca gerçek fiziksel beyaz çizgi noktaları (`P1–P25`, 20 zemin noktası; yapay kadraj kenar noktaları `P30–P43` hariç) üzerinden `solvePnP + solvePnPRefineLM` ile dış parametreler (`world_to_cam`) yenilendi (`K, dist` sabit).
  - Sonuç: `CAM1` medyan geri-projeksiyon **`5,8 px`** (max `12,7 px`), `CAM2` medyan **`4,9 px`** (max `12,4 px`), 19 ortak gerçek noktada iki kamera medyan zemin farkı **`0,235 m`** (`p90 = 0,599 m`, max `0,992 m`).

---

## 2. Mevcut Mimari Akış (Bağımsız 2B Yerel Takip → Çevrimdışı Stereo Füzyon)

Hattın bugünkü omurgası **4 aşamadan** oluşur:

```text
4K Video (Cam1, Cam2)
  └─► [Aşama 1] YOLO + Birleşik Kutu Eleme + Kamera İçi 2B Yerel Takip (local.py)
        └─► [Aşama 2] Çevrimdışı Çift Yönlü (İleri+Geri) Yerel Tracklet Birleştirme (stitch.py)
              └─► [Aşama 3] Kameralar Arası İlk Kilit + Tek-Taraflı Yeniden Bağlama (association.py, identity.py)
                    └─► [Aşama 4] 2 Modlu IMM-UKF + Örtüşme/Kesilme Farkındalıklı Füzyon + RTS (continuous.py, filter.py, fusion.py)
```

### Aşama 1 — Kamera İçi 2B Yerel Takip ([local.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/local.py), [merged_boxes.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/merged_boxes.py))

1. **Birleşik kutu eleme (`remove_merged_boxes`):** Skoru `≥ 0,22` olan kutular arasında bir geniş kutu iki dar kutuyu kapsıyorsa (her dar kutu geniş kutunun `≤%75` alanı ve `≥%80` içeride, dar kutular arası kesişim `≤%45`, yatay merkez farkı `≥%28` genişlik, birleşim `≥%65` alan) geniş kutu elenir. `--stereo-observations` ve `--sync-lock` verildiğinde her dar adayın tabanı karşı kamerada `+20 ms` düzeltilmiş zamanlı farklı bir tabana `≤ 1,4 m` yakın olmalıdır.
2. **Güven grupları ve ömür:** Yüksek `≥ 0,40`, normal devam `0,22–0,40`, zayıf `0,10–0,22`. Son gerçek gözlemden `0,4 s` geçen iz kapanır.
3. **Kalman merkez hızı + OC-SORT ORU + Taban Kesilmesi Hız Koruması:**
   - Her eksende `[c, v]` sabit hızlı 2×2 Kalman (`σ_meas = 3 px`, süreç gürültüsü `90000 a aᵀ`).
   - Kısa boşluktan dönen izde OC-SORT ORU, kayıp kare zamanlarına göre sanal merkezleri interpolasyonla yeniden işler.
   - **Düşey hız koruması:** Üst kenar (`y1`) sabitken (`|Δy1| < 0,10·h`) alt kenar (`y2`) ani yukarı sıçrayıp kutuyu `>%18` kısaltırsa, düşey merkez hızı `y2` sıçramasından değil `y1` değişiminden beslenir (tahmin kutusunun boşluğa fırlamasını önler).
4. **OC-SORT Momentum / Yön Tutarlılığı (OCM):**
   - Hızı oturmuş (`≥ 40 px/s`) izlerde adaya giden vektör ile izin mevcut hız vektörünün kosinüs uyumu üzerinden yumuşak çarpan uygulanır: `(0,85 + 0,15 · cos(θ)) ∈ [0,70, 1,00]`.
   - Çapraz geçişlerde aynı yöne devam eden oyuncu belirgin avantaj alır; çarpışma/durma anında sert eleme yapmaz (`speed < 40 px/s` veya `disp < 5 px` iken çarpan `1,0`).
5. **İki-iz / Üç-aday özel adımı (`_resolve_two_tracks`):**
   - Tahminleri birbirinin içinde `≥%18` kalan iki izin etrafında tam 3 aday varsa, statik kutu yerine **`predictions[key]` + OCM yön faktörü** ile `%25` tamponlu IoU Macar ataması yapılır; 3. aday tüketilir ve yeni ID açamaz.
6. **Olağan eşleştirme ve belirsizlikte bekletme (`coast_on_ambiguity`):**
   - Önce yüksek grup (`%34` tamponlu IoU), sonra normal grup (`%25`). Alt kenar `>%12·h` yukarı çıkmış ve beklenen ayak öndeki başka kutuyla örtülüyorsa üst-yarı IoU kullanılır. Güvenilir tabanlarda saha metre mesafe cezası `exp(-0,5·(d/ölçek)²)` uygulanır.
   - `ambiguity_margin = 0,04` içinde çekişme oluştuğunda (`coast_on_ambiguity=True`): izler silinmez, tahminde (`observed=False`) bekletilir; iki izin çekiştiği kutunun sahte yeni ID açması engellenir.
7. **Örtüşmede kurtarma ve kopya ID (clone) engeli:**
   - Eşleşmeyen örtüşme izleri için kalan adaylarda üst-yarı IoU `≥ 0,50` ve önceki gerçek kutu içinde `≥%25` kurtarma denenir.
   - Yeni yerel ID açılırken yalnızca `live_overlap` değil, **tahminde bekleyen (`unmatched`) herhangi bir canlı izin tahmin kutusuyla `IoU ≥ 0,45` veya `%65` kapsama** varsa yeni kopya ID açılması engellenir (`#5/#16` pinpon kopyası düzeltmesi).
   - Yerel iz yayımlanmadan önce 2 ardışık gerçek gözlem ister; fusion yalnız `observed=True` kutuları okur.

### Aşama 2 — Çevrimdışı Çift Yönlü (İleri + Geri) Tracklet Birleştirme ([stitch.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/stitch.py))

- Kamera bazında, zamanda örtüşmeyen (`0 < t_start_b − t_end_a ≤ 0,8 s`) yerel iz parçaları arasında:
  - `A`'nın son 5 karesinden **ileri hız tahmini** (`t_start_b`'ye) ve `B`'nin ilk 5 karesinden **geriye doğru (reverse) hız tahmini** (`t_end_a`'ya) hesaplanır.
  - Simetrik hata `0,5·(err_fwd + err_rev) ≤ base_tol + max_speed·dt`, kutu boy oranı `≥ 0,72` ve belirsizlik marjı `≥ 0,15` şartlarıyla Macar ataması yapılarak parçalanmış yerel ID'ler birleştirilir.

### Aşama 3 — Kameralar Arası İlk Kilit ve Tek-Taraflı Yeniden Bağlama ([association.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/association.py), [identity.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/identity.py), [fusion.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/fusion.py))

- **Zemin projeksiyonu ve `pair_cost`:**
  - Kutu alt-ortası `(u_c, y2)` distorsiyondan arındırılıp `Z = 0` düzlemine indirilir (`p_c`), `±1 px` merkezi farkla Jacobian `J_c` ve `Σ_c = 8² J_c J_cᵀ` hesaplanır.
  - İki taban ışınının triangüle yüksekliği `|Z_taban| ≤ 0,45 m` ve iki üst kenar ışınının triangüle yüksekliği **`1,15 ≤ Z_kafa ≤ 2,35 m`** olmalıdır.
  - **İzotropik zemin taban gürültüsü (`ground_sigma_floor_m = 0,60 m`):** Uzak köşelerdeki ince puro kovaryans elipsinin doğru yakın çiftleri eleyip ışın hizasındaki yanlış komşuyu seçmesini önlemek için `Σ1 + Σ2 + 0,60² I` kullanılır (`d12² ≤ 12`).
- **2-opt Takas Belirsizlik Marjı (`min_cost_margin = 1,5`):** Macar atamasındaki bir `(i, j)` çifti, boşta kalan adaylara veya başka bir `(i', j')` çiftiyle takasa göre en az `1,5` maliyet avantajı taşımıyorsa o karede kilit sayacını artırmaz.
- **Kalıcı ilk kilit (`StereoIdentities`):** Aynı `(cam1_id, cam2_id)` çifti **`8` ardışık net kare (`0,32 s`)** seçildiğinde `global_id` kalıcı olarak kilitlenir; kilitli yerel ID'ler bir daha değiştirilmez.
- **Tek-taraflı yeniden bağlama (`update_reattach`):** Bir kamerada yerel ID kopup yeni yerel ID açtığında, diğer kamerada canlı kalan mevcut `global_id` (karşı kamerada aktif gözlemi yoksa) ile `8` ardışık net kare eşleşirse yeni yerel ID aynı `global_id`'ye bağlanır.

### Aşama 4 — 2 Modlu IMM-UKF, Örtüşme/Kesilme Farkındalıklı Füzyon ve RTS ([filter.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/filter.py), [continuous.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/continuous.py), [fusion.py](file:///home/hasan/Documents/Resources/Soccer_Analyzer/src/soccer_analyzer/player_tracking/fusion.py))

- **Durum ve IMM-UKF:** `[X, Y, Vx, Vy, H]`; iki sabit hızlı mod (`σ_a = 1,2` ve `5,5 m/s²`, başlangıç ağırlıkları `0,8 / 0,2`, geçiş `[[0,95, 0,05], [0,12, 0,88]]`). Ölçüm modeli `(X, Y, 0)` izdüşümü (`σ_u = max(5 px, 0,10·w)`, `σ_v = 5 / sqrt(w)`), yenilik büyüdüğünde Huber ölçeklemesi (`robust_gate = 9`). Boy satırı bu modda dondurulur.
- **Kamera bazlı kesilme ve swap koruması (`continuous.py`):**
  - Her kutu için aynı karede daha aşağıda biten (`y2_diğer > y2_hedef`) öndeki kutular `foreground_occluders` olarak aktarılır; alt `%20` şeritte `≥%5` kapsama varsa `fg_bot_occ = True`.
  - Stereo uyumsuzsa (`d12² > 12`), iki bağımsız kesilme kanıtı kontrol edilir:
    1. **Karşı kamera geri-izdüşüm kanıtı:** Karşı kameranın zemin noktası bu kamerada `y2`'nin `>10 px` altına ve öndeki bir kutunun içine düşüyor mu?
    2. **Göreceli boy düşüşü:** `fg_bot_occ` varken bu kameranın `h_obs / h_expected` oranı karşı kameradan `≥ 0,15` düşük mü? *(İki kamera göreceli kıyaslandığı için çömelme/eğilme ve kişisel boy farkı sıfırlanır.)*
  - **Swap koruması:** Karşı kamera önseline göre ani sıçrama yapmışsa (`other.error_m > max(0,90 m, self.error_m + 0,50 m)`), pürüzsüz kamerayı "kesilmiş" ilan edip `G` noktasını çekemez.
  - **Ölçüm ağırlıklandırması:**
    - `dual` & uyumlu (`d12² ≤ 12`): temizse `max(0,75, 1/(1+d2/6))` (ve `d2 > 12` ise XY kovaryansı `ΔΔᵀ` genişletilir); örtüşmeliyse `1/(1+d2/9)`.
    - `dual` & tek kamera kesilmiş (`truncated_count == 1`): kesilmiş kamera `w = 0`, temiz kamera `max(0,75, 1/(1+d2/9))` (ve `d2 > 12` ise önsel toparlanır).
    - `dual` & iki kamera da temiz ama orta fark (`12 < d12² ≤ 60`): `min(d2)` ile yakın kamerayı sıfırlamadan her iki kamera `max(0,65, 1/(1+d2/9))` ile güncellenir (yakın kamera küçük `Σ` ile doğal olarak baskın olur).
    - `dual` & büyük kopma (`d12² > 60`, olası ID uyuşmazlığı): Mahalanobis `d2` yerine **metre hatası (`error_m`)** küçük olan kamera seçilir, diğeri `w = 0` olur.
    - Tek kamera: `fg_bot_occ` ise `1/(1+d2/4)`, temizse `1/(1+d2/9)`.
- **Doğrulama ve RTS:** 5 ardışık kabul edilen kare ile 3B parça doğrulanır, `0,4 s` ölçüm kesilince parça kapanır, son destekten sonraki kuyruk kesilir ve parça içinde moment-eşleştirilmiş RTS uygulanır.

---

## 3. Yeniden Üretim ve Araçlar

Proje kökünden `super_saha` (Python 3.11, NumPy, SciPy, OpenCV, Matplotlib, PyTorch/CUDA, Ultralytics) ortamıyla çalıştırılır:

```bash
# 1. Birim testleri (135 test)
rtk proxy env PYTHONPATH=src /home/hasan/miniconda3/envs/super_saha/bin/python -m pytest -q

# 2. (İsteğe bağlı) Etkileşimli 4K kalibrasyon keypoint aracı
/home/hasan/miniconda3/envs/super_saha/bin/python tools/calibration/keypoint_app.py \
  --keypoints assets/calibration/adjusted/keypoints.jsonl

# 3. 30 sn yerel takip (yeni kalibrasyon + +20 ms senkron + coasting)
rtk proxy mkdir -p outputs/player_full_v2_1500_1530
rtk proxy env PYTHONPATH=src /home/hasan/miniconda3/envs/super_saha/bin/python -B \
  tools/player_tracking/review.py --start 1500 --duration 30 \
  --calibration assets/calibration/adjusted/cameras.json \
  --sync-lock assets/calibration/legacy_reference/camera_sync_lock.json \
  --stereo-observations outputs/player_two_of_three_1500_1530 \
  --coast-on-ambiguity \
  --output outputs/player_full_v2_1500_1530

# 4. 30 sn füzyon (--stitch çift yönlü tracklet birleştirme + yeniden bağlama)
rtk proxy env PYTHONPATH=src /home/hasan/miniconda3/envs/super_saha/bin/python -B \
  tools/player_tracking/ground_probe.py \
  --input outputs/player_full_v2_1500_1530 \
  --output outputs/player_full_v2_1500_1530/fusion \
  --sync-lock assets/calibration/legacy_reference/camera_sync_lock.json \
  --calibration assets/calibration/adjusted/cameras.json \
  --stitch

# 5. 3 panelli (CAM1 | CAM2 / 3B saha) senkronlu 30 sn video
rtk proxy env PYTHONPATH=src /home/hasan/miniconda3/envs/super_saha/bin/python -B \
  tools/player_tracking/render_synced_video.py \
  --input outputs/player_full_v2_1500_1530 \
  --calibration assets/calibration/adjusted/cameras.json \
  --stitch \
  --output outputs/player_full_v2_1500_1530/fusion/player_full_v2_synced.mp4
```

---

## 4. Sayısal Gelişim Özeti (`1500–1530 s` Kesiti)

| Koşu | Kalibrasyon | Kimlik | 3B Parça | Oyuncu-Kare | Hız p95 / >9 | Stereo `d2≤12` | Piksel Hata `[p50/p90/p95]` | Metre Hata `[p50/p90/p95]` |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| Başlangıç (`two_of_three`) | `legacy` | 16 | 40 | 7.674 | `3,73 / 0` | `%24,2` | `10,2 / 82,8 / 214,9` | `0,212 / 1,819 / 2,669` |
| `v2_ab` (örtüşme/kesilme kuralı) | `legacy` | 16 | 36 | 7.739 | `3,77 / 0` | `%24,2` | `16,2 / 58,8 / 142,9` | `0,287 / 1,735 / 2,395` |
| `v4_calib` (yeni kalib + ilk kilit) | `adjusted` | 24 | 37 | 10.700 | `3,70 / 0` | **`%95,2`** | **`9,0 / 19,9 / 30,0`** | **`0,178 / 0,525 / 0,882`** |
| `v5_reattach` (+ yeniden bağlama) | `adjusted` | 19 | **24** | 10.337 | `3,64 / 9` | `%95+` | — | — |
| **`full_v2`** (yeni `local` + `stitch`) | `adjusted` | **16** | 32 | **10.701** | **`3,48 / 0`** | `%79,9` | `9,9 / 51,2 / 386,6` | `0,217 / 1,125 / 4,965` |

*(Not: `full_v2` koşusunda `1503,771 s` `cam1 #1 ↔ cam2 #8` swap'ı tamamen düzeldi; `p95 = 4,965 m` kuyruğu, aşağıda Kronik Problem 1'de açıklanan tek-kamera yerel ID swap'ından kaynaklanıyor.)*

---

## 5. Kronik ve Çözülmemiş Problemler (Araştırma & Yeniden Tasarım Başlıkları)

Mevcut mimarideki temel darboğaz, **her iki kamerada birbirinden bağımsız 2B yerel takip yapıp sonra kalıcı 1-to-1 stereo kilit (late fusion) kurmamızdır**. Aşağıdaki kronik problemler doğrudan bu yapısal karardan besleniyor:

### Kronik Problem 1 (En Kritik) — Bağımsız 2B Yerel ID Swap'ının Kalıcı Stereo Kilidi Zehirlemesi
- **Gözlenen belirti (`1510,711 s`, `cam2 #9`):** `cam2 #9` 33 kare boyunca eksiksiz gözlenmesine rağmen üzerinde `G` noktası yok. Nedeni: Başlangıçta doğru kilitlenen `cam1 #13 ↔ cam2 #9` çiftinde bir kameranın yerel izi (örtüşme veya `--stitch` sırasında) başka bir oyuncuya kaymış (`mesafe = 2,56 → 3,58 m`, `stereo_d2 = 28 → 563`). Kilit kalıcı olduğu için `G` noktası `cam1 #13`'ün peşinden `3,5 m` uzağa gitmiş, `cam2 #9` 25 kare boyunca `w = 0,00` alarak sahipsiz kalmış. Bu tek olay `full_v2` kuyruk hatasını `p95 = 0,88 m → 4,96 m`'ye sıçrattı.
- **Kök sebep:** Tek kamerada 2B kutu örtüşmesi yaşadığında `LocalPlayerTracker`, **karşı kamerada o iki oyuncunun 3B sahada 2–3 metre ayrı durduğunu bilmiyor.** Ayrıca bir kez kilitlenen `(cam1_id, cam2_id)` çifti, iki yerel iz kalıcı olarak ayrışsa (`> 2 m`, `> 10 kare`) bile **hiç ayrılmıyor (no unlink/split)**.
- **Araştırma sorusu:** Bağımsız 2B tracker + geç kilitleme yerine, **doğrudan 3B saha düzleminde ortak çok-kameralı takip (Multi-View Track-in-3D / Joint Multi-Camera Association)** veya **çevrimdışı global çizge / min-cost flow / MHT (Multiple Hypothesis Tracking)** mimarisi nasıl kurulmalı?

### Kronik Problem 2 — Aynı Forma Kısıtı Altında 2B Örtüşme Çıkışı ve Çarpışma (Bounce)
- **Belirti:** Aynı takımdaki 7 oyuncu aynı formayı giydiği için renk histogramı / klasik forma tabanlı Re-ID takım içi örtüşmelerde çalışmıyor. OCM yön tutarlılığı çapraz geçişleri büyük ölçüde çözüyor (`1503,771 s` düzeldi), ancak iki oyuncu gerçekten çarpışıp geri sektiğinde (bounce) veya omuz omuza uzun süre koştuğunda tek kamera 2B hareket fiziği yetersiz kalıyor.
- **Araştırma sorusu:** Renk/forma ayrımı olmayan (aynı takım) oyuncularda iki çapraz sabit kameranın **epipolar geometrisi + 3B zemin hız vektörü + sırt numarası / ince vücut görünümü** olmadan salt çok-kameralı 3B geometriyle ID swap oranı pratikte ne kadar sıfırlanabilir?

### Kronik Problem 3 — Kopya `G` İzleri (`frames_over_14 > 0`) ve 3B Parça Bölünmesi
- **Belirti:** `full_v2` koşusunda `frames_over_14 = 273` (`max_players = 15`), `v5_reattach` koşusunda `108`. Bir kamerada yerel ID koptuğunda tek-taraflı yeniden bağlama (`update_reattach`) çoğu vakayı kurtarıyor, ancak iki kamera kısa aralıkla art arda koptuğunda veya bir parça kilit öncesi/sonrası tek kamera kaldığında aynı fiziksel oyuncu kısa süreliğine iki ayrı `G` izi olarak görünebiliyor. Ayrıca `0,4 s`'den uzun boşluklarda kopan 3B parçaları birleştiren bir **3B tracklet birleştirme** katmanı henüz yok.
- **Araştırma sorusu:** Çevrimdışı 3B yörüngeler üzerinde (saha içi maksimum 14 oyuncu kısıtı da dahil edilerek) **global 3B tracklet birleştirme ve tekilleştirme** nasıl formüle edilmeli?

### Kronik Problem 4 — Kutu Alt-Ortası `(u_c, y2)` ile Gerçek Zemin Teması Farkı
- **Belirti:** Geniş adım, pas/şut, eğilme veya tek ayağın havada olduğu anlarda (`1500,131 s` `cam1 #6 ↔ cam2 #1` örneği) kutu genişliyor; her kamera kendine yakın olan farklı ayağı `y2` olarak yakalıyor ve `(u_c, y2)` gerçek ayak temasından `0,3–0,6 m` sapabiliyor.
- **Araştırma sorusu:** Yalnızca 2B bbox yerine hafif bir **2B poz/ayak-bileği anahtar noktası (pose keypoints: left/right ankle + hip)** veya **3B silindir/kapsül izdüşümü (bounding-box-to-3D-cylinder fitting)** kullanmak konum doğruluğunu ve stereo tutarlılığını ne ölçüde artırır?

### Kronik Problem 5 — Kalibrasyon ve `scene.json` İnce Hizası
- **Belirti:** `adjusted/cameras.json` ile iki kamera zemin farkı `0,894 m → 0,235 m`'ye düştü, ancak `scene.json` içindeki 3B saha noktalarının kendisi eski kalibrasyondan miras alındığı için kenar/köşe noktalarında (`P15` vb.) hâlâ `~0,6–1,0 m` artık bulunuyor. Ayrıca tek senkron ankoru (`+20 ms`) maçın 30 saniyesi dışında saat kayması açısından henüz test edilmedi.
- **Araştırma sorusu:** İki sabit kamera + bilinen dikdörtgen saha geometrisi (`42,0 × 23,3 m` çizgi ve ceza sahası ölçüleri) kullanılarak **ortak stereo bundle adjustment** (iki kameranın `K, dist, R, t` parametrelerini ve ortak düzlemsel saha noktalarını birlikte optimize etme) ile iki kamera uyuşmazlığı `< 5–10 cm` seviyesine indirilebilir mi?

### Kronik Problem 6 — Nesnel Doğrulama Verisi (Ground Truth) Eksikliği
- **Belirti:** Şu anki değerlendirmeler görsel inceleme ve iç tutarlılık metriklerine (`stereo_d2`, piksel/metre artığı, parça sayısı, `frames_over_14`) dayanıyor. MOTA, IDF1, HOTA ve gerçek ID-switch sayısı henüz elle etiketlenmiş referans veri üzerinde ölçülmüş değil.
