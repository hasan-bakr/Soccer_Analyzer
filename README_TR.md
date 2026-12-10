# Soccer Analyzer

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-red" />
  <img src="https://img.shields.io/badge/CUDA%20%2F%20TensorRT-önerilir-76B900" />
  <img src="https://img.shields.io/badge/Durum-Aktif-brightgreen" />
</p>

Çift kameralı uçtan uca **3D futbol takibi, maç analitiği ve Broadcast AR** pipeline'ı. Senkronize 4K kamera görüntülerini kalibreli 3D saha koordinat sisteminde birleştirerek tüm oyuncuları ve 3D topu kesintisiz takip eder, forma numaralarını ve takımları otomatik belirler, maç olaylarını tespit eder ve 2×2 yayın telemetri ekranı (çift AR kamera, 2D minimap'li gerçek 3D taktik görünüm ve canlı istatistik paneli) üretir.

İngilizce dokümantasyon: [README.md](README.md)

---

## Demo

**2×2 Pro Broadcast AR Ekranı (Çift 4K AR + 3D Taktik Görünüm + Canlı Telemetri)**

![Soccer Analyzer 3D Gol Demosu](media/demo_goal.gif)

---

## Özellikler

- **Kalibreli Çift Kameralı 3D Oyuncu Takibi** — Çoklu-kamera 2D → 3D kümeleme, örtüşme-duyarlı güncelleme ve IMM-UKF + RTS düzleştirme
- **Closed-World 3D Ghost Memory Bank + ReID** — Saha arka planı ortalamadan arındırılmış GPU SigLIP ReID (çizgili/desenli formalarda da çalışır) ve örtüşme sonrası kayıp oyuncuları global Hungarian eşleştirme ile orijinal ID'sine geri bağlayan 3D Ghost Memory Bank
- **3D Top Takibi ve Kör Nokta Kurtarma** — 4 çekirdekli çevrimdışı IMM-UKF + ORU-3D top takibi ve tek kamera kör noktalarında çift yönlü monoküler kurtarma
- **Aşamalı VLM Kimlik ve Takım Çözümleme** — Yalnızca henüz çözümlenmemiş track'lerde Qwen2.5-VL ile forma numarası ve kaleci eldiveni tespiti + SigLIP zero-shot topluluğu ile otomatik takım ve kaleci sınıflandırması
- **3D Fizik Tabanlı Olay ve Ofsayt Motoru** — Dokunuş, pas, top kaybı, tam saha şut hızı (km/h), kalibreli 3D kale düzlemi gol tespiti ve FIFA Yarı-Otomatik 3D Ofsayt (SAOT) kontrolü
- **2×2 Pro Broadcast AR Ekranı** — Çift kamera AR katmanları (zemin halkaları, kinetik pas yayları, optik-radar şut hız etiketleri, 3 kademeli şut/gol VFX), gerçek Z irtifalı 3D izometrik taktik saha + 1/16 alanlı 2D minimap ve canlı animasyonlu istatistik paneli

---

## Nasıl Çalışır

```text
Senkronize 4K Çift Kamera Görüntüleri (CAM1 + CAM2) + Kamera Kalibrasyonu
    │
    ▼
Aşama 1: Tespit ve 3D Oyuncu Takibi
  ├─ TensorRT / YOLO tespiti (oyuncular ve top)
  ├─ Çoklu-kamera 2D → 3D saha kümeleme
  └─ Closed-World 3D Ghost Memory Bank + Arka-Plan Merkezli SigLIP ReID
    │
    ▼
Aşama 2: 3D Top Takibi
  └─ 4 çekirdekli IMM-UKF + ORU-3D + Çift Yönlü Monoküler Kör Nokta Kurtarma
    │
    ▼
Aşama 3: Kimlik ve Takım Çözümleme
  ├─ Aşamalı Qwen2.5-VL (forma numaraları ve kaleci eldivenleri)
  └─ SigLIP Zero-Shot + VLM Topluluğu (takım ve kaleci ayrımı)
    │
    ▼
Aşama 4: 3D Maç Analitiği
  └─ Dokunuş, pas, top kaybı, şut hızı (km/h), 3D gol, SAOT ofsayt ve canlı metrikler
    │
    ▼
Aşama 5: 2×2 Broadcast AR Çıktı Videosu (1920×1080 @ 25 fps)
  ├─ Üst-Sol / Üst-Sağ : Kalibreli CAM1 & CAM2 Broadcast AR + Şut/Gol VFX
  ├─ Alt-Sol           : 3D Taktik Görünüm (gerçek Z top irtifası) + 2D Minimap
  └─ Alt-Sağ           : Canlı Maç İstatistik Paneli + Shot Power Gauge
```

---

## Modeller ve Kütüphaneler

| Bileşen | Görev | Link |
|---|---|---|
| Ultralytics YOLO / TensorRT | Çift 4K kamera akışında hızlı oyuncu ve top tespiti. | [Ultralytics](https://github.com/ultralytics/ultralytics) |
| SigLIP (`siglip-base-patch16-224`) | Arka plan merkezli GPU ReID embedding'leri ve zero-shot takım sınıflandırması. | [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) |
| Qwen2.5-VL-3B-Instruct | Forma numarası, yelek/forma rengi ve kaleci eldiveni için aşamalı VLM çözümleme. | [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| SciPy / NumPy | IMM-UKF / RTS düzleştirme, Hungarian atama, 3D geometri hesaplamaları. | [SciPy](https://scipy.org/) |
| OpenCV & Pillow | 3D projeksiyon, Broadcast AR çizimi, TrueType tipografi, video kodlama. | [OpenCV](https://opencv.org/) |
| PyTorch & PyNvVideoCodec | GPU tensör hattı, NVDEC 4K donanım çözme, ROI-Align ReID çıkarımı. | [PyTorch](https://pytorch.org/) |
| Modal | Sunucusuz A100 GPU yürütme ve çoklu-GPU parçalı tam maç koşucusu. | [Modal](https://modal.com/) |

---

## Proje Yapısı

```text
src/soccer_analyzer/
├── geometry.py              # Çift kamera kalibrasyonu, distortion düzeltme ve 3D üçgenleme
├── unified.py               # Birleşik oyuncu + 4 çekirdekli çevrimdışı top takibi ve monoküler kurtarma
├── ball_tracking/           # 3D IMM-UKF, ORU-3D, duvar sınırları, ölçüm seçimi
├── player_tracking/         # Çoklu-kamera 3D kümeleme, Closed-World Ghost Memory Bank, UKF/RTS
├── match_pipeline/          # Versiyonlu MatchBundle şeması, parçalama ve parça-birleştirme
├── analytics/               # Aşamalı Qwen2.5-VL kimlik, takım/kaleci, olaylar, SAOT ofsayt, metrikler
├── ar/                      # Broadcast AR, 3D taktik görünüm + minimap, kinetik VFX motoru, istatistik paneli
└── clips/                   # Otomatik özet klip kesici
tools/
├── benchmark/               # Modal A100 2 dakikalık Broadcast VFX pipeline'ı
├── match/                   # Çoklu-GPU parçalı tam maç Modal koşucusu
└── render/                  # Kayıtlı MatchBundle JSON'dan lokal Broadcast AR / VFX üretici
tests/
└── fixtures/                # Sentetik kamera ve saha geometrisi fikstürleri (sıfır gerçek saha verisi)
```

---

## Kurulum

### 1. Gereksinimler

- Python 3.11+
- CUDA destekli GPU (önerilir) veya bulut A100 çalıştırma için [Modal](https://modal.com/) hesabı
- Sistem PATH'inde `ffmpeg`

### 2. Klonla ve yükle

```bash
git clone https://github.com/hasan-bakr/Soccer_Analyzer.git
cd Soccer_Analyzer

conda create -n soccer_analyzer python=3.11 -y
conda activate soccer_analyzer

pip install -e ".[dev]"
```

### 3. Birim testlerini çalıştır (sentetik fikstürlerle)

Tüm testler sentetik kamera ve saha fikstürleri kullanır — harici video, model veya saha kalibrasyonu gerekmez:

```bash
pytest -q
```

---

## Kullanım

### Kendi Videon ve Kalibrasyonunla Çalıştırma

Bu repo, saha kalibrasyonlarını, model ağırlıklarını ve maç videolarını bilinçli olarak içermez. Kendi çift kameralı görüntünle çalıştırmak için şunları sağlaman gerekir:

1. Senkronize kamera videoları (`cam1.mp4`, `cam2.mp4`)
2. Çift kamera kalibrasyon dosyası (`cameras.json` — iç/dış parametreler ve lens distorsiyonu)
3. Saha ve kale geometrisi dosyası (`scene.json` — saha çizgileri, fiziksel duvar sınırları, 3D kale düzlemleri)
4. Eğitilmiş oyuncu/top dedektör ağırlığı (`.pt` veya TensorRT `.engine`)

### Lokal Broadcast Render (kayıtlı `MatchBundle` JSON üzerinden)

```bash
python tools/render/render_broadcast_local.py \
  --bundle outputs/match/broadcast_match_data.json \
  --cam1   data/cam1.mp4 \
  --cam2   data/cam2.mp4 \
  --cal    assets/calibration/cameras.json \
  --scene  assets/scenes/scene.json \
  --out    outputs/match/broadcast_vfx.mp4
```

### Modal A100 Üzerinde Çalıştırma

```bash
modal run tools/benchmark/modal_a100_broadcast_2min.py
```

Parçalı çoklu-GPU tam maç çalıştırıcısı için [`tools/match/modal_match_runner.py`](tools/match/modal_match_runner.py) dosyasına bakabilirsin.

---

## Lisans ve Veri Güvenliği

- Repodaki tüm kod kendi kendine yeterlidir ve yalnızca sentetik test fikstürleriyle doğrulanır.
- Gerçek maç videoları, saha kalibrasyonları ve model ağırlıkları `.gitignore` ile versiyon kontrolü dışında tutulur.
