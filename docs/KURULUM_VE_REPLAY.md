# Kurulum ve offline replay

Proje kökünde Python 3.11 veya üzeriyle bir sanal ortam oluştur.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

Gözlemleri JSONL olarak hazırla. Her satır bir anı temsil eder. Zaman saniye cinsinden ve kesin artan olmalı. İki kamera aynı zaman tabanını kullanır. Piksel koordinatları kaynak görüntü ve kalibrasyonla aynı piksel düzleminde olmalı.

```json
{"timestamp_s":0.0,"observations":[{"camera_id":"cam1","pixel_xy":[640.0,360.0],"confidence":0.98},{"camera_id":"cam2","pixel_xy":[420.0,360.0],"confidence":0.96}],"stereo_seed":[18.0,10.0,0.0]}
{"timestamp_s":0.04,"observations":[]}
```

`stereo_seed` varsa pozitif yukarı dünya ekseninde metre cinsindendir. `players` isteğe bağlıdır. Boş gözlem dizisi ölçümsüz kareyi temsil eder.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python tools/ball_tracking/replay_imm_offline.py \
  --input data/observations.jsonl \
  --calibration assets/cameras.json \
  --output outputs/first_replay
```

Çıktı için yeni bir klasör seç. Ölçüm ilişkilendirme ön işlemesi için `--measurement-selection` ve gözlenen her kamera için `--camera-size CAM WIDTH HEIGHT` ver. Tüm seçenekler `--help` ile listelenir.

| Çıktı | İçerik |
|---|---|
| `frames.jsonl` | Kare bazında filtre ve offline takip alanları |
| `episode_*.json`, `failed_*.json` | Başarılı aralıklar veya başarısızlık tanıları |
| `recoveries.json`, `player_candidate_audits.json` | Onarım ve oyuncu adayı kayıtları |
| `summary.json` | Girdi ve kalibrasyon hash’leri, ayarlar, aralık durumu |

Replay kayıtlı gözlemle çalışır. Yeni görüntülerden gözlem çıkarmak için kayıt ve dedektör entegrasyonu ayrı bir adımdır.
