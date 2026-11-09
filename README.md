# Soccer Analyzer

İki sabit kamera görüntüsünden top konumunu ve oyuncu etkileşimlerini inceleyen bağımsız proje. Kamera ölçümlerini IMM–UKF hareket hipotezleri, ölçüm seçimi ve çevrimdışı yörünge düzeltmeleriyle birleştirir. Saha, duvar ve kale geometrisi aynı analiz çalışmasının parçalarıdır.

`futsal_track_tr` yalnızca inceleme referansıdır. Bu depoda onun uygulama kodu veya eski çalışma altyapısı bulunmaz. Kaynak sınırı [SOURCE_PROVENANCE.md](docs/SOURCE_PROVENANCE.md) dosyasında açıklanır.

## Yapı

- `src/soccer_analyzer/tracking/`: UKF, IMM, offline seçim/smoothing, kurtarma, oyuncu teması ve duvar fiziği.
- `src/soccer_analyzer/geometry/`: JSON kamera parametreleri, projeksiyon ve triangulation.
- `src/soccer_analyzer/perception/`: dedektör yardımcıları ve kamera başına ByteTrack adaptörü.
- `assets/calibration/`: açık JSON kamera parametreleri ve işaretli noktalar.
- `tools/ball_tracking/`: bize ait takip, replay ve inceleme araçları; bazı tarihsel deney araçları yerel eski çıktıları gerektirir.
- `tools/geometry_point_editor/`: saha/duvar nokta ve bağlantı editörü.
- `tools/visualization/render_final_scene.py`: onaylı sahnenin çizimi.
- `assets/scenes/futsal_final_v1/`: onaylı sahne ve görseller.
- `tests/`: bağımsız takip/geometri testleri.

## Kurulum ve test

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[inference,test]'
python -m pytest -q
python tools/ball_tracking/replay_imm_offline.py --help
```

Model ağırlıkları, videolar, veri setleri ve deney çıktıları Git dışında tutulur. Video çıkarımı için yerel model/video dosyaları gerekir. Bazı araştırma araçlarında makineye özel yollar vardır. Tamamen temiz ortam kurulumu ayrıca doğrulanmalıdır.

## Belgeler ve durum

- [Tek kamera 3D top takibi araştırması](docs/research/tek_kamera_3d_top_takibi.md)
- [IMM–UKF teknik tasarım](docs/TOP_TAKIBI_IMM_UKF_TEKNIK_TASARIM.md)
- [Geometri kuralları](docs/GEOMETRI_REFERANS_KURALLARI.md)
- [Repo ve yerel dosyalar](docs/PRIVATE_REPO_PREPARATION.md)

Kamera parametreleri ayrıştırmada değiştirilmedi. Kalibrasyonun fiziksel doğruluğu henüz doğrulanmış değildir. Onaylı saha görselinin `tracking_ready=false` durumu korunur. Sentetik testler, gerçek maçlarda ölçülmüş takip doğruluğu yerine geçmez.

Git'e alınacak dosyaları denetlemek için `python tools/repo/preflight.py` kullanılır. Kullanıcı açıkça istemedikçe commit veya push yapılmaz.
