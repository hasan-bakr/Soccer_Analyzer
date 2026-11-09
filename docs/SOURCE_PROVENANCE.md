# Kaynak sınırı

`futsal_track_tr` yalnızca inceleme referansıdır; kaynak kodu bu depoya dahil edilmez.

`src/soccer_analyzer/tracking/` içindeki dokuz modül bu projede geliştirilmiş takip çalışmasıdır; referans projenin `src` ağacında bulunmaz. İsim alanları sadeleştirilmiş, algoritmalar korunmuştur. `perception/split_detector.py` de bu çalışmada eklenen bir araçtır. Geometri yükleyicisi ve oyuncu takip adaptörü bu ayrıştırmada bağımsız yazılmıştır. NumPy, SciPy, OpenCV ve Ultralytics normal harici bağımlılıklardır.

Referans projeden taşınan uygulama, Modal, olay analizi, şema, eski geometri ve test kodları kaldırılmıştır. Eski geometri algoritması yerine açık JSON kamera parametreleri kullanılır. İç/dış kamera matrisleri aktarımda değiştirilmemiştir; bu matrislerin fiziksel doğruluğu henüz doğrulanmamıştır.

Eski uygulamayı doğrudan çağıran `fusion_audit.py` kaldırılmıştır. Mevcut IMM replay araçları ve bize ait testler yeni pakete taşınmıştır. Oyuncu yerel kimlikleri artık doğrudan Ultralytics ByteTrack adaptöründen gelir; eski adaptörle birebir davranış eşitliği iddiası yoktur.

Eski kaynak ve Git bundle geri dönüş yedeği proje dışında tutulur ve bu deponun parçası değildir.
