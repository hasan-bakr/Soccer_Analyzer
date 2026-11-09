# Private repo hazırlığı

Bu klasör bağımsız Git çalışma köküdür. Remote, commit veya push kullanıcı açıkça istemeden oluşturulmaz. GitHub görünürlüğü yerel Git ayarı değildir; remote depo açılırken private seçilmelidir.

## Git kapsamında

Uygulama/araç kaynakları, mevcut testler, bağımlılık listeleri, teknik belgeler, açık JSON kalibrasyon dosyaları ve son onaylı sahnenin görselleri/geometrisi.

## Yerelde korunup Git dışında kalanlar

Model ağırlıkları ve ONNX/TensorRT dosyaları (`assets/models/`), görüntü/video, veri setleri, `data/` içindeki salt okunur 2D kilitler ve kalibrasyon yedekleri, `reports/`, `outputs/`, `archive/`, ham işaretleme görüntüleri, gizli ortam dosyaları.

Son sahnenin yeniden üretimi yerel `assets/scenes/futsal_final_v1/inputs/` ve `data/geometry_locks/` varlıklarını da gerektirir. Bunlar Git dışında tutulur; kaybolmamaları için ayrı yerel/özel yedekleme gerekir. Model ve veri dosyaları silinmez.

## Kontrol

`python tools/repo/preflight.py` komutunu çalıştır. Dosya adları ve satırlar raporlanır; olası anahtarların değerleri çıktıya basılmaz. Bu tarama gizli bilgi bulunmadığının mutlak garantisi değildir.

Yayınlamadan önce `git status --short` ve `git diff --cached --stat` ile gerçekten gönderilecek dosyalar incelenmelidir. Mevcut araştırma metni kaynak belgedir; uygulamanın tamamlandığına veya fiziksel doğruluğa dair doğrulanmış sonuç olarak okunmamalıdır.
