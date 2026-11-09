# Genel top takip komutu

Yerel videolarda YOLO top tespiti ve oyuncu etkileşimli takip. Deneme klibine veya belirli bir saniyeye bağlı kural yoktur. Eski video denemeleri ayrı kalır. Veri etiketlerini ve model ağırlıklarını değiştirmez.

## Çalıştırma

Proje kökünden:

    /home/hasan/miniconda3/envs/super_saha/bin/python tools/ball_tracking/run.py \
      --source "/home/hasan/Downloads/01_18_18052026_cam1.mp4" \
      --start 0 --duration 20

Kendi video yolunu --source ile ver. Tüm videoyu işlemek için --duration seçeneğini çıkar.
Başka bir çalışma dizininden kullanacaksan run.py ve video yolunu tam yol olarak ver.

Her koşu otomatik olarak outputs/tracking/ altında yeni bir klasör oluşturur.
--output-dir ile özel klasör verebilirsin; dolu klasöre yazmayı reddeder.

## Varsayılan modeller

- Top: assets/models/yolom_best_v3.pt, ball sınıfı, input uzun kenar1920.
- Oyuncu: assets/models/best_clean.pt, player sınıfı, input uzun kenar1920.
- Model yolları --ball-model ve --player-model ile değişir.
- Sınıflar isimden bulunur. Farklı isim/ID için --ball-class ve --player-class kullan.
- CUDA varsa otomatik kullanılır ve FP16 açılır. --fp 32 veya --device cpu ile değişir.
- Mevcut super_saha ortamı ve projedeki Ultralytics bağımlılıkları kullanılır. Yeni paket indirilmez.

## Takip davranışı

- Takip en az iki uyumlu gözlemle doğrulanır.
- Takip başlangıcı/güçlü top gözlemi: --high 0.40.
- Takibi sürdürebilecek zayıf aday alt sınırı: --low 0.10.
- Zayıf adaylar dar hareket kapısıyla süzülür ve hız tahminini tek başına değiştiremez.
- Oyuncudan bağımsız kısa kayıpta sabit hız tahmini korunur: --free-gap 0.20 saniye.
- Top yakın zamanda bir oyuncu bölgesindeyken kaybolursa, oyuncu bağlantısı sürdükçe bölgesi tutulur. Varsayılan --interaction-gap 0 sabit süre sınırını kaldırır; bu bir top konumu veya kesin sahiplik değildir.
- Bu bölge bir etkileşim ihtimalidir. Topun elde olduğunu veya o oyuncunun topa sahip olduğunu kanıtlamaz.
- Bölge durumunda kesin top koordinatı JSON'da null olur. Böylece bölge tahmini ölçülmüş top noktası gibi kullanılamaz.
- Birden fazla oyuncu eşit derecede olasıysa kesin oyuncu seçilmez; durum uncertain olabilir.
- Hareketle doğrulanan güçlü top gözlemi oyuncu bağlamından önce değerlendirilir; oyuncu hızı topun hızının yerine yazılmaz.
- Tekme/sekme gibi ani yön değişimleri ayrı iki güçlü gözlemle doğrulanır. Eski yörünge kapısı bu adayları doğrulama öncesinde elemez.
- Oyuncu bölgesinde zayıf aday kesin top koordinatına çevrilmez. Uzak bir adayın oyuncu bağlamını değiştirmesi iki güçlü gözlem gerektirir.
- Oyuncu ID'leri kısa süreli yerel takip kimlikleridir; forma numarası veya kalıcı oyuncu kimliği değildir.
- Süre sınırları FPS'den bağımsız saniyelerle uygulanır. Geçerli decoder zamanları kullanılır; yoksa frame/FPS'e dönülür.
- Görüntü oranı korunarak1920 uzun kenarlı bir koordinat uzayı kullanılır. Dikey ve kare videolar1080 yüksekliğe zorlanmaz.
- Belirgin sahne kesimi veya zaman atlaması takibi sıfırlar. --no-scene-cut ile görünüm kontrolü kapanır.
- Görünüm kesim kontrolü sezgiseldir; her kamera geçişini yakaladığı garanti edilmez.

## Görsel açıklamalar

- Yeşil: güçlü top tespiti.
- Turkuaz: hareketle uyumlu zayıf top tespiti.
- Turuncu kesikli daire: serbest hareket tahmini.
- Mavi kesikli oyuncu kutusu: olası etkileşim bölgesi; kesin top noktası yok.

## Çıktılar

- tracked.mp4: açıklamalı video. Video dosyası yalnız kodlama başarıyla bitince bu adı alır.
- frames.jsonl: her karenin kaynak zamanı, durumu, top takip ID'si, gerçek gözlem ve normalize koordinatlar.
- config.json: argümanlar, model hash'leri, görüntü boyutları ve zaman politikası.
- summary.json: işlem durumu, tespit/tahmin/bölge sayıları, süre ve işlem hızı.
- Hata veya kullanıcı kesintisinde tamamlanan JSON satırları ve failed özeti korunur. Eksik video tracked.partial.mp4 olarak kalabilir.
- --max-speed 600: 1920 uzun kenara göre piksel/saniye taban hareket toleransı. Güçlü tespitlerden ölçülen hız arttıkça izin verilen hareket genişler; beklenen yörüngeden sapma ayrıca kontrol edilir. Son konum hafızası kayıpta korunur; sahne değişiminde sıfırlanır. Bu görüntü düzleminde ayarlanabilir bir sınırdır, fiziksel hız ölçümü değildir.
- --save-candidates, tüm top adaylarını ve oyuncu kutularını da kaydeder; uzun videoda JSON boyutu büyür.
- --no-video, yalnız analiz dosyalarını üretir.
- Çıktılar otomatik etiketleme değildir; hiçbir dataset etiketi yazılmaz.

Koordinatlar tracking_size uzayında; *_normalized alanları kaynak görüntü oranına göre normalize edilmiştir.
Tahmini kutular görüntü kenarını aşabilir; bunlar eğitim etiketi değildir.
Çıktı MP4'ü sabit metadata FPS'i kullanır. Değişken FPS videolarda analiz zamanı için JSON source_seconds alanını esas al.

## Hız seçenekleri

Modeller bir kez yüklenir, video bir kez çözülür, aynı görüntü iki modele verilir.
Varsayılan, doğruluğu karşılaştırılabilir tutmak için iki dedektörü de her karede çalıştırır.

- --player-every 2: oyuncuyu iki karede bir tespit eder. Aradaki hareket kısa süre tahmin edilir; temas anları kaçabilir.
- --player-imgsz 1280: oyuncu hesabını azaltabilir; uzak oyuncu kalitesini ölçerek kullan.
- --no-video: çizim ve kodlama maliyetini kaldırır.
- --ball-imgsz 2560: mevcut V3 için ayrı val deneyinde küçük-top kazanımı görüldü, hesap süresi arttı.
- --player-gap 0.12: oyuncu kutusunun ölçümsüz tutulabileceği süre. Seçilen tespit aralığı bunun dışına çıkarsa komut hata verir.
- JSON'daki processing_fps model yükleme, dosya okuma ve kodlama dahil koşu hızıdır; kısa klipte model ısınması etkiler.
- Bu sürüm TensorRT, streaming veya çoklu kamera füzyonu içermez.

Argümanlarda boşluk gerekir: örneğin --high 0.40, --player-every 2.

## Doğrulama

    /home/hasan/miniconda3/envs/super_saha/bin/python tools/ball_tracking/test_tracker.py

Kontroller:25/50FPS kayıp süreleri, dikey görüntü sınırları, oyuncu eşleştirmesi, belirsiz oyuncu teması, bağlamın sona ermesi, sahne kesimi ve önceden bildirilen yakalama olayı.

İşaretli video ground truth'u olmadan düzgün görünen takip, doğruluk kanıtı değildir. Yeni kamera ve maçlarda özellikle yanlış oyuncuya bağlanma, dışarıdaki ikinci top ve uzun kapanmaları gözden geçir.
