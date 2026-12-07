# Top takibi için IMM ve UKF teknik tasarımı

Amaç, senkron iki kameradan topun 3B konumunu kestirmek ve tek kamera kaldığında olası hareket biçimlerini belirsizlikleriyle izlemektir. Offline çözüm, sonraki gözlemlerle önceki aralıkları yeniden değerlendirir.

| Bileşen | Kod | Rol |
|---|---|---|
| Kamera geometrisi | `src/soccer_analyzer/geometry/` | Lens modeli, kamera dönüşümü, triangulation ve geri projeksiyon |
| İleri filtre | `tracking/ball_3d_ukf.py` | Nonlineer piksel ölçümleriyle durum ve kovaryans güncellemesi |
| Offline model seçimi | `tracking/ball_imm_offline.py` | Yerde, havada ve oyuncuyla hareket hipotezleri, beam seçimi ve smoothing |
| İlişkilendirme | `tracking/ball_measurement_selection.py` | İki görünümdeki adayların uyumu ve ölçüm alt kümeleri |
| Yerel onarım | `tracking/ball_segment_recovery.py` | Sorunlu pencerelerde alternatif çözüm |
| Fiziksel çevre | `tracking/ball_environment.py`, `tracking/wall_geometry.py` | Yüzey ve çarpışma geometrisi yardımcıları |

Durum vektörü `[X,Y,Z,Vx,Vy,Vz]`, birimler metre ve saniyedir. Yerde hareket yatay yavaşlama, havadaki hareket düşey yerçekimi, oyuncu modu ise ilişki ve hareket kanıtı kullanır. Bir görüntüdeki oyuncu hareketi derinliği tek başına belirlemez. Kamera dönüşümünün yükseklik işareti replay sınırında pozitif yukarı konvansiyonuna çevrilir.

UKF, sigma noktalarını hareket ve kamera modellerinden geçirir. Piksel artığı, inovasyon kovaryansıyla birlikte güncellemeyi belirler. IMM mod geçiş önseli ve gözlem olabilirliğini birleştirir. Offline beam, birden çok geçiş dizisini saklar ve aralık sonunda bir yol seçer. Smoothing seçilen yol üzerinde çalışır. Şut veya sekme gibi hız süreksizlikleri olay geçişiyle ele alınır.

Stereo uyumu, kameralar arası zaman hizası ve yeniden projeksiyonla birlikte değerlendirilir. Tek kamera kaldığında ışın boyunca derinlik belirsizliği artar. İki kamera da kaybolduğunda filtre hareket önseline dayanır. Bir stereo başlangıç konumu ve onu üreten iki piksel ölçümü aynı gözlemlerden türediği için kanıt iki kez sayılmamalıdır.

Oyun çizgileri, izlenebilir fiziksel zemin ve çarpışma yüzeyleri ayrı kaydedilir. Yüzeyler için uçlar, normal, yükseklik ve belirsizlik tanımlanır. Offline replay’de fiziksel yüzey entegrasyonu ayrıca ele alınacak. Mevcut saha ölçüleri kayıt kalibrasyonundan gelir.

## İki kamera için seçilen işlem hattı

Uygulama referansı, paralel kamera okuma, GPU ön işleme ve TensorRT FP16 batch 1’dir. Aynı YOLO26s çıkarımı top ve oyuncu kutularını üretir. Model girişi 3072×1728, saklanan kutular ve kamera projeksiyonları kaynağın 3840×2160 piksel uzayındadır.

1. Her kamera kendi okuyucusuna sahiptir. Bir sonraki kareyi okuma, mevcut kare çiftinin çıkarımıyla örtüşür. Her okuyucu en fazla bir sonraki kareyi hazırda tutar. Kayıtların orijinal zaman damgaları ve kalibrasyonları birlikte saklanır. Benchmark, iki 25 FPS kesiti kare indeksine göre eşleştirir. Genel kullanımda çiftleme kayıtların zaman hizasına dayanmalı ve eksik kamera gözlemleri açıkça taşınmalıdır.
2. GPU, her kameranın görüntüsünü sırayla ve batch 1 olarak işler. Görüntü GPU’da boyutlandırılır, RGB’ye çevrilir ve normalize edilir. Top ve oyuncu tespitleri aynı model geçişinden alınır. Kare numarası, zaman damgası, kamera kimliği, sınıf, güven skoru ve orijinal piksel kutusu saklanır. Bu kayıt, takip ve çizim deneylerinde tekrar kullanılabilir.
3. Top gözlemleri UKF’ye, belirsiz aralıklar offline IMM’ye gider. Sigma noktaları kamera başına toplu projekte edilir. UKF, kabul edilen gözlem için eşik kontrolünde hesaplanan ölçüm istatistiklerini aynı filtre durumundaki güncellemede kullanır. Çizim, ilgili aralığın offline çözümü tamamlandığında nihai konumları kullanır.

A100-SXM4 40 GB ve 4 vCPU üzerinde iki 4K kameradan 250 kare çifti işlendi. Süreler üçer koşunun medyanı. Motor derleme süresi ayrı tutuldu.

| Ayar | Decode beklemesi | Uçtan uca | Nihai 3B konum farkı, seri referansa göre |
|---|---:|---:|---:|
| Seri okuma, batch 1 | 4,15 sn | 21,97 sn | Referans |
| Paralel okuma, batch 1 | 0,11 sn | 17,92 sn | 247 ortak konumda 0 m |
| Paralel okuma, batch 2 | 0,11 sn | 17,82 sn | 247 ortak konumda en çok 0,018 m |

Paralel batch 1 yaklaşık 14 kare çifti/sn işledi. 60 dakikayı 20 dakikada işleme hedefi 25 FPS kaynakta 75 kare çifti/sn gerektirir. GPU ön işlemenin CPU ön işlemeye göre farklı piksel yuvarlaması bir önceki A/B koşusunda en çok 0,646 m nihai konum farkı ve bir ek top kutusu üretti. Yukarıdaki paralel okuma karşılaştırmasının üç kolu da aynı GPU ön işlemesini kullandı. Ölçümler referansla uyumu gösterir. Saha doğruluğu için bağımsız etiket gerekir.

Ölçümün uygulaması `tools/benchmark/modal_a100_parallel.py`, sonuçları `outputs/modal_a100_parallel_benchmark/timings.csv` ve `timings.json` içindedir. Bu seçim üretim entegrasyonunun referansıdır. Şu anda benchmark hattında çalışmaktadır.

## Oyuncu takibi tasarımı - ön düşünce, ana plan değil!

İlk sürüm, aynı YOLO çıktısından kamera başına kalıcı oyuncu kimliği ve güvenilir olduğunda saha düzleminde ayak konumu üretir. Kamera içi kimlik, kamera eşleşmesi ve topla ilişki ayrı kararlardır.

| Aşama | Tasarım |
|---|---|
| Kamera içi takip | Her kamera için ayrı ByteTrack durumu. Önce güçlü tespitlerle hareket ve kutu uyumu, sonra kalan izlerle düşük skorlu kutular değerlendirilir. Yüksek güvenli başlangıç eşiği ve düşük güvenli devam eşiği ayrı ölçülür. İki kamera aynı tracker durumunu paylaşmaz. |
| Kapanma ve kayıp | Kısa boşluklarda mevcut kimlik ve hareket tahmini zaman damgasıyla taşınır. Yeniden görülen kutu konum ve hareketle ilişkilendirilir. İki iz birbirine yakın ve seçenekler benzerse eşleşme belirsiz tutulur. Kayıp süresi, kamera FPS’i ve zaman damgalarıyla birlikte değerlendirilir. |
| Saha koordinatı | Ayak veya zemin teması güvenilir karelerde lens düzeltmesi ve saha geometrisiyle 2B zemin konumu çıkarılır. Ayak görünmüyorsa kutunun alt kenarı ölçüm olarak kullanılmaz. Kısa süre önceki konumdan tahmin taşınabilir. Güvenilir tahmin süresi dolarsa saha konumu boş kalır. |
| Kameralar arası kimlik | İkinci aşamada zaman uyumu, saha konumu ve hareket sürekliliğiyle eşleşme aranır. Eşleşme yeterli birkaç karede tutarlıysa ortak kimlik verilir. Birden fazla aday yakınsa kamera kimlikleri korunur. Görünüş özelliği gerekirse yalnızca kararsız eşleşmelerde denenir. |
| Olaylar | İlk çıktı topa yakınlık ve olası temas adayıdır. Oyuncunun gözlenmiş konumu, topun zamansal hareketi ve yön veya hız değişimi birlikte değerlendirilir. Topa sahip olma için birden fazla karede tutarlı ilişki gerekir. |
| Çizim | Kamera üzerinde kutu, kimlik ve gözlem durumu gösterilir. Saha görünümüne güvenilir zemin konumu ve nihai top konumu gider. Tahmini oyuncu izi ayrı görsel işaret taşır. |

İlk uygulama adayı `src/soccer_analyzer/perception/player_tracks.py` içindeki ByteTrack sarmalayıcısıdır. Entegrasyondan önce kurulu Ultralytics sürümüyle takip çıktısı alanları doğrulanmalıdır. Sarmalayıcı şu anda görüntü boyutunu sabit alır ve bütün çıktıları gözlenmiş kabul eder. İlk sürüm her kaydın gerçek boyutunu ve zaman bilgisini taşımalı, gözlenmiş kutuyu kısa süreli hareket tahmininden ayırmalıdır.

İlk veri sözleşmesi `camera_id`, `track_id`, `timestamp_s`, `bbox`, `confidence`, `observed`, isteğe bağlı `ground_xy_m` ve `ground_status` alanlarıdır. Kamera içi anahtar `(camera_id, track_id)` çiftidir. `global_id` yalnızca kameralar arası eşleşme doğrulanırsa doldurulur. Mevcut top-temas ve oyuncu-top ilişki bileşenlerine orijinal piksel kutusu ve gözlem durumu verilir. İlk entegrasyonda bu kanıt aday olarak raporlanır. Top filtresine etkisi sonradan ayrı A/B testinde açılır.

### İlk uygulama ve doğrulama sırası

1. Kayıtlı oyuncu kutularını iki bağımsız tracker’a bağla. Tek kamera testlerinde örtüşme, eksik tespit, kadraja giriş-çıkış ve yanlış kutu için kimlik değişimini ve iz kopmalarını ölç. Tespit, takip ve çizim sürelerini ayrı kaydet.
2. Güvenilir ayak ölçümlerini saha düzlemine aktar. Sadece üst gövdesi görünen oyuncunun konumunu kutunun alt kenarından üretmediğini test et. Gözlem ve tahmin durumunu çizimde ayır.
3. Kameralar arası eşleştirmeyi ve olay adaylarını ekle. Elle kanıtlanmış kısa kesitlerde yanlış eşleşme ve yanlış temas sayılarını ölç. Mevcut top takibini sabit girdiyle karşılaştır ve oyuncu kanıtının top kararlarına etkisini ayrı raporla.

İlk sürüm için oyuncu başına ağır model çalıştırma, sürekli görünüş çıkarımı ve 3B iskelet triangulation kapsam dışıdır. Kabul ölçümleri kamera başına kimlik değişimi ve iz kopma sayısı, geçerli saha konumu kapsamı, yanlış kameralar arası eşleşmeler ve kare çifti başına ek süre olacaktır.
