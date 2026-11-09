# Fiziksel duvar modeli — ilk aşama, 2026-11-06

Çalışma yalnız Soccer_Analyzer içindedir. V5 referans ve V9 çıktıları değiştirilmedi.

## Oluşturulan yapı

`wall_geometry.py`, kamera-yerel işaretleri açık gruplardan düz yüzey parçalarına dönüştürür. Aynı P numarası kameralar arasında eşleşme değildir. Gruplar kodda açıkça listelenir; sıra takibiyle çevre kapatılmaz. İki uzun yan yüzey geçici duvar olarak kullanılabilir. Kale tarafındaki iki iz, açıklık uçları bilinmediği için `unresolved_goal_boundary` olarak kapalıdır. İşaretlerin kapsamadığı köşeler uzatılmaz.

Geometri: `outputs/evaluation/physical_walls_v1/physical_walls.json`.
Görsel: `outputs/evaluation/physical_walls_v1/physical_walls.png`.

Her kamera toplam eşit ağırlık taşır; noktaların dik yöndeki ayrışması ve piksel hassasiyeti korunur. Bant, kalibre edilmiş olasılıksal güven aralığı değildir; mevcut 8px hassasiyet varsayımına dayanan araştırma zarfıdır. Ortalanmış yüzey, kalibrasyon uyuşmazlığını çözmüş sayılmaz. Kamera görünürlüğü fiziksel geometriyi belirlemez; boş kör alan listesi görünür kabul edilmez.

`uncertain_contact_proposals`, nominal yüzey ve iki konum alternatifi için sürekli temas zamanı ve yansıyan hız üretir. Bunlar zorunlu çarpışma kararı veya olasılık değildir. Serbest hareket adayı korunmalıdır. Restitution=0.6, tangential_retention=0.9 ölçülmedi; deneysel varsayımlardır. Yükseklik bilinmediğinde havadaki top için duvar teması üretilmez.

## Henüz yapılmayan entegrasyon

Bu aşama IMM'ye bağlanmadı; V9'un 967s hatası henüz düzeltilmiş değildir. Duvar konum alternatiflerini durum kovaryansına taşımak, olası sekmeleri beam'e dal olarak eklemek, saha çizgisi cezasını fiziksel sınırdan ayırmak ve smoothing/refit içinde sekme olayının üzerinden düz hareketle geçmemek gerekir. 967s kale tarafı için kale direklerinin zemin uçları ayrıca gereklidir; tüm kale duvarını tek parça yapmak ağı duvara çevirir.

7 test geçti: geometrik kamera ayrışması, kale sınırının çarpışma üretmemesi, yaklaşma/uzaklaşma, eğik sekme, bilinmeyen yükseklik, kör alanların duvar olmaması ve konum alternatifleri.

Yeniden üretim: `python tools/ball_tracking/build_physical_walls.py` (proje Python ortamında).


## Kale köşeleriyle geometri — 2026-11-06

Kullanıcı alt–üst eşleşmelerini onayladı: K01/K05, K02/K06, K03/K07, K04/K08; iki kamerada aynı fiziksel köşe aynı ID. Orijinal işaretler değiştirilmedi. Kullanılan dosyanın SHA256 ve değişmez kopyası çıktı klasöründe bulunur.

Güncel araştırma geometrisi `outputs/evaluation/physical_walls_goals_v3/physical_walls.json`; v2 ilk izotropik belirsizlik denemesidir, kullanılmamalı. V3 açıklık payını yalnız duvar boyunca izdüşüm ve 8px duyarlılıkla hesaplar; duvara dik uyuşmazlığı duvar konum bandında korur. Alt noktalar z=0 kısıtıyla iki kameranın ham piksellerine en küçük karelerle oturtuldu. Üst noktalar serbest 3D ham-piksel optimizasyonuyla çözüldü; standart kale ölçüsü zorlanmadı, kamera kalibrasyonu değiştirilmedi.

Kale 1 tahmini genişlik 4.472m, üst noktalar 2.201–2.230m; Kale 2 4.288m ve 2.324–2.416m. Bunlar gerçek boyut doğrulaması değildir. Kale 2 alt köşelerinde serbest çözüm z=0.218–0.313m; z=0 uygulanınca kamera başına piksel artıkları 17.5–41.8px. Kamera-yerel zemin tahminleri derinlik yönünde yaklaşık 1.4–1.9m ayrışır. Kalibrasyon/işaret uyumsuzluğu çözülmedi; fizik bandına ve geometri denetimine açıkça taşındı. Duvarlar yalnız gözlenen aralıklar içinde kesildi; eksik köşeler kapatılmadı. Kale ağı ve kör bölge duvar sayılmadı. Duvar yüksekliği hâlâ bilinmiyor; bu nedenle havadaki topa duvar teması verilmez.

967.206477895s V9 x/P yolundan alınan konum/hız ile 0.6s ileri geometri kontrolünde bir sekme adayı üretildi: `end_x_high_after_goal`, nominal yüzeyden -0.956m normal kayma, yaklaşık 0.118s sonra temas. Bu, modelin belirsiz duvar ailesinde sekmeyi temsil edebildiğini gösterir; ölçülmüş temas zamanı veya düzeltilmiş nihai yol değildir. Mevcut adaylar yalnız üç duvar konum örneğidir, sürekli olasılık dağılımı değildir. Serbest hareket adayı sonraki IMM entegrasyonunda korunmalıdır.

9 test geçti. Kale açıklığında çarpışma oluşmaması, açıklık dışı duvarın çalışması, gözlenmemiş uçların uzatılmaması ve direk/duvar uyuşmazlığının belirsizliği artırması ayrıca test edildi. İlgili kamera üstü görsellerde sarı artı kullanıcı noktası, yeşil daire çözülen noktanın yeniden projeksiyonudur.

Takip/beam/refit entegrasyonu yapılmadı; V5/V9 yeniden çalıştırılmadı veya değiştirilmedi. Sonraki adım fiziksel duvar olayını IMM hipotez dalı olarak eklemek ve smoothing/refit dinamiklerini olayda bölmek; 967s kısa penceresinde serbest/seken adayların ham ölçüm uyumunu değerlendirmektir.
