> Güncel uygulama: `src/soccer_analyzer/`. Aşağıdaki eski `futsal_track_tr` yolları tarihsel notlardır; güncel kod bağımlılığı değildir. Referans uygulama bu depodan çıkarılmıştır.

# Top takibi: IMM-UKF ve çevrimdışı yörünge düzeltme

Sürüm: 1.2 — 2026-11-05
Durum: Onaylanan mimarinin teknik tasarımı; uygulanmış özelliklerin listesi değildir.
Referans: `../tek_kamera_3d_top_takibi.md`

## 1. Amaç ve bağlayıcı kapsam

Amaç topun doğru kişide ve doğru konumda olduğunu bilmek veya belirsizliğiyle tahmin etmektir. İki sabit kameradan biri topu kaybettiğinde konumdan vazgeçilmez. Çevrimdışı işlemde sonraki gözlemler geçmiş belirsizliği azaltmak için kullanılır.

v1.2 kapsam değişikliği: verilen ball tespitinin doğru nesneye ait olduğu artık zorunlu varsayım değildir. Kamera ölçümlerinin hedef topa mı, başka bir nesneye mi ait olduğu Bölüm 20 ile ayrıca değerlendirilir. Detector eğitimi bu çalışma kapsamı dışındadır. Doğru nesneye ait ölçümün merkezi de hatalı olabilir. Bölüm 15–19 önceki varsayımla üretilmiş uygulama/deney kayıtlarıdır.

Bağlayıcı kararlar:
- İki kamera görürken mevcut UKF/stereo yaklaşımı normal akıştır; tek kamera aralıkları yanında temas/yön değişimi ve yeniden edinim de çoklu hipotez çözümünü başlatabilir.
- IMM yerde, havada ve oyuncuyla hareket modellerini içerir; olasılıklar ve kovaryanslar kullanılır.
- Standart IMM karıştırması uygulanır. Sadece birbirinden bağımsız üç tahmin çalıştırmak IMM sayılmaz.
- Çevrimdışı çıktı tek tutarlı yörüngedir. Modların ağırlıklı ortalaması veya kare bazında en yüksek modun seçimi nihai çizim değildir.
- Hipotez geçmişi, model geçişleri ve sonraki güvenilir ölçümlerle bir hareket dizisi seçilir; geçmiş bu diziye koşullu düzeltilir.
- Oyuncu bbox, oyuncu kimliği ve zaman içindeki hareket sisteme eklenir.
- Topun hareket durumu ile oyuncuyla ilişkisi ayrı tutulur.
- Sabit 0,4 saniye sonunda oyuncu ilişkisini bırakma kuralı kullanılmaz.
- Belirsizlik gizlenmez; gözlem ve tahmin görselde ve kayıtta ayırt edilir.
- Mevcut etiketler, donmuş veri setleri ve modeller bu çalışma nedeniyle değiştirilmez. Yerel çalışma yapılır; commit/push yapılmaz.

## 2. Varsayımlar ve önkoşullar

Kamera iç/dış parametreleri, lens modeli, saha eksenleri, birimler ve kamera zaman farkı açıkça kaydedilir. Kalibrasyon ve senkron doğrulanmadan 3D başarısı iddia edilmez. Önceki prototipte kullanılan kalibrasyonun başka kayda uygun olduğu varsayılmaz.

Dünya koordinatları metre, zaman saniye; görüntü ölçümleri piksel cinsindedir. Yeniden boyutlandırılmış görüntülerin koordinat dönüşümü açık olmalıdır. Lens düzeltmesi iki kez uygulanmaz. Gerçek top çapı konfigürasyondur; futbol/futsal topu çapı örtük sabit değildir.

Z, top merkezinin yerden yüksekliğidir. Yerde hareket için Z=top yarıçapı kullanılır. Eski sistem Z=0 kullanıyorsa adaptörde açık dönüşüm tanımlanır; iki anlam karıştırılmaz.

İki kameranın görmesi tek başına güvenilir stereo demek değildir: zaman uyumu, geometri, yeniden projeksiyon hatası ve belirsizlik kontrol edilir. Kullanılamayan kamera ölçümü varsa etkili tek kamera rejimi uygulanır.

## 3. Bileşenler

1. Girdi/adaptör: zaman eşleşmiş ball ve player gözlemleri, kalibrasyon.
2. Oyuncu takibi: kamera içi kalıcı kimlikler ve hareket belirsizliği.
3. Kameralar arası kişi eşleştirme: ayrı modül; belirsiz eşleşmeyi zorlamaz.
4. Oyuncu–top ilişki kestirimi: kontrol eden kişi, son temas, ilişki güveni.
5. Görünürlük yöneticisi: iki kamera, tek kamera, hiç kamera.
6. İleri kestirim: mevcut UKF ve tek kamera aralıklarında IMM-UKF.
7. Hipotez/geçiş geçmişi deposu.
8. Çevrimdışı model dizisi seçimi ve koşullu URTS düzeltmesi.
9. Tek yörünge çizimi, tanılama çıktıları ve değerlendirme.

## 4. Girdi ve çıktı sözleşmesi

Her kare: frame_id, gerçek timestamp, camera_id, görüntü boyutu, kalibrasyon sürümü.
Ball gözlemi: merkez (u,v), bbox xyxy, detector confidence, görünürlük/kalite bilgisi, ölçüm kovaryansı. Eksik ölçüm sıfır koordinat olarak verilmez.
Player gözlemi: bbox, kamera içi track_id, varsa global_id, hareket tahmini, takip güveni ve belirsizlik. Pose/el/ayak noktaları isteğe bağlıdır; ilk sürümün zorunlu girdisi değildir.

Her zaman adımı çıktısı:
- konum [X,Y,Z], hız [Vx,Vy,Vz], kovaryans;
- görünürlük rejimi ve gözlem/tahmin kaynağı;
- üç modun olasılığı ve çevrimdışı seçilmiş mod;
- kontrol eden oyuncu: kimlik / belirsiz / yok;
- son temas eden oyuncu: kimlik / bilinmiyor;
- konum güveni ve oyuncu ilişkisi güveni ayrı;
- temas/geçiş olayı ve güveni;
- ileri sonuç ile çevrimdışı düzeltilmiş sonuç ayrı.

Son temas yalnız yakınlıktan kesin gerçek olarak atanmaz. Bbox takibi bozulursa oyuncu ilişkisine ait belirsizlik de büyür.

## 5. Oyuncu–top ilişkisi

Yakınlık tek başına kontrol değildir. Zaman içinde bbox'a göre bağıl konum, birlikte hareket, oyuncudan ayrılma ve rakip oyuncuların açıklama gücü değerlendirilir.

Elde taşıma ve ayakta sürme aynı fiziksel bağ değildir. İlk sürümde genel oyuncuyla hareket modeli kullanılır; yeterli kanıt olmadan elinde/ayağında etiketi üretilmez. Oyuncu bbox merkezi topun 3D konumu olarak atanmaz.

Kamera başına bağıl top konumu bbox genişlik/yüksekliğiyle normalize edilerek takip edilebilir. Son güvenilir bağıl konum ve oyuncu hareketinden bir görüntü tahmini üretilebilir; bunun kovaryansı oyuncu hareketi, bbox değişimi ve görünmezlikle büyür. Bu, bağımsız yeni ball gözlemi değildir. Aynı ball gözleminden türetilen ilişki sinyali bağımsız ölçüm gibi ikinci kez filtreye verilmez.

Birden fazla oyuncu ilişkiyi açıklıyorsa kişi adayları korunur veya ilişki belirsiz bırakılır. Şutla top uzaklaşınca kontrol sona erer; son temas bilgisi korunabilir. Görünmezlik süresi tek başına ilişkiyi kesin sürdürmek veya kesmek için yeterli değildir.

## 6. Görünürlük rejimleri

### İki kamera
Mevcut UKF, güvenilir iki kamera ölçümleriyle güncellenir. Son durum ve belirsizlik saklanır. Tek kameradan dönüşte stereo ölçüm anında kusursuz çapa sayılmaz; belirsizliğiyle kullanılır.

### Tek kamera
Son güvenilir durumdan üç mod başlatılır. Başlangıç olasılıkları önceki hareket ve ilişkiye bağlıdır; zorunlu eşit değildir. Aynı aralıkta her kare yeniden başlatılmaz. Modeller karıştırılır, öngörülür ve görünen kameranın ölçümüyle güncellenir.

### Hiç kamera
Aktif modlar ölçümsüz öngörü yapar; oyuncu hareket bilgisi varsa ilişkisel model kullanır. Belirsizlik büyür. Güven yetersizse çıktı belirsiz/kayıp olur; sonsuza kadar kesin top noktası çizilmez. Eski UKF süre eşikleri bu tasarıma otomatik taşınmaz; deneyle belirlenir.

İlk güvenilir stereo hiç yoksa kesin 3D başlangıç varsayılmaz. Tek kameradan başlatma ayrı açık tasarım konusudur; başlangıç geniş derinlik belirsizliği taşımalı veya 3D henüz hazır değil çıktısı vermelidir.

## 7. IMM-UKF matematiği

Ortak temel durum x=[X,Y,Z,Vx,Vy,Vz], kovaryans P. Oyuncu ilişkisi ve mod olasılıkları ayrı veridir. Farklı boyutlu model durumları gerekirse açık durum eşleme tanımlanır; ilk sürüm ortak 6 boyut kullanır.

Modlar i∈{ground,air,player}. Önceki olasılık μ_j, geçiş matrisi p_ji=P(m_k=i|m_(k−1)=j). Satırlar normalize edilir. Geçişler Δt'ye bağlı ele alınır; FPS değişimi aynı fiziksel davranışı değiştirmemelidir.

Önsel mod olasılığı:
 c_i = Σ_j p_ji μ_j
Karıştırma ağırlığı:
 μ_(j|i) = p_ji μ_j / c_i
Karıştırılmış durum:
 x0_i = Σ_j μ_(j|i) x_j
Karıştırılmış kovaryans:
 P0_i = Σ_j μ_(j|i) [P_j + (x_j−x0_i)(x_j−x0_i)^T]

Her model kendi f_i(x,Δt) ve Q_i ile UKF öngörüsü yapar. Görüntü fonksiyonu h_camera(x), lens ve kalibrasyonla beklenen pikseli üretir. Artık r_i=y−ŷ_i ve inovasyon kovaryansı S_i hesaplanır.

log L_i = −0.5 [r_i^T S_i^−1 r_i + log|S_i| + d log(2π)]
μ_i = normalize(c_i L_i)

Log-space/log-sum-exp kullanılır. Yalnız piksel mesafesi veya Mahalanobis uzaklığı olasılık değildir; determinant terimi de gereklidir. Eksik ölçümlerde yalnız geçiş önseli uygulanır. Güven değeri doğrudan doğruluk olasılığı kabul edilmez.

Sayısal işlemler açık ters yerine Cholesky/lineer çözüm kullanır. Kovaryans simetrisi ve pozitif yarı belirliliği denetlenir; jitter uygulanırsa kaydedilir. UKF sigma parametreleri ve Q/R sürümlü konfigürasyondur.

Standart IMM birleşik momenti tanılama/çevrimiçi ihtiyaç için saklanabilir. Nihai çizim bu ortalama değildir. IMM karıştırması tüm alternatif yolları korumaz; çevrimdışı geçmiş seçimi ayrıca gereklidir.

## 8. Hareket modelleri ve ölçümler

Ground: merkez yüksekliği top yarıçapına yakın, dikey hız sıfıra yakın; yatay hareket ve yavaşlama. Kısıtlar kovaryansla tutarlı uygulanır; keyfi koordinat kırpması çözüm değildir.
Air: sabit yatay hız ve düşey yerçekimi başlangıç modelidir. Uçuşun temel denklemi p'=p+vΔt+0.5gΔt², v'=v+gΔt. İlk sürümde bilinmeyen spin, Magnus ve drag parametreleri birlikte kestirilmez.
Player: oyuncu hareketine ve son gözlenmiş bağıl top konumuna bağlı öngörü/kısıt. Oyuncunun 2D hareketi tam 3D hız ölçümü değildir; ışın yönündeki belirsizlik korunur.

Şut, yakalama, yer/duvar teması hareket süreksizliği olabilir. Model geçişi veya olay koşullu hız sıfırlama/kovaryans artırımıyla temsil edilir. Oyuncu şut attığında sadece eski yavaş hareketin kapısında reddetmek doğru davranış değildir. Saha sınırları duvar/kale geometrisiyle ayrı tanımlanır; homografi tek başına tüm çarpışma yüzeylerini vermez.

Kutu boyutu: bilinen çap ve projeksiyonla yardımcı ölçüm. Z≈fD/h yalnız yaklaşık geometrik ipucudur. Küçük, örtülü, bulanık kutularda R büyütülür veya boyut ölçümü kapatılır. Merkez ve boyut hatalarının korelasyonu göz ardı edilmemelidir. Önce stereo aralıklarda boyut–mesafe uyumu ölçülür.

İki kamera piksel ölçümleri ile aynı ölçümlerden üretilen triangulation bağımsız kanıtlar gibi birlikte sayılmaz. Triangulation başlangıç/denetim olabilir; güncellemede veri kaynağı korelasyonu yönetilir.

## 9. Hipotez geçmişi ve çevrimdışı seçim

Her adımda mod başına filtrelenmiş/tahmin edilmiş x,P, ölçüm olabilirliği, geçiş olasılığı, olaylar ve smoother çapraz kovaryansları saklanır. Oyuncu aday ilişkileri de sürümlenir.

İlk uygulanabilir yöntem: sınırlı genişlikte model-geçiş yolları tutan beam yaklaşımı. Her yol geçmiş log-olabilirlik ve geçiş maliyetiyle puanlanır; her yolun koşullu durum kestirimi bulunur. IMM marjinallerini çarpmak tam yol olasılığı sayılmaz. Sadece IMM loglarından çıkarılan Viterbi benzeri yaklaşım kullanılırsa bunun yaklaşık olduğu açıkça belirtilir.

Beam genişliği, düşük olasılık tabanı ve eleme penceresi deney parametresidir. Tek karede düşük puan alan fiziksel olarak mümkün yol hemen silinmez. Sayısal bozukluk veya kesin fiziksel çelişki ayrı reddetme nedenidir. Tüm yollar uyumsuzsa yeniden edinim/belirsiz çıktı üretilir; zorla kazanan atanmaz.

İkinci kamera döndüğünde kısa bir doğrulama penceresindeki ölçümler de değerlendirilir. Video biterse mevcut kanıtla seçim yapılır. Tek kamera devam ederken kesin 3D doğruluk iddia edilmez. Tek mod yerine oyuncuyla→uçuş→zemin gibi bir mod dizisi seçilebilir.

## 10. Geriye dönük düzeltme

Seçilen yol üzerinde gerekirse koşullu ileri UKF yeniden çalıştırılır; ardından URTS backward pass yapılır.
 C_k = Cov(x_k, x_(k+1)^−)
 D_k = C_k (P_(k+1)^−)^−1
 x_k^s = x_k + D_k (x_(k+1)^s − x_(k+1)^−)
 P_k^s = P_k + D_k (P_(k+1)^s − P_(k+1)^−) D_k^T

C_k uygun sigma noktalarının yayılımından saklanır/hesaplanır. Şut/sekme/yakalamada aynı serbest uçuş geçişi üzerinden smoothing yapılmaz. İlk sürüm olay sınırlarında parçalara ayırabilir; olay geçiş modeli eklenirse düzeltme onunla yapılır.

GTSAM faktör grafı alternatif ileri aşamadır, ilk sürüm zorunluluğu değildir. Yerel optimizasyon tüm hipotezleri kendiliğinden çözmez veya global optimum garanti etmez. Referans rapordaki kusursuz yörünge, kesin stereo ve otomatik %99 doğru mod iddiaları garanti olarak alınmaz.

## 11. Kayıt, görselleştirme ve tekrar üretim

Ham ölçümler değişmez tutulur. Her koşu model/hash, kod sürümü veya dosya hashleri, config, kalibrasyon, zaman eşlemesi ve kaynak video kimliğini kaydeder. Yeniden inference gerektirmeden tracker karşılaştırması yapılabilmelidir.

Kamera çizimlerinde gözlenen top, ileri tahmin, çevrimdışı sonuç ayrı renk/açıklama taşır. Tek nihai yörünge üzerinde mod ve belirsizlik gösterilir. Oyuncu kimliği ve ilişki güveni görünürdür. Alternatif yollar yalnız tanılama görünümündedir.

Durum dosyaları: gözlem kayıtları, ileri IMM kayıtları, seçilen mod/oyuncu dizisi, düzeltilmiş yörünge, olaylar, değerlendirme özeti. Başarısızlık ve fallback nedenleri kaydedilir. Konfigürasyon veya girdi değişince eski cache sessizce kullanılmaz.

## 12. Testler ve kabul ölçütleri

Karşılaştırmalar aynı ham top/oyuncu gözlemleri üzerinde yapılır: mevcut UKF; IMM; IMM+oyuncu ilişkisi; IMM+oyuncu+offline düzeltme. Boyut ölçümü ayrıca aç/kapa karşılaştırılır.

Zorunlu senaryolar:
- yerde pas, havalanan şut, hızlı şut;
- uzun elde tutma ve topu yere koyup bekleme;
- oyuncu arkasında tek kamera kaybı;
- oyuncular arası mücadele ve belirsiz sahiplik;
- yer/duvar sekmesi;
- iki kamera kaybı ve yeniden görünme;
- tek kamera aralığı sonunda stereo dönmemesi;
- player ID değişimi, yanlış kamera eşleşmesi ve zaman/kalibrasyon hatası.

Ölçüler: gözlenen piksellere yeniden projeksiyon hatası, bağımsız güvenilir referans varsa 3D hata, doğru kişi oranı, yanlış kişide kalınan süre, ilişki değişim gecikmesi, konum sıçramaları, tahmin kapsamı ve belirsizlik kalibrasyonu. Düz çizgi tek başına başarı değildir. Aynı ölçümlerle hem optimize edip hem bağımsız doğruluk iddia edilmez; saklanan kamera ölçümleri test için kullanılabilir.

Sayısal testler: IMM normalizasyonu/karıştırma kovaryansı, eksik ölçüm, değişken Δt, mod geçişi, koordinat dönüşümü, tek-kamera derinlik belirsizliği ve temas sınırında smoothing. Sentetik bilinen yörüngeyle önce doğrulanır.

Sayısal başarı eşikleri baseline ölçümünden sonra önceden belirlenir; henüz onaylanmış eşik yoktur. Kazanç, yanlış sahiplik veya yanlış konumda ısrar pahasına kabul edilmez.

## 13. Uygulama sırası

A. Mevcut UKF kodu ve veri sözleşmesi denetlenir; çalışan baseline sabitlenir.
B. Kalibrasyon/senkron doğrulanır; player bbox ve kamera içi track kimlikleri eklenir.
C. Oyuncu ilişkisi ölçülür ve görselleştirilir; henüz UKF'yi zorlamadan incelenir.
D. Ortak durumlu üç model ve IMM matematiği eklenir; tek kamera geçişleri doğrulanır.
E. Hipotez geçmişi ve çevrimdışı yol seçimi eklenir.
F. Koşullu URTS ve tek nihai yörünge çıktısı eklenir.
G. Kutu boyutu yardımcı ölçümü ve gerekli ise daha ayrıntılı fizik ayrı deneylerle değerlendirilir.

Her aşamada ne değiştiği, neden değiştiği ve ölçülen sonucu kullanıcıya kısa ve anlaşılır biçimde bildirilir. Uygulama tamamlanmadan belgeye uygulanmış diye işlenmez.

## 14. Açık kararlar ve değişiklik yönetimi

Deneyle belirlenecekler: Q/R, mod geçişleri, beam genişliği, eleme süresi, ilişki özelliklerinin ağırlıkları, stereo doğrulama penceresi, güven/kayıp kriterleri, top çapı, saha çarpışma geometrisi ve ilk stereo olmadan başlangıç yöntemi.

Pose eklenmesi, ileri aerodinamik, faktör grafı ve gecikmeli canlı kullanım ayrı sonraki kararlardır. Bu özellikler mevcutmuş gibi raporlanmaz.

Mimari değişikliklerde bu belge güncellenir; tarih, neden, değişen davranış ve karşılaştırma sonucu eklenir. Kullanıcının yeni kararı önceki kararı değiştirebilir; eski kararın neden değiştiği korunur.

### Değişiklik kaydı
- 2026-11-04 / v1.0: Kullanıcıyla onaylanan tek-kamera IMM-UKF, oyuncu ilişkisi, çevrimdışı mod dizisi seçimi ve URTS tasarımı kaydedildi. Kod uygulanmadı.

## 15. Uygulama durumu — 2026-11-04

Güncel bağımsız uygulama `src/soccer_analyzer/tracking/ball_imm_offline.py` içindedir. Gerçek IMM karıştırması ve Gaussian log-olabilirlik; ayrıca koşullu durum taşıyan sınırlı beam, ebeveyn bağlantılı hipotez geçmişi, çevrimdışı yol seçimi ve mod geçişinde kesilen URTS eklendi. `tools/ball_tracking/replay_imm_offline.py` kayıtlı UKF gözlemlerini kullanır; yeniden detector inference yapmaz. İki kamera baseline'ı korunur; tek/hiç kamera aralığı ve sonrasındaki stereo doğrulama bağlamı ayrı işlenir.

Henüz ana uygulamanın varsayılan tracker'ı değiştirilmedi. Player bbox/kimlik ilişki kestiricisi bağlı değildir. Player model API'si dışarıdan metrik hız ve kovaryans kabul eder; bunlar yoksa player dalı kapalıdır. Bu, bbox tabanlı oyuncu kontrol modelinin tamamlandığı anlamına gelmez. Legacy z=0 konvansiyonu bu ilk modülde açıkça korunur. Kutu boyutu, hava direnci ve Magnus eklenmedi. Beam sınırlı yaklaşık aramadır; kalite garantisi değildir.

Hatalı aralıklarda runner baseline'ı korur, summary'de nedeni kaydeder. Karma IMM Gaussian'ı geçersizleşirken koşullu yollar geçerliyse tanılama IMM'si bu yollardan açıkça kayıt düşülerek yeniden başlatılır. Kalibrasyon/senkron doğrulanmamış mevcut klip yalnız çalışma testi sayılır. Sayısal test ve gerçek koşu raporları uygulama ilerledikçe güncellenir.

## 16. Deneysel fizik denetçisi ve yeni sahne — 2026-11-04

Kullanıcı kararı: 1492,01 saniyesi öncesindeki sahne çıkarıldı. Yeni kesit ilk uygun kareden (1492,015910s) başlıyor; 876 kare korunarak 1526,987219s son karesine uzatıldı. Başlangıçta filtre sıfırlandı; önceki sahneden posterior taşınmadı. 479 çift kamera karesi önbellekten kullanıldı, 397 çift için yeni inference yapıldı.

UKF hareket modeli ve ayrı fizik denetçisi vardır. Ground modeli 0,8 m/s² yavaşlama kullanır. Mod değişimindeki hız standart sapması 8 yerine 0,5 m/s; yüksek belirsizlik yalnız hareket olayı adayında açılır. Görüntüde üç ardışık yüksek skorlu ölçümden hız değişimi adayları çıkarılır. Bu, oyuncu teması veya kesin 3D şut ölçümü değildir.

Deneysel ilk sınırlar: ground hız 30m/s, air hız 50m/s; ivme 80m/s², olay adayında 600m/s²; ölçüm konum düzeltmesi 0,75m; trapez hız entegrasyonu ile konum farkı 0,35m; saha kenarı toleransı 0,3m; yükseklik üst sınırı 7,5m. Bu sayılar doğrulanmış saha parametreleri değildir. Saha dışı/hız/ivme/konum-hız tutarsızlığı aday reddi olarak kaydedilir. Havadayken doğrudan ground'a geçerek yüksekliğin sıfırlanması engellenir. Olaylarda smoothing kesilir. Smoothing sonrası tüm hareket parçası yeniden kontrol edilir; uygunsuzsa o parça ileri seçilmiş yola döner ve işaretlenir.

Yeni ve eski UKF testleri toplam 16 test geçti. Gerçek yeni kesitte 23 aralıktan yalnızca 7'si tamamlandı, 16'sında beam tükendi. Bu sonuç kalite artışı olarak sunulamaz. Kontroller, önceki fizik dışı hareketleri elemekle beraber meşru posterior düzeltmelerini de hareket sıçraması sanabilir. Bu ayrım sonraki tasarım işidir; daha çok aralık geçsin diye sınırlar sessizce gevşetilmedi. Player ilişkisi ve kalibrasyon/senkron doğrulaması hâlâ eksik.

Sonuçlar: `outputs/evaluation/imm_physical_scene1492_v2/physical_audit.json`; video `outputs/video/imm_physical_scene1492_v2/`. Eski UKF yedeği yeni fizik kontrolünden geçmiş sonuç değildir ve videoda ayrı kaynak etiketiyle belirtilir. 3D sahada yalnız nihai çıktı vardır; alternatif panelde mod ve hızlar gösterilir.

## 17. Oyuncu temas adayları ve hız değişimli dallanma — 2026-11-05

Uygulandı: aynı Small ball+player modelinden sınıf 1 player kutuları (3072, FP16, alt eşik 0,25), mevcut PackageByteTrackPlayerTracker ile kamera içi kimlikler. Aktivasyon 0,4, en az 3 ardışık frame. Ball ölçümleri yeniden üretilmedi/değiştirilmedi. Kamera kimlikleri ayrı ad alanındadır; kameralar arası kişi eşleştirmesi yapılmış sayılmaz.

`player_ball_contact.py`: ±0,24s pencerede sürekli konumlu iki parçalı piksel doğrusu, önce/sonra en az üç ölçüm, 0,16s'ye kadar gözlem boşluğu. En az 35 derece ve 120px/s hız değişimi, parça uyum hatası <=18px ve tek doğruya göre hata oranı <=0,65. Bbox yakınlığı kenardan oyuncu yüksekliğinin %10'u +4px; oyuncu kutusunun kısa zaman komşuluğu kullanılır. Bunlar deneysel eşiklerdir. 0,28s olay NMS uygulanır. Tek başına bbox yakınlığı sahiplik/temas değildir. Birden fazla kişi adayı belirsiz bırakılır; owner=None kalır.

Temas adayı, aynı ground/air modeli içinde ayrı bir hız değişimli geçiş açar. Eski hızla devam dalı da korunur. Yeni hız, temas anındaki konumu sabit tutarak sonraki en çok 0,28s piksel ölçümlerinden önerilir; ground veya air fiziğiyle uydurulur. Gelecekten türetilen hız bağımsız 3D ölçüm sayılmaz. Öneri uyum hatası ayrı likelihood olarak skora eklenmez; her zaman adımının piksel likelihood'u bir kez kullanılır. Sabit geniş hız kovaryansı kullanılır; yine de veriyle yönlendirilen sınırlı beam yaklaşık bir yöntemdir, posterior olasılıklarının kalibrasyonu garanti değildir. Dal maliyeti 3 log birimdir. Çok zayıf / fizik dışı öneriler reddedilir.

Temasta hız sürekliliği aranmaz, konum sürekliliği korunur. Temas sonrası olağan hız/ivme/saha kontrolleri çalışır. Smoothing temas sınırını geçmez. Tamamlanan çevrimdışı aralığın seçilen son durumu sonraki baseline'a aktarılır; eski hız anında geri yüklenmez. Temas adayları, iki kamera görünürken de değerlendirme aralığı başlatabilir.

İlk gerçek kesitte 22 temas adayı bulundu. Kullanıcının verdiği 1506,724 çevresindeki olay genel kurallarla 1506,764'te, cam2:player:0004 yakınında yaklaşık 82 derece görüntü yön değişimi olarak yakalandı. 1506,804'teki boş kare korunarak 1506,844 sonrası yeni yönde dal seçildi. Bu insan tarafından doğrulanmış temas veya kalibre edilmiş 3D hız değildir.

Doğrulama: 19 sayısal test geçti; tek kare kaybında temas, yalnız yakınlıkta temas üretmeme, oyuncu kanıtı olmadan bu katmanda temas üretmeme ve hız değişimli dal seçimi dahil. Aynı gözlemlerle kontrol koşusu 7/23 aralık, temas+devam aktarımı koşusu 13/25 aralık tamamladı. Aralıklar değiştiğinden bu oranlar doğrudan doğruluk kazanımı sayılmaz. Kayıtlar ve temas kapalı/açık karşılaştırması `outputs/evaluation/imm_player_contact_scene1492_v2/` içindedir.

Hâlâ eksik: uzun süre elde/ayakta taşıma modeli, güvenilir sahiplik, el/ayak pose, kamera arası kimlik, doğrulanmış kalibrasyon/senkron, tüm kayıpların çözümü. Şu an player ilişkisinin yalnız temas kanıtı bölümü bağlandı; dışarıdan metrik player hızını isteyen eski taşıma dalı hâlâ kapalıdır. Aerodinamik deneysel kapsamda tutuldu. Etiketler ve donmuş veri setleri değiştirilmedi.


## 18. Yumuşak fizik, temas sonrası yeniden kestirim ve bölgesel kurtarma — v1.1

Durum: 2026-11-05 tasarım kararı; bu bölüm henüz kodda uygulanmadı. Bölüm 16–17 tarihsel uygulama kayıtlarıdır. Yeni uygulamada sert fizik reddi ve tüm aralık baseline fallback davranışı açısından bu bölüm önceliklidir. Detector, etiket, kalibrasyon veya oyuncu sahiplik modülü bu değişiklikle yenilenmez.

### 18.1 Sorun ve temel ayrım

1508,682s temas adayı hava dalları üretmiştir. 1508,802s iki kamera güncellemesinde bir hava dalı 86,64 m/s² posterior hız değişimi nedeniyle 80 sınırını; diğeri 0,35459m konum–hız farkıyla 0,35m sınırını aşmıştır. Sonlu ve kullanılabilir bu dalların tek karede ölmesi, 416–437 aralığının tamamen eski UKF'ye dönmesine yol açmıştır. Sonradan UKF'nin yeniden kabul ettiği ölçümler başarısız geçmişi yeniden açmamaktadır.

Posterior hız değişimi gerçek ivme ölçümü değildir. Eski hızın düzeltilmesi, topun aynı sürede o ivmeyle hareket ettiği anlamına gelmez. Fizik, koşullu yörüngenin geçişlerini değerlendirir; ölçüm düzeltmesi ayrıca tanılanır. Kamera gözlemi eski hareketle uyuşmuyorsa önce hareket modelinin yanlış olabileceği değerlendirilir. Doğru top nesnesi varsayımı korunur; merkez hatası ve kalibrasyon belirsizliği yine vardır.

### 18.2 Bileşenler ve durum akışı

Akış: NORMAL → EVENT_PENDING → REFIT → TRACKING_UNCERTAIN → RESOLVED. Her aşamada sayısal başarısızlık veya yetersiz açıklama UNRESOLVED_SEGMENT oluşturabilir. Sonraki uygun gözlemler UNRESOLVED_SEGMENT → REOPEN → REFIT geçişi başlatır. Video sonunda dayanak bulunmayan aralık unresolved kalır.

- EvidenceScorer: ölçüm olabilirliği, ayrı fizik önselleri ve maliyet dökümü.
- HypothesisManager: aile kimlikleri, zaman boyunca kanıt, çeşitlilik ve sınırlı beam.
- ContactRefitter: temas zamanı, konumu ve olay sonrası hız önerileri.
- SegmentRecoveryManager: başarısız bölüm kaydı, yeni dayanak, yeniden çözüm ve sürümlü birleştirme.
- OfflineSelector/Smoother: seçilmiş hareket dizisi, olay sınırları ve yerel doğrulama.

İlk uygulamada bunlar mevcut modüllerde açık fonksiyon/sorumluluk sınırları olabilir; ayrı servis gerekmez. Oyuncuyla taşıma dalı mevcut gerekli metrik girdiler yoksa kapalı kalır. Bbox yakınlığı sahiplik değildir.

### 18.3 Sayısal hata ile zayıf fizik uyumunu ayırma

Anında başarısız sayılabilecekler: sonlu olmayan durum, geçersiz zaman sırası, sınırlı sayısal onarıma rağmen çözülemeyen kovaryans veya kullanılamayan projeksiyon. Bir sigma noktasının kamera arkasına düşmesi tek başına fizik dışı top kanıtı değildir; önce belirsizlik/projeksiyon sorunu olarak kaydedilir. Sınırlı yeniden parametreleme/yeniden başlatma başarısızsa yalnız ilgili dal durur; aralık silinmez.

Hız, saha dışı mesafe, yükseklik, hareket uyumu ve ölçüm düzeltmesi tek karelik otomatik ölüm nedeni değildir. Kalibrasyonu doğrulanmamış duvar/saha yüzeyi sert çarpışma sınırı yapılamaz. Air→ground geçişi yüksekliği aniden sıfırlayan bir teleportasyon olarak üretilmez: konum sürekliliği sağlayan iniş/temas geçişi gerekir. Yumuşak ceza, geçersiz durum dönüşümünü meşrulaştırmaz.

Mevcut 80 m/s², 0,75m ve 0,35m değerleri başlangıçta yalnız karşılaştırmalı tanılama alanları olarak korunur; yeni ölüm eşikleri yapılmaz.

### 18.4 Puanlama ve belirsizlik

Her yol için toplam skor:

    S_k = S_(k−1) + log T(mode_prev, mode_now)
          + log L_camera(k) − dt * C_geometry(k) − C_event(k)

Kamera olabilirliği Bölüm 7'deki normalize Gaussian hesabıyla başlar; log determinant korunur. Yüksek belirsizlik bedelsiz avantaj sağlamaz. Detector confidence doğrudan doğruluk olasılığı değildir. R/Q değerleri sürümlenir; kovaryans dalı kurtarmak için her kare sınırsız büyütülmez.

Geometrik önsel için örnek: bir sınırın dışındaki mesafe d, sınır normalindeki konum varyansı nᵀP_pos n, ayrıca kalibrasyon/model tabanı sigma_floor²:

    z = max(0, d) / sqrt(nᵀP_pos n + sigma_floor²)
    rho_delta(z) = z²/2                  (z <= delta)
                   delta*(z-delta/2)    (z > delta)

C_geometry, ağırlıklı Huber maliyetlerinden oluşur. Huber sınırlı değildir; büyük hatada karesel yerine doğrusal büyür. Sürekli önseller dt ile ağırlıklanır, olay maliyeti olay başına bir kez eklenir. Aynı verinin yapay FPS çoğaltılması bağımsız kanıt sayılmaz.

Ölçüm konum düzeltmesi, posterior ivme ve trapez entegrasyon hatası ilk aşamada yalnız tanı/yeniden kestirim tetikleyicisidir; kamera likelihood'una ikinci ceza olarak eklenmez. Geçiş fiziği zaten Q ve tahmin kovaryansı üzerinden etkiliyken aynı geçiş artığı ikinci bağımsız likelihood gibi kullanılmaz.

Yeniden kestirimde hareket artığı kullanılırsa ortak amaç açık yazılır: kamera faktörleri bir kez, süreç faktörleri bir kez, olay önseli bir kez. İki zamanın kovaryansını bağımsızmış gibi toplamak yerine çapraz kovaryans korunur. Eski ileri filtre skoru ile aynı ölçümlerin refit maliyeti üst üste toplanmaz. Gelecek veriden üretilmiş beam önerileri nedeniyle sonuç yaklaşık yol skoru olarak adlandırılır; kesin posterior yüzdesi iddia edilmez.

### 18.5 Zamana yayılan eleme ve çeşitlilik

Her dal event_id, family_id, doğum zamanı, son uyumlu gözlem zamanı ve pencere içi skor bileşenlerini taşır. Aileler: devam, ground_impulse, air_impulse; farklı derinlik çözümleri gerekiyorsa ayrı alt aileler. Aile kimliği olay karesi geçince kaybolmaz.

Uyumsuzluk belleği başlangıç önerisi:

    b_k = exp(-dt/tau) * b_(k−1)
          + (1-exp(-dt/tau)) * q_k

q_k, gözlem boyutuna göre normalize edilmiş uyumsuzluk tanısıdır; ayrıca yol skoruna eklenmez. Ölçümsüz kareler kötü gözlem sayılmaz ve tek başına istatistiksel eleme gerekçesi olmaz. Gözlemsiz sürede belirsizlik ve çıktı güveni ayrı yönetilir.

Dal eleme için birlikte aranır: koruma süresi bitmiş olması, yeterli gerçek gözlem, belirli süre boyunca biriken uyumsuzluk ve aynı zaman/gözlem kümesinde daha iyi açıklayan rakip bulunması. Başlangıç deneyinde koruma/refit 0,28s; tarama 0,2–0,4s; kanıt süresi 0,12–0,20s ve en az 3 gerçek gözlem. Bunlar doğrulanmış kabul eşikleri değildir. Skor farkı ve uyumsuzluk eşikleri sentetik/kontrol koşularıyla ayarlanıp gerçek karşılaştırmadan önce dondurulur.

Beam başlangıç kapasitesi 12; 24 ile duyarlılık testi. Her canlı olay ailesi için koruma penceresinde en az bir temsilci ayrılır. Aynı mod/olay geçmişi ve yakın durum dağılımı olan adaylar yalnız arama azaltımı için birleştirilir; seçilmiş ebeveyn geçmişi kaybolmaz. Kaynak sınırı nedeniyle atılan dal statistical_rejection değil capacity_prune olarak kaydedilir. Tüm aileler zayıfsa zorla güvenilir kazanan seçilmez; bölüm yeniden kestirime gider.

### 18.6 Temas sonrası yeniden kestirim

Temas kanıtı bbox yakınlığı + hareket değişimidir; oyuncu kutusu eksik olsa da kalıcı hareket uyuşmazlığı unknown_impulse adayı açabilir, kişiye temas atfetmez. Mevcut 35 derece gibi dedektör eşikleri tek kurtarma kapısı değildir.

Temas zamanı çevresinde başlangıçta ±0,08s adaylar denenir. Her aday için ortak temas konumu p_c, olay öncesi ve sonrası ayrı hızlar v_minus/v_plus vardır. Konum süreklidir, hız sıçrayabilir. Önceki posterior konumu kesin sabit tutulmaz; kovaryansıyla önsel olur. Ground/air önerileri ve tek kamerada farklı derinlik/hız açıklamaları korunur.

Sonraki 0,28s ölçümlerle öneriler yenilenir. Refit her gözlemde sınırsız çalışmaz: yeni kamera gelişi, kalıcı uyumsuzluk veya pencere sonu tetikler. Aynı gözlemi daha önce işleyen posterioru bağımsız önsel olarak kullanma: başlangıç dayanağı refit ölçüm aralığından önce seçilir. Yeni öneri, dayanak sonrası ham gözlemlerle baştan replay edilir; eski skorlar eklenmez.

Tek kamera ışını boyunca az gözlenen yönlerde kovaryans geniş kalır; optimizasyonun tek çözüm döndürmesi derinliği kanıtlamaz. Kovaryans yerel duyarlılık ve koşulluluk kontrolüyle üretilir; gözlenemeyen yönler yapay daraltılmaz. Şut sonrası ikinci kamera geldiğinde derinlik ve hız yeniden kestirilebilir; eski filtre hızını korumak zorunlu değildir.

### 18.7 Bölgesel kurtarma ve geçmişi yeniden açma

Bölüm kaydı: başlangıç/son indeksleri, sol dayanak, varsa sağ dayanak, olay adayları, başarısızlık noktası, ham gözlem kimlikleri, canlı/elenen dallar ve revizyon numarası. Sonlu başarılı önek korunur; ancak nihai doğrulanmış diye işaretlenmez. Eski UKF yalnız açık fallback kaynağıdır.

Sağ dayanak kalitesi; kamera zaman uyumu, geometrik koşulluluk/triangulation belirsizliği, piksel uyumu ve kısa süreli tutarlılıkla değerlendirilir. UKF gate kabulü veya iki kameranın tek kare görmesi tek başına yeterli değildir. Kullanılan ölçüm kimlikleri saklanır. Stereo sağ dayanak aynı piksellerden üretildiyse bağımsız ek ölçüm yapılmaz: çözüm önerisi/sınır tanısı olarak kullanılır, optimize edilen kamera faktörleri yalnız bir kez sayılır.

Kurtarma sırası:
1. Yeni uygun dayanak geldiğinde ilgili başarısız bölümü yeniden aç.
2. Son güvenilir sol dayanak/temas öncesinden sağ doğrulama penceresine kadar yeniden çöz.
3. Temas zamanı ve hız alternatiflerini puanla; koşullu smoothing uygula.
4. Önceki ve yeni çözümü aynı aralıktaki aynı gözlemler üzerinde değerlendir; birleşim sınırlarında konum ve olay dışı hız sürekliliğini kontrol et.
5. Daha iyi ve sayısal geçerli çözümü yeni revizyon olarak bölgesel yerleştir. Başka başarılı bölümleri silme; değişen son durumun etkilediği bağımlı devamı yeniden hesapla.

Başlangıç kaynak bütçesi bölüm başına 3 deneme; yalnız yeni bilgi veya farklı öneriyle tekrar. Yeniden çözüm penceresi başlangıçta en çok 2s, doğrulama sonrası genişletilebilir. Kaynak sınırına gelince unresolved korunur; çözülmüş gibi gösterilmez. Tek kamera kalırsa 2D uyumu iyileştirmek mümkündür, kesin 3D dayanak uydurulmaz. Video sonu kalan bölümlerde bir final kurtarma denemesi tetikler; aynı veri tekrar sayılmaz.

### 18.8 Offline seçim, temas sınırı ve çıktı sözleşmesi

Önce bütün bölüme ait yol seçilir, sonra o yola koşullu URTS çalışır. İlk uygulamada hız sıçraması üzerinden sıradan URTS geçmez. ContactRefitter ortak p_c'yi birlikte kestirir; pre/post parçalar bu ortak olay çözümüyle yeniden ileri geçirilip kendi içlerinde düzeltilir. Olay öncesi/sonrası kovaryans bağlantısı temsil edilemiyorsa bağımsız kesin sınır koşulları varmış gibi belirsizlik küçültülmez; yaklaşık işlem açıkça işaretlenir.

Smoothing doğrulaması aynı yumuşak önselleri kullanır. Tek eşik aşımında tüm parçayı otomatik eski yola döndürmez. Yeni çözüm kötüleşirse yalnız etkilenen parça seçilmiş ileri yoluna döner ve yeniden çözüm kuyruğuna girer.

Yeni alanlar: solution_status (provisional/resolved/unresolved/fallback), solution_revision, segment_id, evidence_until_s, source, event_id, family_id, proposal_window, score_components, uncertainty, prune_reason, recovery_attempts ve smoothing_status. Gözlem, seçim, çizim kaynakları birbirinden ayrıdır. resolved işlem başarısıdır; kalibre edilmiş 3D gerçeklik garantisi değildir.

Videoda nihai yeşil; alternatifler ayrı panelde kesikli. 3D saha yalnız seçilmiş nihaiyi gösterir. Güven yetersiz veya fallback ise açık durum yazısı ve belirsizlik işareti vardır; çözülemeyen yerde kesin nokta zorlanmaz. Offline videonun hangi geleceğe kadar kanıt kullandığı evidence_until_s ile denetlenir.

### 18.9 Uygulama sırası ve doğrulama kapıları

A. advance/update tanılarını ayır; sayısal hata ile yumuşak önseli ayır; eski sert tanıları kayıt olarak koru.
B. Kalıcı aile kimliği, eleme belleği ve kapasite nedenlerini ekle.
C. Temas konumu/zamanı/hızını yeniden kestir; aynı ölçümün tekrar sayılmadığını doğrula.
D. Runner'a unresolved kayıtları, sağ dayanak ve bölgesel replay ekle; tüm aralık fallback davranışını kaldır.
E. Olay koşullu smoothing, revizyonlu birleştirme ve video durumlarını ekle.

Her aşama ayrı aç/kapa koşuludur. Aynı cache, model, kalibrasyon ve timestamp kullanılır; yeni inference gerekmez. Mevcut 19 testin üzerine şu regresyonlar eklenir:
- Tek sınır aşımı meşru hava dalını öldürmez; sürekli uyumsuz dal daha iyi rakiple elenir.
- Aynı sapma farklı belirsizliklerde farklı tanı verir; sınırsız P büyüterek kazanılmaz.
- Ölçüm sonrası hız düzeltmesi gerçek ivme diye cezalandırılmaz.
- Temasta konum sürekli, hız sıçraması korunur; normal harekette sahte olay artmaz.
- Tek kare kaybı, değişken dt, kamera dönüşü ve video sonu doğru işlenir.
- Tek kamerada derinlik belirsizliği kaybolmaz; air→ground teleportasyonu oluşmaz.
- Refit ve sağ dayanak aynı ölçümü iki kez puanlamaz; tekrar replay aynı sonuç verir.
- Başarısız bölüm sonradan açılıp temas başlangıcına kadar düzeltilebilir; başka başarılı bölüm ve ham veri korunur.
- Smoothing başarısızlığı yerel kalır; eski UKF sessizce güvenilir final olmaz.

Gerçek olaylar: 1506,724 yön değişimi ve 1508,642 şutu. Ayrıca şut olmayan yerde pas/durgun top/uzun tek kamera bölümleri negatif kontroldür. Ölçüler aynı kare ve gözlem kümesinde reprojeksiyon dağılımı, şut sonrası gecikme, fallback/unresolved süreleri, sahte olay sayısı, konum sıçraması ve süre/bellektir. İn-sample piksel uyumu bağımsız 3D doğruluk değildir; sentetik bilinen yörünge ve tutulmuş kamera gözlemleriyle ek sınama gerekir. Kalibrasyon/senkron doğrulanmadan gerçek klip için 3D doğruluk iddiası yapılmaz.

Kabul: 1508 olayında dalın tek karelik eski eşik nedeniyle ölmemesi ve başarılı yeniden gözlemden sonra başarısız geçmişin yeniden açıldığının kayıtta gösterilmesi; kontrol kesitlerinde sahte şut/sıçrama artışının raporlanması. Başarı garantisi veya henüz ölçülmemiş sayısal kalite hedefi ilan edilmez. Uygulama sonuçları gelince parametreler ve durum bu belgeye işlenir.

### Değişiklik kaydı — v1.1
- 2026-11-05: Bölüm 18 tasarlandı; erken sert elemenin yerine belirsizlikli puanlama, zamana yayılan eleme, temas sonrası refit ve bölgesel offline kurtarma kararlaştırıldı. Algoritma kodu ve mevcut sonuçlar değiştirilmedi.


## 19. İlk yumuşak fizik / yerel kurtarma uygulaması ve test — 2026-11-05

Bölüm 18'in ilk deneysel alt kümesi uygulandı; tüm tasarımın tamamlandığı anlamına gelmez. `ball_imm_offline.py`: yumuşak geometri önseli, eski fizik tanıları, kalıcı olay ailesi, 0,28s koruma, süreli uyuşmazlık ve ayrı capacity_prune kayıtları. `ball_segment_recovery.py`: kovaryanslı sol dayanak + tekil kamera faktörleri + süreç faktörleriyle ortak durum dizisi çözümü; şutta ayrı hız ve sürekli konum, üç olay zamanı, yaklaşık yerel kovaryans. `replay_imm_offline.py`: geçerli önek korunması, kısa gelecekle yerel yeniden çözüm, seçilmiş son durumu ileriye aktarma. Ana uygulamanın varsayılanı değiştirilmedi.

876 karelik aynı cache üzerinde soft koşusu 25/25 aralığı, refit koşusu genişleyen 22/22 aralığı işledi. 16 yerel çağrının 14'ü kabul edildi; biri 2s bütçesi nedeniyle atlandı, diğerinde iyileştiren çözüm bulunmadı. Eski başarısız 1508 aralığı ayrıca sert kontrolle yeniden üretilip kalan geçmişten kurtarıldı. 1508 şutu için 1509,761s'ye kadar kanıtla geçmiş düzeltildi. Aynı ortak ölçümlerde ortalama piksel hatası eski→yeni: tüm klip 37,43→18,75px; 1506 olayı 16,94→7,51px; 1508 olayı 494,60→18,12px. Bu in-sample uyumdur; bağımsız 3D doğruluğu değildir.

26 test geçti. Video kaynakları, model/ham gözlemler ve etiketler değişmedi. Rapor: `outputs/evaluation/imm_soft_recovery_scene1492_v3/REPORT.md`; videolar: `outputs/video/imm_soft_recovery_scene1492_v3/`.

Açık sonuç: 16 karede yükseklik −0,2m altında (minimum −1,121m); fizik uyarısıyla gösteriliyor. Uzun aralığı alt parçalara bölme, kalıcı geç-dayanak kurtarma kuyruğu, sağ dayanağın tam geometrik kalite denetimi ve tüm mod/zaman/derinlik alternatiflerinin ortak refiti henüz yok. Yerel optimizasyon mevcut seçilmiş mod dizisine koşullu. Bu deney sayısal kapsama ve iki şut olayında iyileşme gösterdi; genel fizik/sahiplik doğruluğu tamamlanmış sayılmaz.


## 20. Kamera ölçümü seçimi ve yanlış tespitten korunma — v1.2

Durum: 2026-11-05 tasarlandı; henüz kodda uygulanmadı. Bu bölüm, doğru top tespiti varsayımını ve mevcut eleme/kabul mantığını değiştirir. Önceki deney çıktıları yeni kurallarla üretilmiş sayılmaz. Detector yeniden eğitilmez; ham ölçümler ve etiketler değiştirilmez.

### 20.1 Gerekçe: 1497 olayı

Kullanıcı cam2'nin 1497,491s'de kaleci eldivenini ball olarak tespit ettiğini görüntüden doğruladı. Cam2 1497,132–1497,451 aralığında görünmüyor; dönüşte confidence=0,506, merkez yaklaşık (3188,986). Önceki top bölgesi yaklaşık (953,545). Aynı anda cam1 topu düzenli izliyor.

Eski uygulamada 1497,451'de en iyi yol yerde, yaklaşık 1,65m/s idi. Eldiven ölçümü bütün adaylara uygulandı; 1497,491'de yalnız bir geçmiş kaldı. Sonraki 12 adayın hepsi bu bozuk geçmişin devamıydı. Yerel refit hatayı 96→60px azalttığı için kabul edildi; finalde yaklaşık 27m/s hız ve sonraki karede 2,99m konum değişimi kaldı. Bu gerçek bir temas/şut hipotezinin doğrulanması değildir.

İki uygulama açığı tespit edildi: EWMA tek büyük artıkla eşiği aşabilir; dalın yaşı yeni çelişkinin süresi değildir. Ayrıca yalnız göreli maliyet iyileşmesi, kötü bir refiti iyi yapmaz. Önceki iki sorunlu aralık sayısı yalnız saha/yükseklik denetimiydi; 1497 aralığı üçüncü gözlenmiş sorunlu aralıktır, toplam hataların eksiksiz sayımı değildir.

### 20.2 Ortak hipotez: ölçüm seçimi × hareket

Her koşullu dal (x, P, hareket modu m, ölçüm ilişkilendirmesi a, olay geçmişi) taşır. IMM hareket karıştırması, aynı ölçüm ilişkilendirme geçmişinin içinde yapılır. Cam2 eldivenini kullanan ve kullanmayan yollar tek Gaussian'a erken birleştirilmez.

İki kamera ölçümü varken seçenekler:
- BOTH: cam1 ve cam2 hedef top ölçümü.
- CAM1_ONLY: cam1 hedef; cam2 ölçümü başka nesne/aykırı ölçüm.
- CAM2_ONLY: cam2 hedef; cam1 ölçümü başka nesne/aykırı ölçüm.
- NONE: ikisi de hedefi açıklamıyor; ölçümsüz öngörü. Bu da mümkündür ama belirsizlik büyür, sonsuza kadar güvenilir konum üretmez.

Her seçenekte geçerli ground/air devam ve gerekiyorsa impulse seçenekleri bulunur. Player taşıma modu gerekli güvenilir girdiler olmadan açılmaz. Tek kamera ölçümü varsa kullan/kullanma seçenekleri vardır; yalnız tek kameranın görünmesi o ölçümü otomatik şüpheli yapmaz. Kameranın hiç tespit göndermemesiyle gönderdiği tespitin dışlanması ayrı kaydedilir.

Ölçüm güncellemesi dallanmadan önce yapılmaz. Tüm çocuklar aynı kirlenmemiş ebeveyn öngörüsünden başlar; seçmedikleri ölçümler x/P'lerini değiştiremez. Şüpheli ölçümden üretilen stereo seed de alternatif ebeveyni değiştiremez. Her dalda used_observation_ids ve excluded_observation_ids saklanır.

İlk sürüm mevcut kamera başına tek aday cache'iyle çalışabilir: var olan yanlış adayı dışlar, kaydedilmemiş doğru adayı geri getiremez. İleride top-K detector adayları saklanırsa aynı yapı kamera başına candidate_id seçer; bütün bbox'lar bağımsız top ölçümü olarak birlikte güncellenmez.

### 20.3 Geometrik uyum: aynı top olabilirler mi?

Önce kaynak piksel boyutu/resize dönüşümü, lens modeli ve zaman eşlemesi doğrulanır. Ham distorsiyonlu pikseller düz bir epipolar çizgiyle doğrudan karşılaştırılmaz. Tek bir undistort işlemiyle normalize ışınlar veya tutarlı undistorted piksel koordinatları kullanılır.

İki kamera için epipolar artık e = u2ᵀ F u1. Sampson yaklaşımı:

    d_S² = e² / ((F u1)_x² + (F u1)_y²
                 + (Fᵀ u2)_x² + (Fᵀ u2)_y²)

F ve koordinatlar aynı uzayda olmalıdır. Daha genel belirsizlik normalizasyonu: z_epi² = e² / (J Sigma Jᵀ + sigma_cal²); Sigma iki ölçümün merkez belirsizliğini, sigma_cal kalibrasyon tabanını temsil eder. Zaman kayması varsa topun hareketinden gelen piksel belirsizliği ayrıca taşınır; hızlı gerçek şut, eşzamanlı olmayan iki kare yüzünden yanlış tespit diye elenmez.

Epipolar uyumsuzluk BOTH seçeneğine karşı kanıttır; hangi kameranın yanlış olduğunu tek başına söylemez. Epipolar uyum da yeterli değildir: yanlış nesne aynı çizgiye düşebilir. Işın kesişim açısı, pozitif kamera derinliği ve reprojeksiyon tutarlılığı da tanılanır. Düşük paralaks geniş derinlik belirsizliğidir, sahte kesin 3D başlangıç nedeni değildir.

Epipolar denetim aday üretme/çelişki açma ve açıklama için kullanılır. Aynı pikseller kamera likelihood'unda kullanılıyorsa bağımsız ek epipolar likelihood gibi tekrar çarpılmaz. Kalibrasyon doğrulanmamışsa bu denetim tanısal/yumuşaktır; tek başına kamera ölçümünü kesin silmez.

### 20.4 Eşit veri üzerinde puanlama: dışlanan ölçüm de hesaba girer

Farklı sayıda ölçüm kullanan dalların yalnız seçili ölçüm likelihood'larını karşılaştırmak yanlış olur. Her dal aynı zaman adımındaki bütün mevcut gözlemler için bir açıklama üretir. Kamera başına tek aday durumunda:

    log L(a,m) = log pi(a | geçmiş)
                 + log p(Y_selected | x_pred, P_pred, m)
                 + sum(log c_camera(y))  [dışlanan gözlemler]

Seçili gözlemler mevcut UKF'nin ortak inovasyon kovaryansı ve log determinantıyla değerlendirilir. Aynı x belirsizliğini paylaşan iki kamera bağımsız önsel tahminlermiş gibi çarpılmaz. c_camera, aynı koordinat biriminde normalize aykırı/arka plan ölçüm yoğunluğudur. Başlangıç modeli görüntü alanında uniform 1/A olabilir; bu deneysel önseldir, gerçek detector hata dağılımı olduğu iddia edilmez. Normalize koordinat/resize kullanılıyorsa yoğunluk ve R aynı dönüşüme uyar.

pi(a) ölçüm dışlamayı bedelsiz yapmaz. Sabit keyfi çıkarma cezası ile farklı boyutlu Gaussian yoğunluklarını doğrudan yarıştırmak yerine aynı gözlem uzayında target/clutter açıklaması kullanılır. Görünmeyen kameralar için ilk sürüm gözlem varlığına koşullu çalışır; doğrulanmamış detection probability sayıları uydurulmaz.

Confidence doğrudan P(doğru top) değildir. İlk sürümde yalnız kaydedilir; reliability önseline etkisi ancak ayrı doğrulamayla kalibre edilirse eklenir. Cam2'yi kamera adı nedeniyle daha az güvenilir yapan bir kural yoktur.

Şut sırasında eski hızla uyumsuz gerçek ölçüm için impulse ailesi açılır. Eski hareket artığının büyük olması tek başına clutter kararı verdirmez. Yeni hareketi destekleyen ardışık ölçümler ve geometri bu ailenin puanını yükseltebilir. Hem eski hareket hem yeni hareket kötü açıklıyorsa bütün dalların zayıf olduğu açıkça belirtilir; en yüksek skorlu dal zorunlu güvenilir final olmaz.

### 20.5 Gerçek zamana yayılan karar ve dönüş doğrulaması

Her çelişki için conflict_id, conflict_start_s, camera_return_s, distinct_observation_count, incompatible_count, compatible_count ve last_evidence_s tutulur. Sayım dalın doğumundan veya toplam işlenen kare sayısından başlamaz. Kaynak observation_id/timestamp tekrarları yeni kanıt sayılmaz.

Başlangıç deney parametreleri: koruma 0,28s; en az 3 farklı gözlem ve en az 0,12s kanıt açıklığı; daha iyi rakiple kalıcı skor farkı. Bunlar ayarlanacak değerlerdir. Tek aşırı artık, EWMA'yı yükseltse bile bu üç şartı tek başına karşılayamaz. İyi gözlem uyumsuzluk serisini keser; ölçümsüz kare ne doğrulama ne karşı kanıttır. Kamera kaybolduğunda dönüş etiketi tek bir mekanik bekleme süresine bağlı kalmaz; görünen diğer kamerayla takip hemen sürer.

Eleme belleğine verilen karelik uyumsuzluk katkısı robust/sınırlı tutulur; bu yalnız silme kararının tek outlier ile patlamasını önler, normalize yol likelihood'unun yerine geçmez. Tespit tekrar gelmezse o kamera şüpheli kalabilir; diğer kameranın doğru yolunu bloke etmez. Video sonunda kanıt yetmiyorsa ilişkilendirme unresolved olur.

Dönüşte ayrı iki soru vardır: yeni ölçümün nesne kimliği güvenilir mi ve mevcut hareket modeli geçerli mi? Her ikisinin de olası değişimi aynı anda korunur. Gerçek şutun takip edilmesi için önce üç kare boyunca yanlış eski hızla gitmek şart değildir; doğrulama beklerken yeni hız dalı hesaplanıp offline geçmişte seçilebilir.

### 20.6 Beam çeşitliliği ve geçmişin korunması

Dal anahtarı en az (conflict_id, association_family, motion_family, event_id) içerir. Başlangıç deneyinde beam 24, 12/24 karşılaştırması. Aktif çelişkide BOTH/CAM1_ONLY/CAM2_ONLY/NONE için sayısal geçerli temsilciler; gerekli yerde ground/air ve continuation/impulse çeşitliliği korunur. Bu tüm kombinasyonların sonsuza kadar saklanması değildir; ayrılan kota ve kapasite kayıpları açıkça raporlanır.

Son karede 12 farklı dal bulunması 12 farklı geçmiş bulunduğu anlamına gelmez. Çelişki anına kadar ancestor/measurement_history_signature çeşitliliği ayrıca ölçülür. Aynı bozulmuş ebeveynden türeyen 12 yol güvenilir alternatif çeşitliliği diye sunulmaz. Korunan cam1-only geçmişi, yalnız farklı son modlara sahip kopyalar uğruna silinmez. Tüm adaylar zayıfsa beam tükenmesini gizlemek için tek kötü aday resolved yapılmaz.

### 20.7 Offline seçim ve refit sözleşmesi

Çevrimdışı seçim hareket dizisiyle birlikte ölçüm ilişkilendirme dizisini seçer. Refit yalnız seçili target ölçümlerini geometrik faktör olarak kullanır; eldiven ölçümü refit sırasında yeniden içeri alınamaz. Dışlanan ölçümlerin clutter açıklaması model karşılaştırmasında kalır. Öneri üretmek için kullanılan gelecek pikseller ayrıca bağımsız ölçüm/faktör sayılmaz.

1497 için beklenen yol: cam1'in sürüklenme geçmişi korunur → cam2 dönüşü çatışma açar → tek eldiven ölçümü başka nesne olarak açıklanır → sonraki gözlemlerle seçilen geçmiş son güvenilir çapa/çelişki öncesinden tekrar çözülür. Önceden kaybolmuş alternatif yoksa son sağlam durumdan ham gözlemlerle yeniden dallanılır; bozuk yolun kovaryansı kesin başlangıç kabul edilmez.

Kabul yalnız ortalama hatanın azalması değildir. Ayrı kontroller:
- Aynı bütün gözlem kümesinde target+clutter açıklama skoru ve dışlama oranı.
- Seçili hedef ölçümlerinde hata dağılımı, kamera bazında uyum ve belirsizlik.
- Model geçişi olmayan bölümlerde hareket artığı, konum sürekliliği ve temas dışı hız değişimi.
- Tek bir zaman adımındaki büyük sıçramanın ortalama içinde gizlenmemesi; maksimum/üst yüzdelik yerel artık ve süre raporu.
- Çözümün başlangıç/bitiş çevresiyle uyumu, sayısal yakınsama ve kaynak çeşitliliği.

Bu kontrollerde başarısız olan aday, daha az kötü olduğu için güvenilir sonuç sayılmaz; provisional/unresolved olarak korunur veya yeniden çözülür. Katı fizik eşikleriyle tüm hipotezleri erken öldürmek ile kötü finali onaylamamak farklı kararlardır. Mutlak kabul eşikleri sentetik ve ayrı kontrol kesitlerinde belirlenir; 1497'yi geçirmek için sonradan ayarlanmaz.

### 20.8 Veri sözleşmesi, kayıt ve video

Girdi gözlemi ek alanları: observation_id, candidate_id, camera_id, source_frame_id, capture_timestamp_s, coordinate_space, image_size, center_covariance ve confidence. Kalibrasyon/senkron sürümleri koşuya bağlanır.

Her dal/nihai kare ek alanları: association_family, used_observation_ids, excluded_observation_ids, exclusion_reason, conflict_id, conflict_start_s, evidence_count/span, epipolar_residual, camera_return_state, target_loglik, clutter_loglik, association_logprior, unique_history_count, selection_status, acceptance_flags. Karar düzeyleri association_uncertain ve motion_uncertain ayrı tutulur.

Video: nihai yeşil, kullanılan top ölçümü sarı +, dışlanan ölçüm kırmızı × ve kısa neden; kararsız ölçüm ayrı etiket. Hipotez panelinde BOTH/GROUND, CAM1/AIR gibi hem kaynak hem hareket yazılır. Dışlama yalnız ilgili dalın veya nihai seçimin kararıdır; ham detector çıktısı silinmez. 3D saha yalnız nihaiyi gösterir; unresolved/provisional durumu ve gelecek kanıt zamanı görünür.

### 20.9 Uygulama sırası ve kabul testleri

1. Gözlem kimliklerini ve koordinat/lens sözleşmesini bağla; 1497 eldivenini değişmez regresyon girdisi yap.
2. Epipolar/geometrik tanıları ekle; önce takip kararını değiştirmeden doğrula.
3. Dallanmadan önce ortak temiz ebeveyn, ölçüm alt kümeleri ve normalize target/clutter puanlamasını ekle.
4. Çelişki başlangıcından süre/sayım, ölçüm geçmişi kotası ve gerçek aile korunmasını ekle.
5. Offline ortak seçim ve seçili ölçümlerle refit; kötü finali göreli iyileşmeyle onaylamama kontrolü.
6. Aynı cache üzerinde aç/kapa karşılaştırma; video/rapor ve uygulama durumunu güncelle.

Zorunlu testler:
- 1497,491 eldiveninde cam1-only sakin geçmiş yaşar; eldiven refite sızmaz; hızlanıp geri dönme oluşmaz.
- Simetrik cam1 yanlış/cam2 doğru örneği; kamera adına bağlı ayrıcalık yok.
- 1506 yön değişimi ve 1508 gerçek şut korunur; eski hıza uymayan gerçek ölçüm otomatik dışlanmaz.
- Epipolar çizgi üstündeki yanlış nesne, iki kameranın yanlış olması ve yalnız tek kamerada yanlış tespit.
- Tek çok büyük outlier eleme süresini dolduramaz; ardışık uyumsuz gerçek gözlemler eleme yapabilir; eksik/tekrarlı kareler sayımı artırmaz.
- Lens/resize dönüşümü, zaman kayması, düşük paralaks ve geçersiz kalibrasyonda ihtiyatlı tanı.
- Farklı ölçüm alt kümeleri aynı toplam gözlem kümesinde karşılaştırılır; dışlama bedelsiz değildir; confidence kalibrasyonsuz olasılık sayılmaz.
- Refit dışlanan observation_id'yi kullanmaz; aynı piksel kamera+triangulation+epipolar faktörü olarak tekrar sayılmaz.
- Koruma penceresinde farklı gerçek geçmişler korunur; kapasite kaybı ve istatistiksel eleme ayrılır.
- Göreli maliyet düşmesine rağmen sıçramalı veya mutlak uyumu kötü sonuç resolved olmaz; gelecekle yeniden açılabilir.

Rapor: yanlış ölçümün kullanıldığı süre, doğru ölçümün yanlış dışlanma oranı (insan doğrulanmış örneklerde), kamera bazlı piksel hatası, şut gecikmesi, yerel sıçramalar, derinlik belirsizliği, unresolved süreleri, gerçek geçmiş çeşitliliği, süre/bellek. Tam gözlem kümesinde dışlama oranı her kazanımla birlikte gösterilir; ölçümleri çıkararak düşük hata elde etmek başarı diye sunulmaz.

### Değişiklik kaydı — v1.2
- 2026-11-05: Kullanıcının doğruladığı kaleci eldiveni FP'si üzerine ölçüm ilişkilendirme katmanı tasarlandı. Doğru tespit varsayımı genişletildi; çelişki başlangıcından eleme ve mutlak final kalite kontrolleri eklendi. Kod/çıktılar değiştirilmedi. Bölüm 19'daki iki refit ret nedeninin açıklaması mevcut recoveries.json'a göre düzeltildi.


## 21. Ölçüm seçimi ilk uygulaması ve regresyon — 2026-11-05

Bölüm 20'nin araştırma uygulaması eklendi: `ball_measurement_selection.py` (ölçüm kimliği, kaynak piksel boyutu, lens düzeltilmiş epipolar tanı, alt kümeler ve clutter skoru, çelişki başlangıcından farklı gözlem sayımı, final kalite işaretleri). `ball_imm_offline.py` artık opsiyonel BOTH/CAM1/CAM2/NONE koşullu yolları, gerçek ilişkilendirme kökleri için kotayı ve seçili ölçümle smoothing'i destekler. `ball_segment_recovery.py` seçilmeyen observation_id'leri refite almaz. Runner `--measurement-selection --beam-width 24` ile açılır; üretim varsayılanı değişmedi.

Koşullu ilişkilendirme geçmişleri tek global IMM momentine karıştırılmıyor; açık moddaki tanı olasılıkları beam marjinalleridir. Her ölçüm geçmişine ayrı standart IMM tanı bankası bu ilk uygulamada yok. Target önseli 0.95 ve uniform clutter yoğunluğu deney varsayımlarıdır; kalibre edilmiş posterior doğruluğu iddia edilmez.

İlk geniş testte (v2) aşırı dışlama regresyonu görüldü: 68 gözlem dışlanıp uzun aralıkta eski harekette ısrar edildi. Tutarlı kamera dönüşünde ayrı yeniden edinim dalı eklendi: 0.16s içinde en az 3 gözlem, kısa boşluklar ve piksel hareket uyumu öneri açar; dal önsel belirsizliği sınırlı artırılır, 6 log maliyet ve 0.28s tekrar aralığı uygulanır. Bu 2D'den kesin 3D hız üretmez ve tek FP'ye muafiyet vermez. Son v3 koşusunda 1311 gözlemden 7'si dışlandı; yalnız 1497 eldiveninin yanlışlığı kullanıcı tarafından doğrulandı.

1497.491 eldiveni dışlanıyor; seçili yol ground/CAM1. Olay karesindeki nihai hız 26.97→1.07m/s, sonraki konum adımı 2.985→0.0419m. Aynı pencere, doğrulanmış eldiven hariç piksel hatası 16.84→6.49px. 1506 ve 1508 şutlarında ölçüm dışlanmadı; hareket korunuyor ancak piksel hataları 7.51→8.28px ve 17.32→19.64px ile hafif kötüleşti. Tüm ortak ölçümlerde raw hata 18.76→18.37px. Bunlar in-sample uyumdur, bağımsız 3D doğruluk değildir.

38 test geçti. 12/24 beam duyarlılığında eldiven kararı aynı, şut kontrolünde konum farkı yaklaşık 10cm. 27 aralık sayısal olarak işlendi; 20 karede, 7 aralıkta daha geniş kalite denetiminin uyarısı var. Bu ne sıfır hata ne 7 kesin yanlış aralık demektir. Tam kalibrasyon/zaman doğrulaması, ayrı IMM tanı bankası, aralık dışı ilişkilendirmeli baseline başlangıcı, tüm mod/derinlik seçeneklerinin refiti ve uzun-aralık kurtarma kuyruğu tamamlanmadı.

Rapor: `outputs/evaluation/imm_measurement_selection_scene1492_v3/REPORT.md`; ayrıntılı dışlamalar/aynı-kare metrikleri `comparison.json`; video `outputs/video/imm_measurement_selection_scene1492_v3/`. Yeni inference/etiket değişikliği veya commit/push yok.


## 22. Oyun çizgisi, fiziksel çevre ve duvar sekmesi tasarımı — 2026-11-05

Durum: tasarım; takip koduna henüz uygulanmadı.

935.912s kaydı: cam2 gözlemi yok; seçili CAM1 yolu Y=0.431m, Vy=-3.778m/s. 936.032s Y=-0.018 ile çizgi dışına geçiyor. 936.112s Y=-0.312 olduğunda mevcut 0.3m saha payı aşılmış; aynı anda cam2 ölçümü [233.75,863.125] konumundan [481.875,803.75] konumuna değişiyor ve NONE seçiliyor. Dolayısıyla sınır modelinin eksikliği gerçek; bütün bozulmanın yalnız sınır cezasından kaynaklandığı henüz kanıtlanmadı. Ölçüm sıçramasının gerçek top/FP/sekme oluşu görüntüyle doğrulanmalı.

### 22.1 Üç ayrı geometri
- playing_area: beyaz çizgilerin çevrelediği oyun alanı. Çizgiden çıkmak yalnız oyun durumu etiketidir; hareket cezası, ölçüm dışlama veya sekme sebebi değildir.
- physical_ground: çizgi ile duvar arasındaki gerçek yürünebilir/yuvarlanılabilir alanı içeren zemin poligonu. Dikdörtgen veya sabit 0.3m pay varsayılmaz. Zemin aynı düzlem değilse ayrı yüzey tanımlanır.
- collision_surfaces: duvar/tel/pano segmentleri; dünya koordinatında uçlar, iç normal, alt/üst yükseklik, tür, konum belirsizliği, geri sekme ve teğetsel hız kaybı aralıkları. Kapılar/açıklıklar/kaleler ayrı; kale ağını katı duvar sayma.

Beyaz çizgi homografisi koordinat sistemini sağlar; kendi başına duvar koordinatlarını içermez. İki kamera üzerinde duvar-zemin birleşim noktaları seçilip aynı dünya sistemine taşınır. Yüksekteki duvar noktalarına zemin homografisi uygulanmaz. Duvar yüksekliği ölçülür veya kalibre iki görünümden kestirilir. Zemin noktaları iki kamerada geri projeksiyonla denetlenir; kör/örtülü köşeler belirsiz işaretlenir. Çizgi dışına projeksiyon kalibrasyon hatasını büyütebilir; geometri belirsizliği korunur. Kamera tarih/sürüm kaydı ve insan onaylı overlay gerekir.

### 22.2 Duvar temas hipotezi
Top merkezi ile sonlu duvar yüzeyi arasında top yarıçapını içeren temas mesafesi kullanılır. Yalnız segment boyunca, yüzey yüksekliği içinde, duvara yaklaşan harekette temas önerilir. Bir karede duvarı geçip sonraki karede fark etmek yerine önceki ve öngörülen konum arasında sürekli çarpışma zamanı aranır. Adım temas öncesi/sonrası ikiye bölünür.

İç normal n için yaklaşım vn=v·n<0. Normal sekme: v_after=v_before-(1+e)*(v_before·n)*n; teğetsel bileşene yüzey türüne göre sönüm uygulanır. e sabit kesin sayı değil deneysel aralık/hipotezdir. Duvar için yukarı hız yerçekimiyle sürer; teğetsel sürtünme belirsizdir. Mevcut Z=0 yer topu konvansiyonu korunur; fiziksel top merkezi dönüşümü açık yapılır, yarıçap sessizce Z koordinatına eklenmez.

Duvar yakınlığı tek başına sekme kararı vermez: devam, duvar sekmesi ve belirsiz temas dalları birlikte yaşar. Köşe teması, duvar üstünden geçiş, açıklık, ağ ve oyuncu teması ayrı olasılıklardır. Player teması duvar yakınında da açılabilir. Konum duvara zorla yapıştırılmaz. Sigma noktalarının duvarı kesmesi bütün Gaussianı tek yansıtılmış ortalamaya çevirmez; temas/temassız koşullu dallar ve kovaryans belirsizliği korunur. Tekrarlı aynı temasın her karede yeni sekme açması temas kimliği ve yüzeyden ayrılma koşuluyla önlenir.

### 22.3 Puanlama ve offline düzeltme
Mevcut geometry_cost, fizik tanıları, trajectory_quality ve refit saha önselleri aynı sürümlü fiziksel geometriyi kullanacak. Saha boyutları farklı modüllerde sabit bırakılmayacak. Beyaz çizgi dışı ceza kaldırılacak; belirsiz fiziksel duvar ihlali yumuşak ve kovaryansa duyarlı cezalanacak. Ölçümler çizgi dışına çıktı diye dışlanmayacak.

Duvar teması hız süreksizliği sınırıdır. Smoothing iki farklı hızı ortalamayacak; konum sürekliliği ve temas yüzeyi faktörüyle iki taraf birlikte çözülecek. Gelecekteki kamera gözlemleri temas zamanı/yüzey/sekme dalı seçiminde kullanılacak. Aynı piksel epipolar+triangulation+ölçüm olarak tekrar sayılmayacak. Çelişkili veya zayıf geometride sonuç provisional kalacak; duvar modeli ölçümü zorla doğrulamayacak.

### 22.4 Uygulama ve kabul
1. İki kamera üzerine playing_area, physical_ground ve collision_surfaces taslağını çiz; köşeleri/yükseklikleri doğrula.
2. Yalnız doğru sınır geometrisi ile mevcut koşuyu tekrar çalıştır; sonra sekmeyi ekle. Böylece sınır düzeltmesi ve sekme katkısı ayrılır.
3. Duvar temas dalları, olay kimliği, zaman içinde temas çözümü ve offline faktörlerini ekle.
4. 935.5–938s ve önceki 1497/1506/1508 regresyonları, başka sabit kesitlerle aynı ayarlarda test edilir.
5. Sentetik testler: çizgi dışı serbest hareket; duvara yaklaşırken henüz temas yok; normal/eğik sekme; köşe; duvar üstü; açıklık; bir karede duvar geçişi; tek kamera kaybı; yüzey belirsizliği; tekrarlı temas; hız sıçramasını smoothingin silmemesi.

Video: beyaz oyun çizgisi, ayrı renkte gerçek duvar, çizgi dışındaki serbest alan; temas noktası/yüzey kimliği; kesikli sekme alternatifleri. 3D panel yalnız seçili nihai yol. Rapor: yanlış dışlamalar, duvar geçişleri, temas zaman hatası (insan doğrulanan olaylarda), sıçrama, gözlem uyumu ve belirsiz süre. Bağımsız konum gerçeği olmadan doğruluk iddiası yok.


## 23. Yanlış geri yakalama, süreklilik ve bölgesel ilişkilendirme — 2026-11-05

Durum: araştırma replay hattında uygulandı; üretim varsayılanına otomatik aktarılmadı. Referans vaka: 943.865–943.986s CAM1 yanlış tespit dizisi, 944.025s gerçek CAM2 dönüşü. Eski algoritmada 4.25m konum sıçraması seçiliyor, ardından gerçek ölçümler dışlanıyordu.

### 23.1 Hareket ve konum geri yakalama ayrımı
Oyuncu teması dalı önceki konumu koruyup yeni hız önerir. Ölçüm geri yakalama dalında geniş kovaryans yalnız aday üretir; genişletilmiş kovaryans fiziksel bağlantının kanıtı değildir. Önceki posterior kovaryansı ve son seçilmiş hedef ölçümünün zamanı ayrıca korunur. Bu son ölçüm bağımsız doğrulanmış ground truth değildir; ilişkilendirme hatası mümkündür.

Her geri yakalama adımında d = p_new - p_old hesaplanır. İmpuls kare içinde herhangi bir anda olabilir: beklenen yer değiştirme, v_old*dt ile v_new*dt arasındaki doğru parçasına projekte edilir. Kalan mesafe r fiziksel bağlantı artığıdır. Ölçek:

sigma² = 0.08² * dt/0.04 + lambda_max(P_old_position) + (8 * max(0, time_since_last_target-dt))².

P_old burada aday üretmek için şişirilmeden ÖNCEKİ kovaryanstır. z=r/sigma için Huber maliyeti: z<=3 ise 0.5*z²; aksi halde 3*(z-1.5). Maliyet yalnız geri yakalama adayının puanından düşülür. Sert hız/mesafe elemesi yapılmaz. Böylece kısa aralıkta büyük konum sıçraması pahalıdır; uzun kayıp ve belirsizlik daha fazla hareket olasılığına izin verir. Sayısal değerler deneysel, kalibre olasılık değildir.

İlk deneme tüm adımları dar süreklilik cezasına bağlamış ve konum belirsizliğini tamamen kaldırmıştı; gerçek geri dönüşleri bastırdığı için REDDEDİLDİ. imm_continuity_*_v1 sonuçları kullanılmamalı.

### 23.2 Tekrarlayan yanlış tespit geçmişi
Her beam dalı kamera başına yalnız kendi dışladığı ölçümlerden clutter tracklet tutar. İlk yanlış tespit uniform görüntü olasılığıyla değerlendirilir. Sonraki <=0.16s içindeki dışlanmış ölçümün koşullu olasılığı, %99 uniform + %1 sabit piksel hızı Gaussian karışımıdır; sigma=24+120*dt piksel. Yeni uzak tespitin desteği uniform bileşen sayesinde sıfırlanmaz. Hedef olarak kullanılan kamera ölçümü o kameranın clutter geçmişini temizler.

Bu, aynı krampona tekrar tekrar gelen tahminin her karede bağımsız uniform tesadüf sayılmasını önler. Aynı pikseller iki kere puanlanmaz, detector confidence olasılığa çevrilmez; görünüş/kimlik doğrulaması yapılmış sayılmaz. Model heuristiktir ve uzun, hareketli yanlış tespitler hâlâ risk taşır.

### 23.3 Geçmiş çeşitliliği ve offline yeniden açma
Ölçüm ilişkilendirme kökü × hareket modu için koruma 0.8s; hareket ailesinin mevcut koruması 0.28s. Bounded beam hâlâ yaklaşık; tüm derinlik/ilişkilendirme olasılıklarını saklamaz.

Kalite kontrolündeki konum-hız çelişkisi, seçilmiş ölçüm uyuşmazlığı veya ölçüm dışlaması aralığın ham gözlemlerle yeniden taranmasını tetikler. Refit yalnız yeni seçimin ölçümlerini kullanır; önceki dışlamalar kalıcı veto değildir.

Uzun episode içindeki konum-hız/ölçüm çelişkisi için ayrıca bölgesel yeniden ilişkilendirme uygulanır: olaydan en fazla 5 kare önceki kullanılabilir anchor; en fazla 1.6s pencere; episode başına en fazla 3 deneme. Ham ölçümlerle beam tekrar çalışır, ardından konum sürekliliği faktörlü ortak yerel refit denenir. Kabul için komşu sabit uçlar dahil ciddi kalite ihlali sayısı azalmalı ve dışlanan ölçüm sayısı artmamalı. Başarısız aday eski sonucu değiştirmez. Onarılmayan kalite sorunu provisional olarak kalır. Bunlar bağımsız doğruluk garantisi değil, gerilemeyi sınırlayan kabul kontrolleridir.

URTS bilinmeyen impuls sınırını doğrudan ortalamaz; bu sınırın iki tarafındaki konum sürekliliği yerel ortak refitle değerlendirilir. Tam episode yeniden çözümü, bölgesel ham ölçüm seçimi ve smoothing ayrı audit kayıtları taşır.

### 23.4 Doğrulama ve sınırlar
31 ilgili test geçti: tek/çift kamera yanlış ölçüm, dört kare tutarlı yanlış dönüş, gerçek şut, kayıp sonrası gerçek dönüş, geniş aday kovaryansının süreklilik cezasını gizleyememesi, bağımsız clutter geçmişi ve kalite üzerine ham ölçümle yeniden açma dahil.

Nihai replay klasörleri: outputs/evaluation/imm_continuity_scene915_v5 ve imm_continuity_scene1492_v5. Eski çıktılar korunur. Aynı detector önbelleği kullanılır; inference/etiket değişikliği yok. Tam klip ölçümleri REPORT.md içinde verilecek. Bölüm22 duvar geometrisi ayrı geliştirmedir; burada hâlâ eski saha önselleri kullanılıyor. Kalibrasyon/senkronizasyon bağımsız doğrulanmadı. Yaklaşık beam, sınırlı yeniden açma bütçesi ve hatalı başlangıç anchor'ı kalan sınırlamalardır.

Clutter karışımında ilk %50 ağırlık tam klipte dışlamayı fazla artırdı (915:25→72, 1492:7→81); bu nedenle v4 nihai sürüm sayılmadı. v5, muhafazakâr %1 tracklet önseli kullanır. Parametre bağımsız veride kalibre edilmemiştir.


## 24. Tamamlama çalışması ve çevre açıklamaları — 2026-11-05

Durum: geliştirme sürüyor; tam uygulandı beyanı değildir. v5 kabul edilen referans olarak korunur.

Kullanıcı açıklamaları: duvar noktaları göz kararı ve kamera bazlıdır; farklı numaralar tek kameranın gördüğü yerleri de kapsar. Eşit numaralar otomatik stereo eşleşme sayılmaz. Kale içleri ağdır; kalan fiziksel çevre duvar kabul edilebilir. Kameraların alt kör bölgeleri farklıdır, kamera sınırı fiziksel duvar değildir. Kör alanda bir kameranın tespit üretememesi diğer kameranın hedefini dışlama kanıtı sayılmaz. Kör bölge poligonları ve duvar yüksekliği henüz kayıtlı değildir.

Duvar kaydı kurtarıldı: history/1793885332447193817.json içinde cam1=14, cam2=15 nokta bulunur. annotations_recovered_two_cameras_20261105.json ayrı kopyadır; kaynak/aktif kayıtlar korunmuştur. SHA256 c8b1604c529813e678e1a02b8dfd73a114540abbcea5da012e4c33a7292819bd. outputs/evaluation/wall_ground_audit_20261105_v1 zemin projeksiyonu ve 8px işaretleme duyarlılığı varsayımını gösterir. Kalibrasyon hatası giderilmiş sayılmaz.

Eklenen araştırma seçenekleri:
- player_ball_relationship.py: dalın seçtiği ball ölçümleriyle kamera-yerel bağıl bbox geçmişi; yakınlık tek başına sahiplik değildir. Oyuncu hareketi görüntü hızından koşullu süreç önerisine çevrilir; ışın derinliği belirsizliği korunur, yeni ball ölçümü olarak sayılmaz. Sabit 0.4s bırakma yoktur. Global sahiplik henüz yoktur.
- association_imm: her ilişkilendirme geçmişine ayrı standart IMM tanı bankası. Aralarındaki Gaussianlar karıştırılmaz; tanı olabilirliği beam puanına tekrar eklenmez.
- continuous_selection: başlatılmış karelerde ölçüm seçimini baseline boşluklarına da uygular. İlk tek uzun aralık sürümü reddedildi; sonraki sürüm stereo doğrulama aralıklarını ve seçilmiş uç durumunu kullanır. İlk başlangıç hâlâ stereo UKF'dir.
- ball_environment.py: sonlu duvar temas zamanı ve sekme önerisi; ağ, bilinmeyen yükseklik ve kamera kör alanı ayrımı. Henüz beam/refit/video hattına bağlı değildir.

60s denemeleri (aynı raw input):
- v5: 115 kalite uyarılı kare, 57 dışlanmış ölçüm, en büyük ardışık final adımı 3.992m.
- imm_complete_scene915_60s_candidate_v6: 256 uyarı, 117 dışlama, 32.65m adım; REDDEDİLDİ.
- imm_player_scene915_60s_candidate_v7: 173 uyarı, 31 dışlama, 20.18m adım; REDDEDİLDİ. Oyuncu modu 92 karede seçilmesi başarı sayılmaz.
- imm_continuous_scene915_60s_candidate_v7: 111 uyarı, 57 dışlama, 4.542m adım; referansın yerine kabul edilmedi. Bu iç tutarlılık ölçümleri bağımsız 3D doğruluk değildir.

Kalan işler: oyuncu modeli regresyonlarını düzeltmek; geometri ve duvarı tüm puanlama/refit hattına bağlamak; kamera/global kimlik ve sahiplik; başlangıç ölçüm kabulü; kalıcı geç-çapa kurtarma kuyruğu; kalibrasyon/senkron denetimi; üretim uçtan-uca bağlama. Drag/Magnus deneysel kalır. L4 performans ölçümü sonradır.


### 24.1 Yerel bellek olayı ve korumalar

Kullanıcı yeniden başlatma öncesi sistemin kasıldığını bildirdi. Önceki boot kernel/userspace kayıtlarında kesin OOM kill bulunamadı; RAM kaynaklı olduğu kesinleştirilmedi. Makinede yaklaşık 16GB RAM var. İki v7 regresyonu da tamamlanmış, 1501 kare ve summary.json diske yazılmıştır; yeniden inference gerekmez.

replay_resources.py yerel koşular için tek süreç kilidi ve varsayılan 3GiB sanal adres alanı üst sınırı uygular. Başlangıçta MemAvailable'dan 2GiB sistem payı çıkarılır; daha düşük bütçe gerekiyorsa sınır azaltılır, yüklenmiş kütüphanelere yer yoksa koşu başlamaz. Bu RSS ölçümü veya işletim sistemi genel bellek garantisi değildir; RLIMIT_AS süreç sınırıdır. Başka uygulamaların tüketimi bu limite dahil değildir.

Büyük JSON dosyaları tüm temizlenmiş kopyayı ve büyük metin dizgesini aynı anda üretmeden akışla yazılır. Runner native hipotez dizilerini korur; dışa aktarımda ikinci Python liste kopyası oluşturmaz. Tamamlanan aralıklar progress.json'a kaydedilir; bu kayıt otomatik resume desteği olarak sunulmaz. Dosyalar .partial üzerinden atomik değiştirilir. Uzun koşular yeniden başlatılmadı.


## 25. Oyuncuyla hareket hipotezi düzeltmeleri — 2026-11-06

YOLO modeli ve inference önbelleği değişmedi. Buradaki player modeli bir hareket/ilişki hipotezidir.

### 25.1 Tespit edilen hatalar ve süreç düzeltmesi

İlk sürüm tek kamera Jacobianının ışın yönündeki boşluğuna her adımda 64 (m/s)^2 hız varyansı ekliyor ve önceki hız sigma noktalarını tek ortalamayla değiştiriyordu. Böylece önceki ray kovaryansı/çapraz kovaryansı taşınmıyor, yeni belirsizlik diğer modlara da sızıyordu. Yeni serbest-player süreci v'=N*v+v_image kullanır; N=I-J^+J. Her sigma noktasının ışın bileşeni korunur. Yeni bbox hareketi gürültüsü yalnız gözlenebilir uzaya taşınır; 8m/s ray varyansı tekrar tekrar eklenmez.

Tek kare bbox farkı yerine son yaklaşık 0.24s üzerinde affine bbox-relative nokta hareketi doğrusal kestirilir. Hız gürültüsü mevcut frame dt'sine bölünmek yerine fit zaman aralığı ve artıklarından hesaplanır. Zaman içinde kutunun içinden geçen topun küçük ardışık farkları sahiplik sayılmaz; bağıl konum yayılımı da kontrol edilir. Aktif oyuncu hipotezi başka camera_id/track_id'ye sessizce geçemez. Global kişi eşleşmesi olmadığı için çapraz kamera sahiplik devri henüz yoktur.

Ground ebeveynden gelen player dalı, player-ground alt türünü taşır: J_xy ile zemin üzerindeki hız çözülür, Z=0 ve Vz=0 koşulu o dalda korunur. Bu bir zemin hipotezidir; tek kameradan kesin 3D ölçüm çıkarıldığı anlamına gelmez. Ground/air alternatifleri beam içinde kalır. Serbest-player dalında ışın belirsizliği korunur. Doğrulanmış elinde/ayağında sınıflandırması üretilmez.

Yerel refit artık seçilmiş player süreç parametrelerini kullanır. Player süreci olmayan bir satır sabit hızlı model diye yeniden yorumlanmaz; refit reddedilir. Ground-player için zemin kısıtı korunur.

### 25.2 Offline aday kabulü

Player seçeneği açıkken aynı başlangıç x/P ve aynı ham gözlemlerle önce player kapalı referans, ardından player açık aday sırayla çözülür. İki detector inference veya paralel worker yoktur. Aday için daha fazla kalite uyarısı veya daha fazla gözlem dışlama kabul edilmez. Ham maksimum kare adımı tek başına ret nedeni değildir: önceki/sonraki hızların kare içi impuls zamanıyla açıklayabildiği yer değiştirme çıkarılır. Kalan konum-hız artığı mevcut 0.08m*sqrt(dt/0.04) süreç ölçeğinde değerlendirilir; 3 ölçek üzerindeki fazlalığın referansa göre artması reddedilir. Bunlar deneysel kalite kontrolleridir, kalibre posterior veya bağımsız doğruluk değildir.

Aday ayrıca uyarı/dışlama/uyumsuzluk ölçülerinden en az birinde belirgin tutarlılık kazanımı göstermelidir. Kabul edilmezse bütün referans geçmişi korunur; kare kare iki yol yamalanmaz. Adayın nedenleri ve önce/sonra sayıları `player_candidate_audit` içinde saklanır. Bu kontrol ilk aşamada beam/URTS çözümüne uygulanır; refit kendi ek kalite kontrollerini taşır.

### 25.3 Kontroller ve sınırlar

55 ilgili test geçti. Top 1s görünmezken oyuncunun 1→4m/s hızlandığı sentetik testte, görünmez bölümde X konumu ortalama hatası player kapalı 1.398m, düzeltilmiş hipotez açık 0.119m oldu. Bu bilinen-geometri sentetik doğrulamadır, gerçek maç başarısı iddiası değildir. Kabul kontrolü bu örneği kabul eder.

Gerçek 948.062–957.494s kısa testte yalnız kovaryans düzeltmesi 133, zemin alt türüyle 118 uyarı üretmişti; referans 71 uyarıdır. Bunlar kabul edilmemiştir. Kabul kontrolünün ilk testinde riskli aday reddedilip 71 uyarılı referans korunmuştur. Diğer kısa testlerde belirgin kazanım yoksa mevcut sonuç tutulmuştur. Bu yüzden player modu ana çözümün yerine koşulsuz geçirilmez.

Aynı 1501-frame kaynak üzerinde `imm_player_guarded_scene915_60s_v8` bütünlük denemesi ayrı çıktıdır. Bellek sınırı çalışma başında mevcut boşluğa göre 2.30GiB sanal adres alanına indirilmiştir. Sonuçlar tamamlanınca o koşunun comparison.json/REPORT.md kaydı esas alınmalıdır; burada önceden başarı varsayılmaz.


## 26. Yerel onarımda pencere sürekliliği ve bütçe — 2026-11-06

Bu bölüm Bölüm25'in üzerine gelen araştırma düzeltmesidir. Varsayılan üretim hattı veya detector değişmedi.

v8 tam 60s koşusu 46 aralığın tamamını işledi. Üst düzey player aday kontrolü 2 aralığı kabul etti; bölgesel yeniden açma ayrıca player yolları seçebildiğinden bu sayı bütün alt kararların toplamı değildir. Sonuçtaki player kare sayısı 25'tir. Kalite uyarılı kareler v5 115→v8 112, dışlanan ölçüm 57→56; tüm ham ölçümlerde ortalama geri projeksiyon 34.515→33.879px. Ancak maksimum ardışık final adımı 3.992→4.566m oldu. v8 genel referans olarak ONAYLANMADI.

955.776s sıçramasının kaynağı bölgesel refit idi: pencerenin ilk durumu, geniş başlangıç kovaryansıyla metrelerce kayabiliyor; pencere dışındaki önceki kare sabit kalıyordu. İçeride toplam ciddi hata sayısı azalsa da yeni bir giriş sıçraması oluşabiliyordu. Ayrıca 5 kare geri gitmek, kayıp döneminin içinde bir tahmini başlangıç kabul edebiliyordu.

Yeni kurallar:
- Bölgesel çözüm, 2s bütçe içinde destekli/uyumlu son kullanılan ölçüm karesine geri yürüyebilir. Kullanılmış ölçüm doğrulanmış ground truth değildir. Başlangıç bulunamazsa kayıt düşülür; bu tanı gerçek optimizasyon bütçesini tüketmez.
- Sabit komşu yol varsa paylaşılan başlangıç/bitiş konumları, yerel çözüme koşullu konum kısıtı olarak verilir. Bunlar yeni kamera/triangulation faktörleri değildir. Yalnız bu sabit pencere içinde çözülemiyorsa onarım reddedilir; daha geniş geçmiş gerekir.
- Giriş ve çıkış hareket sürekliliği ayrı ayrı karşılaştırılır. İçerideki ortalama/sayım kazanımı, kötüleşen bir birleşim kenarını gizleyemez.
- Koşullu uç kısıtlı refitte Gaussian başlangıç önseli, konum süreç artıkları ve sabit konum kısıtları quadratic kayıpla korunur. Kamera, hız ve geometri faktörlerinde soft_l1 devam eder. Böylece tek büyük konum sıçramasının robust kayıpla ucuzlaştırılması önlenir. Bu beam'de sert erken eleme değildir.
- Sabit konuma koşullanma mutlak konum kesinliği gibi sunulmaz: yerel Laplace kovaryansına gelen yol belirsizliği korumacı biçimde eklenir; covariance_kind=conditional_local_laplace_with_incoming_uncertainty. Tam global posterior kovaryansı olduğu iddia edilmez.
- İlk 80 değerlendirme bütçesi dolmuş, maliyeti düşmüş koşullu refit, son iterasyondan yalnız bir ek 80 değerlendirmelik devam yapabilir. Yakınsama ve mutlak kalite koşulları kaldırılmaz; optimizer_passes ve toplam nfev kaydedilir.
- Bölgesel yeniden açmadaki player aday kabul/ret kaydı ayrıca audit içine taşınır.

59 ilgili test geçti: uçların korunması, sıçramalı seed'in sürekli yola çevrilmesi, işlem bütçesinden kontrollü devam, kayıp öncesine geri sarma ve başlangıç bulunamayan tanıların bütçeyi tüketmemesi dahil.

Aynı x/P başlangıcında 948.062–957.494s (237 frame) kısa kontrolü: temel beam yolunda 6.824m maksimum adım ve 71 uyarı vardı. Son bounded recovery ile maksimum adım 0.843m, uyarı 63 oldu; dışlanan ölçüm 36 kaldı. Seçili ölçümlerde ortalama hata 20.242→18.576px. Bu karşılaştırma v5'in tüm-klip 3.992m metriğiyle karıştırılmaz; kısa kontrol yerel refit öncesi aynı anchor'dan başlayan beam referansıdır.

Diğer klipten kısa kontrollerde 1497.491417924s CAM2 eldiveni yine dışlandı, CAM1 kullanıldı. 1506.764–1507.483s ve 1508.642–1509.482s şut sonrası pencerelerde ölçüm dışlama sıfırdı. Bu, tüm diğer klibin son refit değişiklikleriyle yeniden doğrulandığı anlamına gelmez.

Son bütünlük adayı imm_player_guarded_scene915_60s_v9 ayrı klasörde, tek süreç ve sistem belleğine göre indirilen sanal adres alanı sınırı altında çalıştırılır. Tam sonuç comparison.json/REPORT.md ile raporlanır. L4 hız testi, üretim entegrasyonu, kör alan poligonlarının girilmesi, duvarların takip/refit bağlantısı, global oyuncu kimliği ve tam geç-çapa kurtarma kuyruğu henüz tamamlanmadı.


### 26.1 Tüm-klip v9 sonucu ve varsayılan politika

v9 1501 kare / 46 aralığı tamamladı. Uyarılar 115→109, dışlamalar 57→64, maksimum adım 3.992→4.221m; yeni maksimum 967.686s. Tüm ham ölçümlerde ortalama hata 34.515→32.986px, fakat bu bağımsız doğruluk değildir. Konum belirsizliği yüksek offline kare 1→13; gelen kovaryans korunduğu için bu artış da raporlandı. v9 referansın yerine ONAYLANMADI.

Varsayılan reassociate_quality_windows politikası v5 olarak korunur. Yeni 2s geri sarma, sabit uçlar, quadratic konum süreci ve sınırlı optimizer devamı `robust=True` / CLI `--robust-regional-recovery` ile açılır. Player hipotezi ayrıca `--player-relationship` seçeneğidir. Opt-in ayrıldıktan sonra da 59 test geçti.

Tek süreçte ölçülen tepe RSS 292.3MiB; cached replay 8:41.39. Inference/render dahil değil, L4 testi yapılmadı. Sonuçlar outputs/evaluation/imm_player_guarded_scene915_60s_v9/REPORT.md ve promotion_decision.json içindedir.
