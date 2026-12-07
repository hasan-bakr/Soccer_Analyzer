# İki Kameralı Oyuncu Takibi

Bu belge aktif kutu tabanı deneyini tanımlar. Oyuncu konumu, YOLO kutularının kalibre saha düzlemindeki uyumu ve zamana yayılan hareket ölçümleri üzerinden hesaplanır. Duruş etiketleri önceki deneyin parçasıdır. Ana akışta ölçüm seçimini belirlemez. Önceki deneyler ve açık saha örnekleri [PLAYER_TAKIBI.md](PLAYER_TAKIBI.md) içinde kayıtlıdır.

## Giriş ve kamera içi iz

Her kameradan orijinal piksel koordinatında YOLO kutuları ve kayıt zaman damgaları alınır. Kamera başına bağımsız yerel iz kimliği kullanılır. Tamponlu IoU, kalibre saha hareketi ve örtücü kanıtı eşleştirmeyi destekler. Belirsiz adayda yerel iz bölünebilir. Kısa kayıptan doğru ize dönüşte OC-SORT ORU, son gerçek gözlem ile geri dönüş arasında sanal merkez ölçümleri kullanarak 2B hızı yeniden kestirir. Kamera içi tahmin kutusu fusion için gözlem sayılmaz.

## Kameralar arası eşleştirme

Ölçüm noktası kutunun alt-ortasıdır. Kamera kalibrasyonu bu pikselin ışınını Z=0 düzlemiyle kesiştirir. Piksel belirsizliği izdüşüm Jacobian'ı ile saha kovaryansına taşınır. Zamanları yakın iki taban için maliyet şöyledir.

$$
d^2_{12}=(p_1-p_2)^\top(\Sigma_1+\Sigma_2)^{-1}(p_1-p_2)
$$

Adaylar mesafe ve üçgenlenen taban yüksekliğiyle süzülür. Macar algoritması henüz bağlanmamış izler için bire bir eşleşme yapar. Beş ardışık karede aynı çift seçilirse ortak kimlik kilitlenir. Bir kamera geçici olarak kaybolduğunda diğer kamera aynı ortak kimliğe ölçüm verebilir. Yeni bir yerel kimlikle dönen oyuncuyu eski ize bağlama henüz uygulanmadı.

## Konum filtresi ve ölçüm kararı

IMM-UKF düşük ve yüksek manevra modelleriyle saha konumunu ve yatay hızı tahmin eder. Eski filtreyle ortak durum vektöründeki boy bileşeni bu deneyde ölçümle güncellenmez. Her kamera için güncellemeden önce kendi zaman damgasına ilerletilen tahmin kullanılır. Bir kamerayı güncellemek diğer kameranın o karede raporlanan artığını değiştirmez.

$$
\Delta_c=p_c^{\mathrm{YOLO}}-\hat p_c^{\mathrm{UKF}},\qquad
d_c^2=\Delta_c^\top(\Sigma_c+P_{xy,c})^{-1}\Delta_c.
$$

Metre farkı vektörün normudur. Piksel farkı, UKF saha tahmininin kameraya geri projeksiyonu ile kutu tabanı arasındaki mesafedir. Mahalanobis değeri kovaryansı hesaba katar ve bir yüzde değildir. Örtüşme, eldeki kameralardan en az birinde hedef kutunun başka gözlenen kutuyla kesişmesidir.

| Görünüm | Uygulanan karar |
| --- | --- |
| İki kamera, örtüşme yok | Stereo uyumluysa ağırlık en az 0,75'tir. Büyük ortak sapmada filtre konum kovaryansı genişletilebilir. |
| İki kamera, örtüşme var | Stereo uyumluysa her kamera için ağırlık ayrı hesaplanır. Ağırlık 1/(1+d²/9) ve kabul sınırı d² ≤ 9'dur. |
| Tek kamera, örtüşme yok | Ağırlık 1/(1+d²/9). |
| Tek kamera, örtüşme var | Ağırlık 1/(1+d²/4). Tek başına örtüşen taban daha sıkı değerlendirilir. |

İki camın tabanı stereo olarak çelişirse yalnız UKF artığı daha küçük olan taban aday kalır. O aday da ilgili ağırlık sınavından geçer. Güncelleme için ağırlık en az 0,50 olmalıdır. Deneyde stereo maliyet sınırı 12, zaman toleransı 25 ms ve üçgenleme zemin toleransı 0,45 m'dir. Eşikler kendi saha ölçümlerimizle doğrulanacaktır.

## Çevrimdışı çıktı

Beş ardışık ölçüm destekli fusion karesi aday saha izini doğrular. Bir karede iki kamera ölçüm verse de sayaç bir ilerler. Kısa iç boşluklar ileri filtre ve çevrimdışı RTS ile ele alınır. Son kabul edilen ölçümden sonraki tahmin kuyruğu kesilir. Kamera panellerinde turkuaz nokta YOLO tabanı, mor artı güncelleme öncesi tahmin, G ile gösterilen yeşil veya sarı nokta nihai saha izinin geri izdüşümüdür. 3B sahada yeşil ölçüm destekli konumu, sarı ara tahmini gösterir.

## Açık doğrulama işleri

- Aynı oyuncunun iki kamerada doğru eşleştiğini ve parçalanan yerel izlerin kaç yeni ortak kimlik ürettiğini işaretli karelerde doğrula.
- 1512.531 s örneğinde iki taban stereo açısından uyumlu kaldığı hâlde UKF ikisini de eledi. Birkaç kare süren stereo uyuşmasıyla toparlanma ve hızın yeniden kestirimi deney olarak ele alınacak.
- Kalibrasyon ve harita hizasını bilinen saha noktalarıyla, oyuncu konumunu bağımsız referanslarla ölç. UKF–YOLO artığı tek başına gerçek konum hatasını ölçmez.
- Top takip üretim hattına entegrasyon, bu bağımsız akış doğrulandıktan sonra yapılacak.
