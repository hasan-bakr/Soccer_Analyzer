# Nihai onaylı sahne

Kalıcı kaynak: `assets/scenes/futsal_final_v1/scene.json`. Onaylı görseller aynı klasörde. Yeniden üretim: `tools/visualization/render_final_scene.py`. Bu son onay, aşağıdaki deney yollarının yerine geçer. Eski deney çıktıları temizlendi; kaynaklar nihai paket içinde korunur. Fiziksel kalibrasyon doğrulanmış değildir. 2D kilitler data/geometry_locks altında korunur.

---
# En son kullanıcı onayı — sabitlenmiş nihai kayıt

Yetkili kayıt: `data/geometry_locks/approved_camera_maps_20261108T174259Z`. Güncel işaretçi: `data/geometry_locks/LATEST_APPROVED.json`.

Bu kayıt önceki aktarım, TPS ve P13 oran tahmini adaylarının yerine geçer. Son yöntem: bağlı kenar kesişimleri; duvar için kale arkası referansı; Cam1 P12 devamı P20–P21 ile kesişir. İki kamera çıktısı kullanıcı tarafından onaylandı. Kaynaklar salt okunur kopyalandı ve SHA256 doğrulandı. Yeni 3D dönüşüm bu kaynakları değiştiremez.

Aşağıdaki bölümler tarihçedir.

---

# Son karar: kameralar arası gözlem aktarımı, ileri uzatma yasak

- Kullanıcı aynı adlı noktaların her zaman aynı fiziksel yeri gösterdiğini doğruladı; duvar P numaraları da bu kurala dahildir. Bu kural geçmişteki kamera-yerel numaralama varsayımının yerine geçer.
- Güncel aday: `outputs/maps/cross_camera_observed_v2/maps.json`.
- Ortak 19 saha ve 13 duvar noktasıyla toplam 32 referans kullanılır.
- Tek kamerada bulunan noktalar kaynak gözlem olarak saklanır. Diğer kameranın kayıtlı noktaları değiştirilmez.
- İleri çizgi uzatma, yeni köşe kesişimi üretme ve referans kapsama alanı dışında dönüşüm ekstrapolasyonu kapalıdır.
- İki kamera arasında yerel üçgen içi koordinat aktarımı kullanılır; homografi, kamera pozu veya metre şablonu kullanılmaz.
- Kaynak çizgilerin yalnız güvenli üçgenlerde kalan parçaları aktarılır. Desteksiz boşlukların üzerinden çizgi bağlanmaz.
- Aktarılan konum karşı kameranın gözlemidir; hedef görüntü koordinatına dönüşümü bir kestirimdir. Fiziksel doğruluk, matematiksel olarak referanslardan birebir geçmekle garanti edilmez.
- Her yönde üç ters yönlü üçgen saptandı ve transfer dışında bırakıldı. Nokta adları çıktı raporundadır. Çıktı henüz bütün kör bölgeleri tamamlamış değildir.
- Önceki `point_authority_undistorted_v1` dosyasındaki ileri kör uzantıları artık yetkili değildir; yalnız gözlenen kısımları veri kaynağıdır.

---

# Güncel yetkili yöntem — kullanıcının son kararı

Yetkili kaynak: `outputs/maps/point_authority_undistorted_v1/maps.json`.

- İki ayrı harita: saha beyaz çizgileri ve duvar sınırları.
- Her kameranın ham fisheye noktaları aynen korunur; çizgiler bu noktalardan birebir geçer.
- Noktalar ve çizgiler aynı mevcut lens dönüşümüyle düzeltilir.
- Kör bölge uzantıları lensi düzeltilmiş görüntü düzleminde hesaplanır ve tahmin olarak işaretlenir.
- Homografi, solvePnP, metre şablonu veya eski 3D geometriye uydurma kullanılmaz.
- Çizim yalnız bu dosyayı okur. Çizim sırasında koordinat taşıma, köşe hizalama veya paralellik dayatma yapılamaz.
- Haritaların birimi düzeltilmiş görüntü pikselidir. İki kamera ortak metrik/3D harita kabul edilemez; böyle bir dönüşüm ayrı ve açıkça yetkilendirilmiş bir adımdır.
- Cam1 duvar kör köşesi mevcut kaynakta tamamlanmamıştır. Eksik veri varmış gibi sessizce köşe oluşturulamaz.
- Tasarım: `outputs/design/point_authority_maps_v4`. Kaynak geometrinin değişmemiş kopyası ve SHA256 değeri bu çıktı yanında saklanır.

Aşağıdaki eski 3D aday notları geçmiş içindir; güncel yetkili yöntemi değiştirmez.

---

# Geometri referans kuralları

- Kullanıcının ham fisheye görüntüde kaydettiği noktalar gözlemlerin yetkili kaynağıdır. Noktalar kaymayı gizlemek amacıyla taşınamaz.
- Saha, kaleler, duvarlar ve kameralar aynı kamera koordinat dönüşümleriyle hesaplanır. Farklı homografi ve pose hesaplarının çıktıları sessizce karıştırılamaz.
- Tasarım renk, kamera bakış açısı ve katman görünürlüğünü değiştirebilir. Fiziksel koordinatlar estetik amaçla değiştirilemez.
- Köşe uzatmaları ve belirsiz duvar parçaları tahmin olarak kaydedilir. Kör nokta görünmezliği duvar değildir.
- Şablon boyutları bağımsız ölçüm değildir. 42 × 23,3 m mevcut ölçek ön kabulüdür.
- Tek 3D noktayı iki kamerada aynı anda işaretlere oturtamıyorsak hata raporlanır; kameraya özel deformasyonla bu tutarsızlık gizlenemez.
- Takip ve çizim aynı doğrulanmış geometri dosyasını kullanmalıdır. Yeni aday henüz takip sistemine bağlanmadı.
- v1/v2 tasarım çıktıları fiziksel kalibrasyon kaynağı değildir.

## Güncel aday

`outputs/evaluation/geometry_point_authority_v12/geometry.json`

Yeni saha kontrolleri, duvar işaretleri ve kör sınır noktaları ortak kamera geometrisiyle işlendi. Sonuç doğrulanmış değildir. Kamera pozları hâlâ mevcut lens katsayıları ve eski saha ölçü şablonundan kestiriliyor. Ortak saha noktalarının iki kameraya geri izdüşümünde en yüksek hata yaklaşık 24,3 px. Bu hata giderilmeden üretim kalibrasyonu olarak kabul edilmez. Tam doğruluk veya top takibinde %100 başarı garanti edilmez.
