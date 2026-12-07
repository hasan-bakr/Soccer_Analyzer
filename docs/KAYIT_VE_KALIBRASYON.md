# Kayıt seçimi ve kamera kalibrasyonu

Aynı maçın zaman örtüşmesi olan iki sabit açısını seç. Kaynak URL’lerini, lisans metnini, atıf koşullarını ve izin verilen kullanım biçimlerini kaydet. Kamera başına çözünürlük, kare hızı, zaman tabanı ve ortak referans olaylarından çıkarılan zaman ofsetlerini sakla. Pan, zoom, kamera hareketi veya kesme varsa sahneyi sabit kamera kanıtı olan aralıklara böl.

Kalibrasyon şeması `soccer_analyzer_camera_geometry_v1`. [Sentetik örnek](../tests/fixtures/synthetic_cameras.json) alanların biçimini gösterir.

| Alan | İçerik |
|---|---|
| `cameras.cam1`, `cameras.cam2` | Her kamera için kalibrasyon kaydı |
| `K`, `dist` | Kaynak görüntüye karşılık gelen 3×3 iç parametre matrisi ve lens katsayıları |
| `K_undistorted` | Düzeltilmiş görüntü için 3×3 iç parametre matrisi |
| `world_to_cam` | Dünya koordinatından kameraya 4×4 rijit dönüşüm |
| `height_sign` | Kaydedilmiş dünya Z eksenini pozitif yukarı yüksekliğe çeviren ±1 |
| `field_dimensions_m` | Saha boyu ve eni, metre cinsinden |
| `field_display_bounds` | Gösterim dönüşümünün x min, x max, y min, y max sınırları |
| `status` | Kalibrasyonun kaynak ve doğrulama durumu |

Kamera ofsetlerini maçın başında ve sonunda ortak olaylarla kontrol et. Kalibrasyon için kullanılan noktalardan ayrı saha noktalarında geri projeksiyon hatasını ölç. Saha zemininden yüksekteki noktaları zemin homografisiyle çözme. Gözlem üreticisi yeniden boyutlandırılmış görüntü kullanıyorsa koordinatları kalibrasyonun piksel düzlemine geri dönüştür.
