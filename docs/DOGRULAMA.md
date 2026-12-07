# Test ve değerlendirme

Proje kökünde `python -m pytest -q` çalıştır. Bağımsız alana geçişte 94 test geçti. Sentetik iki kamera replay’i 24 kare işlendiğini ve tek kamera aralığında offline çözüm üretildiğini doğruladı.

Gerçek kamera değerlendirmesinde önce senkron ve kalibrasyonu kontrol et. Ardından sabit bir gözlem dosyasıyla UKF ve offline çözümü aynı karelerde karşılaştır. Sonucu iki kamera, tek kamera ve ölçümsüz aralıklar için ayrı raporla.

- Yerden hareket, havada hareket, tek kamera örtülmesi, yeniden görünme ve ani yön değişimi içeren aralıklar seç.
- Kare sayısı, başarılı ve başarısız aralıklar, konum üretilmeyen kareler ve ölçüm dışlamalarını kaydet.
- Yeniden projeksiyon hatasını geometrik uyum olarak raporla. Metrik 3B doğruluk için bağımsız referans gerekir.
- Sonuca eşlik eden girdi ve kalibrasyon hash’lerini, kod sürümünü, seçenekleri ve ölçüm ortamını sakla.

Bağımsız çalışma alanında gerçek maç değerlendirmesi için lisanslı kayıt ve kayıt kalibrasyonu hazırlanacak.
