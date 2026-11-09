# Soccer Analyzer çalışma kuralları

- Bu proje bağımsızdır. Geliştirmeleri bu klasörde yap; futsal_track_tr dosyalarını değiştirme.
- Üst klasördeki AGENTS.md ve RTK kuralları geçerlidir. Kullanıcı açıkça istemedikçe commit veya push yapma.
- Ball etiketleri için kullanıcının nihai ball veri seti yetkilidir; player sonuçları bunların üzerine yazılamaz. Kilitli veri ve modelleri koru.
- futsal_track_tr yalnızca inceleme referansıdır; kaynak kodunu bu projeye kopyalama veya import etme. Uygulama paketi src/soccer_analyzer altındadır.
- Onaylı geometri verisini koru; görsel onayını fiziksel kalibrasyon doğrulaması sayma.
- Yerel bellek sınırlıdır; ağır işleri paralel başlatma, mevcut replay kaynak sınırlarını kullan.
- Yeni çıktı ve dokümantasyonu bu proje içindeki outputs ve docs klasörlerinde tut.
