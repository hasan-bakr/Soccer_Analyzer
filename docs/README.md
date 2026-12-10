# Soccer Analyzer dokümantasyonu

## Önerilen okuma sırası

1. [Proje özeti](../README.md) — Projenin amacı, temel girdileri ve çevrimdışı çalışma biçimi.
2. [Kayıt seçimi ve kamera kalibrasyonu](KAYIT_VE_KALIBRASYON.md) — Top ve oyuncu takibinin ortak temeli olan kamera kayıtları, kalibrasyon ve saha koordinatları.
3. [Top takibi teknik tasarımı](TOP_TAKIBI_IMM_UKF_TEKNIK_TASARIM.md) — Top ölçümü seçimi, IMM-UKF ve çevrimdışı iz düzeltmesi.
4. [Oyuncu takibi teknik tasarımı](PLAYER_TAKIBI.md) — Güncel oyuncu takip hattı, kamera senkronu, kimlik eşleştirme, saha konumu hesabı, yeniden üretim adımları ve açık problemler.
5. [Birleşik top ve oyuncu takibi teknik tasarımı](BIRLESIK_TAKIP_TEKNIK_TASARIM.md) — Tek GPU geçişli NVDEC+TensorRT mimarisi, optimize `Track-in-3D`, oyuncu-farkındalıklı çok çekirdekli top kurtarma, fiziksel duvar sınırları ve Modal A100 ölçümleri.

## Çalıştırma ve değerlendirme

- [Kurulum ve çevrimdışı yeniden oynatma](KURULUM_VE_REPLAY.md) — Ortam kurulumu ve çalıştırma komutları.
- [Doğrulama ve değerlendirme](DOGRULAMA.md) — Testler ve sonuçların nasıl değerlendirileceği.

[Önceki oyuncu takibi tasarım özeti](PLAYER_TAKIP.md) geçmiş kararları incelemek için okunabilir. Güncel uygulamanın teknik referansı `PLAYER_TAKIBI.md` dosyasıdır.
