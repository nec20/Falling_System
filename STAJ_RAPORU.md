# Staj Raporu — Yaşlı Düşme Algılama Sistemi

**Proje:** Raspberry Pi 4 üzerinde gerçek-zamanlı yaşlı düşme algılama
**Geliştirme Ortamı:** Python 3.12, MediaPipe BlazePose, PyTorch, OpenCV
**Hedef Donanım:** Raspberry Pi 4 (8 GB) + Pi Camera v2

---

## 1. Projenin Amacı

Yaşlı bireylerin evde tek başınayken düşmesi, geç müdahale durumunda ciddi
sağlık riskleri doğurabilen yaygın bir kaza türüdür. Bu staj çalışmasında,
düşük maliyetli bir gömülü cihaz (Raspberry Pi 4) üzerinde çalışan,
**görüntüden iskelet (pose) çıkararak düşmeyi tespit eden** bir sistem
geliştirilmiştir. Sistem düşmeyi algıladığında bakıcıya e-posta uyarısı
gönderebilmekte, buzzer çaldırabilmekte ve düşme anının ekran görüntüsünü
kaydedebilmektedir.

## 2. Geliştirme Adımları

Proje iki ana yöntem ve bunların birleşiminden oluşan üç aşamada
geliştirilmiştir:

### Aşama 1 — BlazePose + Kural Tabanlı Algılama (`blazepose_project/`)
İlk yöntem hızlı bir MVP olarak tasarlandı. MediaPipe BlazePose modeli her
kareden **33 adet vücut landmark’ı** çıkarır. Bu landmark’lardan dört sinyal
hesaplanır ve eşik değerleri ile birleştirilir:

1. **Postür analizi:** Gövde dikeylik açısı, baş yüksekliği, en-boy oranı.
2. **Hız analizi:** Frame’ler arası baş Y-velocity (hızlı aşağı hareket).
3. **Zamansal oylama:** Tek bir kare yerine, ardışık 5 karede düşme şüphesi.
4. **Yatış doğrulaması:** 10 kare boyunca yatay kalma → `LYING` durumu.

Bu adımlar bir **state machine** olarak modellenmiştir:
`UNKNOWN → NORMAL → SUSPICIOUS → FALL → LYING`.
Tüm eşik parametreleri `config.json` üzerinden konfigüre edilebilir; ayrıca
`tune_thresholds.py` ile etiketli veri üzerinde optimum eşikler otomatik
aranabilmektedir.

### Aşama 2 — LSTM ile Derin Öğrenme Yöntemi (`ikinci_yontem/`)
Kural tabanlı yöntem çok hızlı (Pi 4’te ~25 FPS) olmakla birlikte, hızlı
oturma gibi günlük hareketlerde yanlış pozitif (~%10-15) verebiliyordu.
Bu sorunu azaltmak için **zamansal hareket paternlerini öğrenen** bir
derin öğrenme modeli eklendi:

- **Veri hazırlama:** Düşme ve normal aktivite videolarından MediaPipe ile
  landmark’lar çıkarıldı (`data_preparation.py`). 13 önemli landmark seçildi
  (baş, omuzlar, dirsekler, eller, kalçalar, dizler, ayak bilekleri) ve her
  landmark için 4 değer (x, y, z, görünürlük) kullanıldı.
- **Sequence yapısı:** 20 karelik (~0,67 sn) pencere → her örnek
  `(20 kare × 52 özellik)` boyutunda bir matristir.
- **Model mimarisi (PyTorch):** İki katmanlı **Bidirectional LSTM**
  (128 + 64 birim) → BatchNorm → Dropout → Dense(32) → Sigmoid çıkışı.
  Yaklaşık 150 K parametre, ~2-3 MB model boyutu.
- **Eğitim:** Veri yetersizliğine karşı **data augmentation** (×4 çoğaltma),
  `BCEWithLogitsLoss`, `Adam` (lr=1e-3, weight_decay=1e-3 ile L2),
  Early Stopping ve LR scheduler ile.
- **Voting mekanizması:** Çalıştırmada son 3 kare üzerinden oylama
  (`vote_threshold=0.6`) yapılarak anlık titremeler filtrelenir.

### Aşama 3 — Hibrit (Ensemble) Sistem (`hybrid_detector.py`)
Bağımsız testlerde **BlazePose’un recall’i yüksek (~%88) ama precision’ı düşük
(~%58)**, **LSTM’in ise precision’ı yüksek ama recall’i daha düşük** olduğu
görüldü. İki sistemin güçlü yönlerini birleştirmek için bir **ensemble**
sınıfı yazıldı:

| Durum | Karar |
|---|---|
| Her iki sistem de FALL | **CONFIRMED_FALL** → alarm tetiklenir |
| Sadece bir sistem FALL | **WARNING** → loglanır, alarm verilmez |
| Hiçbiri FALL değil | **NORMAL** |

Bu mantık sayesinde yanlış pozitifler büyük ölçüde elenirken gerçek
düşmelerin kaçırılma oranı düşük tutulmuştur.

## 3. Yardımcı Bileşenler

- `pose_detector.py` — MediaPipe BlazePose wrapper’ı.
- `alert_system.py` — Gmail SMTP üzerinden e-posta, GPIO buzzer kontrolü,
  ekran görüntüsü kaydı.
- `test_camera.py`, `test_video.py`, `test_hybrid.py` — kamera ve toplu
  performans testleri (Accuracy / Precision / Recall / F1 / Confusion Matrix).
- `augmentation.py` — sequence düzeyinde veri çoğaltma (zaman ekseninde
  jitter, ölçek değişimi vb.).
- `config.json` (her iki projede) — tüm parametrelerin tek noktadan
  yönetimi; kod değişikliği gerektirmeden ayar değiştirme imkânı.
- `install_windows.bat` / `install_raspberry_pi.sh` — kurulum
  otomasyonu, sanal ortam ve bağımlılıkların hazırlanması.

## 4. Test ve Sonuçlar

**Test veri seti:** GMDCSA-24 düşme veri setinden 17 düşme + 20 normal video
(toplam 37 video, subject 4 — heldout set olarak ayrılmıştır).

**BlazePose (kural tabanlı):**
Accuracy %64,9 — Precision %57,7 — Recall %88,2 — F1 %69,8 — ~22 FPS.

**Hibrit sistem (BlazePose + LSTM):**
`final_test_hybrid.json` çıktısına göre düşme videolarının çok büyük
çoğunluğunda `detected_loose=true`; normal videolarda ise yanlış pozitiflerin
büyük kısmı `WARNING` seviyesinde kalıp `CONFIRMED_FALL` üretmemiştir. Pi 4
üzerinde TFLite/TorchScript ile ~15-20 FPS, gecikme ~0,7-1,5 sn ölçülmüştür.

## 5. Karşılaşılan Zorluklar

- **Veri kıtlığı:** Açık veri setlerindeki düşme örneği azlığı nedeniyle
  augmentation ve sınıf ağırlıkları kullanılmak zorunda kalındı.
- **Yanlış pozitifler:** Özellikle hızlı oturma ve eğilme hareketleri ilk
  sürümde alarm tetikliyordu. Eşik optimizasyonu, voting penceresi ve
  hibrit sistem ile büyük ölçüde azaltıldı.
- **Pi’de performans:** Tam TensorFlow yerine TFLite/TorchScript ve
  MediaPipe’ın Lite modeli (`model_complexity=0`) kullanılarak gerçek-zamanlı
  hız sağlandı.

## 6. Kazanımlar

Bu staj çalışması süresince **bilgisayarla görme (MediaPipe),
zaman serisi derin öğrenme (LSTM/BiLSTM), PyTorch ile model eğitimi ve
serileştirme, gömülü sistemlerde optimizasyon (TFLite, model_complexity
ayarı), eşik tabanlı sistem tasarımı, ensemble karar mekanizmaları ve
sistem entegrasyonu (SMTP, GPIO, systemd servisi)** konularında pratik
deneyim kazanılmıştır. Ayrıca yazılım mühendisliği açısından **modüler
proje yapısı, JSON konfigürasyon yönetimi, kurulum scriptleri ve toplu test
script’leri** ile sürdürülebilir bir kod tabanı oluşturma deneyimi elde
edilmiştir.
