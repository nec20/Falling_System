# Yaşlı Düşme Algılama Sistemi - MediaPipe BlazePose

Raspberry Pi 4 (8GB) ve Pi Camera ile çalışan, gerçek-zamanlı yaşlı düşme algılama sistemi.

## Özellikler

- **Gerçek-zamanlı**: 20-25 FPS Raspberry Pi 4'te
- **Hafif**: Sadece CPU, GPU gerekmez
- **Çoklu sinyal**: Açı + Yükseklik + Hız + Zamansal oylama
- **Uyarı**: Email, buzzer, ekran görüntüsü
- **Kolay özelleştirme**: `config.json` ile tüm ayarlar

## Proje Yapısı

```
blazepose_project/
├── config.json                # Tüm ayarlar
├── requirements.txt           # Python bağımlılıkları
├── README.md
├── src/
│   ├── main.py               # Ana program
│   ├── pose_detector.py      # MediaPipe wrapper
│   ├── angle_calculator.py   # Açı hesaplama
│   ├── fall_detector.py      # Düşme algılama mantığı
│   ├── alert_system.py       # Email/Buzzer uyarı
│   ├── test_camera.py        # Kamera testi
│   ├── test_video.py         # Video toplu test
│   └── tune_thresholds.py    # Eşik optimizasyonu
├── scripts/
│   ├── install_raspberry_pi.sh
│   └── install_windows.bat
├── data/
│   ├── falls/                # Test düşme videoları
│   └── normal/               # Test normal videoları
├── logs/                     # Log dosyaları
└── recordings/               # Düşme anı görüntüleri
```

## Hızlı Kurulum

### Windows

```bat
cd blazepose_project\scripts
install_windows.bat
```

### Raspberry Pi 4 / Linux

```bash
cd blazepose_project/scripts
chmod +x install_raspberry_pi.sh
bash install_raspberry_pi.sh
```

### Manuel Kurulum

```bash
python -m venv venv
source venv/bin/activate          # Linux/Mac
# veya: venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

## Kullanım

### 1. Kamera Testi

İlk önce kameranın çalıştığını ve MediaPipe'in landmark çıkarabildiğini doğrulayın:

```bash
cd src
python test_camera.py
```

Tuşlar:
- `q` - Çıkış
- `s` - Screenshot

### 2. Ana Program (Canlı Kamera)

```bash
cd src
python main.py
```

Tuşlar:
- `q` - Çıkış
- `r` - Detector reset
- `s` - Manuel screenshot

### 3. Video Dosyası Üzerinde Test

```bash
cd src
python main.py --video ../data/falls/test1.mp4
```

### 4. Toplu Performans Testi

`data/falls/` ve `data/normal/` klasörlerine video koyup:

```bash
cd src
python test_video.py --falls ../data/falls --normal ../data/normal
```

Çıktı: Accuracy, Precision, Recall, F1, Confusion Matrix

### 5. Eşik Optimizasyonu

Test verileriniz varsa, en iyi parametreleri otomatik bulun:

```bash
cd src
python tune_thresholds.py --falls ../data/falls --normal ../data/normal
```

Bu, `config.json`'daki şu parametreleri optimize eder:
- `shoulder_angle_threshold`
- `height_threshold`
- `vertical_velocity_threshold`
- `consecutive_fall_frames`

## Konfigürasyon

`config.json` dosyasını düzenleyerek tüm davranışı özelleştirebilirsiniz:

```json
{
    "fall_detection": {
        "shoulder_angle_threshold": 45,    // Gövde-dikey açı eşiği
        "height_threshold": 0.5,           // Baş yükseklik eşiği (0=üst, 1=zemin)
        "vertical_velocity_threshold": 0.15, // Hız eşiği (düşüş için)
        "consecutive_fall_frames": 5,      // Kaç frame şüpheli olmalı
        "fall_buffer_size": 30,            // Geçmiş frame buffer'ı
        "alert_cooldown_seconds": 60       // Alarmlar arası min süre
    }
}
```

### Email Uyarısı Aktif Etme

```json
{
    "alert": {
        "enable_email": true,
        "sender_email": "your_email@gmail.com",
        "sender_password": "your_app_password",  // Gmail App Password
        "recipient_emails": ["caregiver@email.com"]
    }
}
```

**Gmail App Password Oluşturma:**
1. Google hesabınıza giriş
2. https://myaccount.google.com/apppasswords
3. "Mail" + "Other" seçin → şifre oluştur
4. Bu şifreyi `sender_password` alanına yapıştırın

### Buzzer (Raspberry Pi)

Buzzer'ı GPIO 17 pin'e bağlayın:

```json
{
    "alert": {
        "enable_buzzer": true,
        "buzzer_pin": 17
    }
}
```

## Algılama Mantığı

Sistem 4 sinyali birleştirir:

### 1. Postür Analizi (Statik)
- **Gövde dikeylik açısı**: 0° = dik, 90° = yatay
- **Baş yüksekliği**: Y koordinatı (0=üst, 1=zemin)
- **En-boy oranı**: Bounding box geniş ise yatık
- **Vücut oranı**: Omuz-kalça/omuz-ayak mesafe oranı

### 2. Hız Analizi (Dinamik)
- Frame'ler arası baş Y-velocity
- Hızlı aşağı hareket = düşüş

### 3. Zamansal Oylama
- 5 ardışık frame'de düşme şüphesi gerekli
- Tek frame yanlış pozitif önlenir

### 4. Yatış Doğrulaması
- 10 frame boyunca yatay = LYING state
- Kişi düşmüş ve yerde kalmış

### State Machine

```
UNKNOWN → NORMAL → SUSPICIOUS → FALL → LYING
                ↑                  ↓
                └──────────────────┘
```

## Sistem Gereksinimleri

### Minimum
- Raspberry Pi 4 Model B (4GB RAM yeterli, 8GB önerilir)
- Pi Camera v2 veya USB webcam
- 16GB+ MicroSD
- Python 3.9+

### Önerilen
- Raspberry Pi 4 Model B 8GB
- Pi Camera v2 (8MP, 30fps)
- 64GB MicroSD (Class 10)
- 5V 3A güç adaptörü
- Soğutucu / fan

## Beklenen Performans

| Metrik | Beklenen Değer |
|--------|----------------|
| FPS | 20-25 (Pi 4) |
| Doğruluk | %85-90 |
| Tepki süresi | 150-300ms |
| Yanlış pozitif | %10-15 |
| RAM kullanımı | ~300 MB |
| CPU kullanımı | %30-40 |

## Otomatik Başlatma (Raspberry Pi)

Kurulum scripti `systemd` servisini hazırlar:

```bash
# Aktif et (boot'ta otomatik başlasın)
sudo systemctl enable fall-detection

# Hemen başlat
sudo systemctl start fall-detection

# Durum kontrol
sudo systemctl status fall-detection

# Logları izle
tail -f logs/service.log

# Durdur
sudo systemctl stop fall-detection
```

## Sorun Giderme

### "No module named 'mediapipe'"
```bash
source venv/bin/activate  # Sanal ortamı aktif et
pip install -r requirements.txt
```

### Kamera açılmıyor
```bash
# Linux'ta izinler:
sudo usermod -aG video $USER
# Sonra çıkış yap-giriş yap

# Pi Camera modülünü etkinleştir:
sudo raspi-config
# Interface Options → Camera → Enable
```

### Düşük FPS (10'dan az)
- `config.json`'da `model_complexity: 0` yapın (Lite model)
- Çözünürlüğü düşürün: `width: 320, height: 240`
- Raspberry Pi'yi soğutun (throttling olabilir)

### Çok Yanlış Pozitif (Hızlı Oturma vb.)
- `consecutive_fall_frames`'i artırın (5 → 8)
- `shoulder_angle_threshold`'u artırın (45 → 55)
- Eşik optimizasyon scripti çalıştırın

### Düşmeleri Kaçırıyor
- `consecutive_fall_frames`'i azaltın (5 → 3)
- `shoulder_angle_threshold`'u azaltın (45 → 40)
- `vertical_velocity_threshold`'u azaltın (0.15 → 0.10)

## Sonraki Adımlar

Bu BlazePose projesi MVP'dir. Doğruluk artırmak için:

1. **Test verileri toplayın**: 100+ düşme + 100+ normal video
2. **Eşik optimizasyonu**: `tune_thresholds.py` çalıştırın
3. **CNN-LSTM ekleyin**: Hibrit yaklaşım %95+ doğruluk için
4. **Cloud kayıt**: Düşme anlarını uzak sunucuya gönderin

## Lisans

MIT License - Eğitim ve araştırma için ücretsiz kullanılabilir.

## Veri Setleri (Test İçin)

- [GMDCSA-24](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos) - Hafif, Pi-uyumlu
- [FallVision](https://pmc.ncbi.nlm.nih.gov/articles/PMC11950752/) - 2025, en güncel
- [SisFall](https://pmc.ncbi.nlm.nih.gov/articles/PMC5298771/) - Sensör + video
- [UP-Fall](https://sites.google.com/up.edu.mx/har-up/) - Çok-modlu, büyük (850GB)

## Kaynak Çalışmalar

- [MediaPipe BlazePose Architecture](https://developers.google.com/mediapipe/solutions/vision/pose_estimation)
- [Pose-Based Fall Detection System](https://arxiv.org/html/2503.19)
