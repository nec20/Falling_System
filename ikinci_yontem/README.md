# Yaşlı Düşme Algılama - CNN-LSTM Yöntemi

Raspberry Pi 4 (8GB) için derin öğrenme tabanlı düşme algılama sistemi.

**Mantık:** MediaPipe BlazePose 33 landmark çıkarır → 20-frame sequence buffer → LSTM model → düşme olasılığı.

İlk yöntem (`blazepose_project/`) sadece açı eşikleri kullanırken, bu yöntem zamansal hareket paternlerini öğrenir.

## Genel Akış

```
1. data_preparation.py  → videolar → X.npy, y.npy (Yerel)
2. train.py            → LSTM eğitimi (Colab'da, GPU ile)
3. inference.py        → Eğitilmiş model ile tahmin (Pi'de)
4. main.py            → Real-time kamera/video
```

## Proje Yapısı

```
ikinci_yontem/
├── README.md
├── config.json
├── requirements.txt
├── src/
│   ├── pose_detector.py        # MediaPipe wrapper
│   ├── data_preparation.py     # Video → .npy sequence
│   ├── model.py                # LSTM + CNN-LSTM mimari
│   ├── train.py                # Eğitim (yerel/Colab)
│   ├── inference.py            # Eğitilmiş model ile tahmin
│   ├── alert_system.py         # Email/buzzer
│   ├── main.py                 # Ana program
│   ├── test_camera.py          # Kamera + model yükleme testi
│   └── test_video.py           # Dataset üzerinde toplu test
├── notebooks/
│   ├── train_lstm_colab.ipynb  # Google Colab notebook
│   └── colab_train.py          # Notebook template
├── scripts/
│   ├── install_windows.bat
│   ├── install_raspberry_pi.sh
│   └── copy_dataset_from_blazepose.py
├── data/
│   ├── falls/                  # Düşme videoları (eğitim için)
│   ├── normal/                 # Normal aktivite videoları
│   └── processed/              # X.npy, y.npy
├── models/                     # Eğitilmiş modeller (.h5, .tflite, scaler.pkl)
├── logs/
└── recordings/
```

## Kurulum

### Windows

```bat
cd ikinci_yontem\scripts
install_windows.bat
```

### Raspberry Pi 4

```bash
cd ikinci_yontem/scripts
chmod +x install_raspberry_pi.sh
bash install_raspberry_pi.sh
```

### Manuel Kurulum

```bash
# Python 3.12 önerilen (MediaPipe 3.13'ü desteklemiyor)
py -3.12 -m venv venv
source venv/bin/activate     # Linux
# veya: venv\Scripts\activate (Windows)

pip install -r requirements.txt
```

## Adım Adım Kullanım

### 1️⃣ Veri Toplama

`data/falls/` ve `data/normal/` klasörlerine video koyun. İki kaynak:

**a) blazepose_project'ten kopyala:**
```bash
cd scripts
python copy_dataset_from_blazepose.py
```

**b) GMDCSA-24 indir:**
```bash
git clone --depth 1 https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos.git _tmp
# Subject */Fall/*.mp4 → data/falls/
# Subject */ADL/*.mp4  → data/normal/
```

### 2️⃣ Veri Hazırlama (Yerel)

Videolardan landmark sequence'lerini çıkarır:

```bash
cd src
python data_preparation.py
```

Çıktı: `data/processed/X.npy` ve `data/processed/y.npy`

Bu işlem ~10-15 dakika sürer (CPU'da). MediaPipe her video için landmark çıkarır.

### 3️⃣ Eğitim

**Seçenek A: Yerel makine (GPU yoksa yavaş)**
```bash
cd src
python train.py
```

**Seçenek B: Google Colab (GPU'lu, önerilen) ⭐**

1. `data/processed/X.npy`, `y.npy`'yi Google Drive'a yükleyin: `MyDrive/fall_detection/processed/`
2. `notebooks/train_lstm_colab.ipynb`'yi Colab'a yükleyin
3. Runtime → Change runtime type → GPU
4. Tüm hücreleri çalıştırın
5. Eğitim 5-15 dakika sürer
6. `MyDrive/fall_detection/models/`'tan indirin:
   - `best_model.h5` (yerel inference için)
   - `best_model.tflite` (Raspberry Pi için)
   - `scaler.pkl` (zorunlu)

İndirilen dosyaları `ikinci_yontem/models/` klasörüne koyun.

### 4️⃣ Test

```bash
# Kamera ve model yükleme kontrolü
cd src
python test_camera.py

# Tek video testi
python main.py --video ../data/falls/sample.mp4

# Tüm dataset üzerinde toplu performans
python test_video.py
```

### 5️⃣ Ana Program

**Yerel/Laptop:**
```bash
cd src
python main.py
```

**Raspberry Pi (TFLite):**
```bash
cd src
python main.py --tflite
```

**Tuşlar (canlı kamera):**
- `q` - Çık
- `r` - Detector reset (buffer'ı sıfırla)
- `s` - Manuel screenshot

## Konfigürasyon (config.json)

```json
{
    "data": {
        "sequence_length": 20,    // LSTM input frame sayısı (~0.67s @ 30fps)
        "stride": 5,              // Sliding window step (eğitimde)
        "use_landmarks_indices": [0, 11, 12, ..., 28],  // 13 landmark
        "feature_per_landmark": 4   // x, y, z, visibility
    },
    "model": {
        "architecture": "lstm",   // veya "cnn-lstm"
        "lstm_units_1": 128,
        "lstm_units_2": 64,
        "dropout": 0.3
    },
    "training": {
        "batch_size": 32,
        "epochs": 50,
        "learning_rate": 0.001
    },
    "inference": {
        "confidence_threshold": 0.7,  // LSTM olasılık eşiği
        "vote_window": 3,              // Voting penceresi
        "vote_threshold": 0.6          // Voting'de fall oranı
    }
}
```

## Mimari Detayları

### Feature Vektör
```
Her frame:  13 landmark × 4 değer (x, y, z, visibility) = 52 değer
Sequence:   20 frame × 52 değer = (20, 52) input matris
```

### LSTM Mimarisi

```
Input (20, 52)
  ↓
LSTM(128, return_sequences=True) → BN → Dropout(0.3)
  ↓
LSTM(64, return_sequences=False) → BN → Dropout(0.3)
  ↓
Dense(32, ReLU) → Dropout(0.3)
  ↓
Dense(1, Sigmoid)
  ↓
Fall Probability (0-1)
```

~150K parametre, ~2-3 MB model boyutu (H5), ~1 MB TFLite.

### Voting Mekanizması

Tek bir frame'in LSTM çıktısı yerine son 3 tahminin oylaması:

```
Frame n-2: prob=0.65 → fall_frame=False (threshold=0.7)
Frame n-1: prob=0.85 → fall_frame=True
Frame n:   prob=0.92 → fall_frame=True
─────────────────────────────────────
Vote ratio: 2/3 = 0.67 > 0.6 → FALL!
```

Bu yaklaşım anlık titremeleri filtreler.

## Beklenen Performans

| Metrik | Hedef | Açıklama |
|--------|-------|----------|
| Test Accuracy | %90+ | Yeterli veri ile |
| Precision | %92+ | Yanlış pozitif düşük |
| Recall | %90+ | Düşmeleri kaçırmaz |
| Yanlış Alarm | %3-5 | BlazePose'a kıyasla 3x daha az |
| Latency | 0.7-1.5s | Buffer dolma süresi |
| FPS (Pi 4) | 15-20 | TFLite ile |
| Model boyutu | ~1 MB | TFLite quantized |

## Karşılaştırma: BlazePose vs CNN-LSTM

| Kriter | BlazePose (`blazepose_project/`) | CNN-LSTM (bu proje) |
|--------|----------------------------------|----------------------|
| Algoritma | Açı eşikleri | LSTM (zamansal) |
| Eğitim gerekli | Hayır | Evet (Colab'da 5-15 dk) |
| Doğruluk | %80-90 | %90-95 |
| Yanlış pozitif | %10-15 | %3-5 |
| Tepki süresi | 100-300ms | 700-1500ms |
| Pi 4 FPS | 20-25 | 15-20 |
| Model boyutu | 0 (kuralcı) | ~1 MB |

## Sorun Giderme

### Eğitim için yeterli veri yok
LSTM'in iyi öğrenmesi için **en az 50 fall + 50 normal video** gerekir. Daha az veri varsa:
- `epochs`'u azaltın (overfit önler)
- `dropout`'u arttırın (0.3 → 0.5)
- Data augmentation ekleyin

### Modelin doğruluğu düşük
1. Daha çok veri toplayın (özellikle çeşitlilik: farklı yaş, farklı düşme şekli)
2. `sequence_length`'i değiştirin (20 → 30)
3. `cnn-lstm` mimarisini deneyin: `config.json`'da `"architecture": "cnn-lstm"`
4. Class weights kullanın (train.py'da otomatik)

### Raspberry Pi'de yavaş
- TFLite kullanın: `python main.py --tflite`
- `model_complexity: 0` yapın (config.json - MediaPipe Lite)
- Kamera çözünürlüğünü düşürün (640x480 → 320x240)

### "No module named 'tensorflow'" (Pi'de)
Pi'de tam TensorFlow yerine tflite-runtime kullanın:
```bash
pip install tflite-runtime
# main.py --tflite ile çalıştırın
```

## Lisans

MIT - Eğitim ve araştırma için ücretsiz.

## Kaynaklar

- [GMDCSA-24 Dataset](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos)
- [MediaPipe BlazePose](https://developers.google.com/mediapipe/solutions/vision/pose_estimation)
- [TensorFlow Lite](https://www.tensorflow.org/lite)
- [Google Colab](https://colab.research.google.com)
