#!/bin/bash
# CNN-LSTM Fall Detection - Raspberry Pi Kurulum
# Pi'de SADECE inference yapacağız - eğitim Colab'da

set -e

echo "============================================"
echo "CNN-LSTM Fall Detection - Raspberry Pi"
echo "============================================"

# Sistem güncellemesi
echo ""
echo "[1/5] Sistem güncelleniyor..."
sudo apt-get update -y
sudo apt-get install -y python3-pip python3-venv python3-dev \
    libatlas-base-dev libhdf5-dev libjpeg-dev libtiff5-dev \
    libpng-dev libavcodec-dev libavformat-dev libswscale-dev \
    libv4l-dev libgtk-3-dev git

# Kamera
echo ""
echo "[2/5] Pi Kamera ayarları..."
if command -v raspi-config &> /dev/null; then
    sudo raspi-config nonint do_camera 0
fi

# Venv
echo ""
echo "[3/5] Python sanal ortam..."
cd "$(dirname "$0")/.."
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip wheel setuptools

# Pi-optimize paketler (TF Lite Runtime, tam TensorFlow değil!)
echo ""
echo "[4/5] Python paketleri (15-20 dakika)..."
pip install numpy
pip install opencv-python
pip install mediapipe==0.10.14
pip install pandas tqdm python-dotenv RPi.GPIO

# TFLite runtime (Raspberry Pi için tam TensorFlow yerine)
echo ""
echo "TFLite runtime kuruluyor (sadece inference için)..."
pip install tflite-runtime || pip install tensorflow  # Fallback

# Systemd servisi
echo ""
echo "[5/5] Otomatik başlatma servisi..."
PROJECT_DIR=$(cd "$(dirname "$0")/.." && pwd)
USER=$(whoami)

sudo tee /etc/systemd/system/fall-detection-lstm.service > /dev/null <<EOF
[Unit]
Description=CNN-LSTM Fall Detection
After=multi-user.target network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$PROJECT_DIR
Environment="PATH=$PROJECT_DIR/venv/bin:/usr/bin:/bin"
ExecStart=$PROJECT_DIR/venv/bin/python $PROJECT_DIR/src/main.py --tflite
Restart=on-failure
RestartSec=10
StandardOutput=append:$PROJECT_DIR/logs/service.log
StandardError=append:$PROJECT_DIR/logs/service.log

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload

mkdir -p logs recordings models data/falls data/normal data/processed

echo ""
echo "============================================"
echo "✅ KURULUM TAMAMLANDI"
echo "============================================"
echo ""
echo "ÖNEMLI: Modeli Colab'da eğitin ve models/ klasörüne kopyalayın:"
echo "  models/best_model.tflite"
echo "  models/scaler.pkl"
echo ""
echo "Kullanım:"
echo "  source venv/bin/activate"
echo "  cd src && python main.py --tflite"
echo ""
echo "Otomatik başlatma:"
echo "  sudo systemctl enable fall-detection-lstm"
echo "  sudo systemctl start fall-detection-lstm"
echo "  tail -f logs/service.log"
