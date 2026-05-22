#!/bin/bash
# Raspberry Pi 4 8GB için Otomatik Kurulum Scripti
# Kullanım: bash install_raspberry_pi.sh

set -e  # Hata durumunda dur

echo "============================================"
echo "Yaşlı Düşme Algılama - Raspberry Pi Kurulum"
echo "============================================"

# 1. Sistem güncellemesi
echo ""
echo "[1/6] Sistem güncelleniyor..."
sudo apt-get update -y
sudo apt-get upgrade -y

# 2. Sistem bağımlılıkları
echo ""
echo "[2/6] Sistem paketleri yükleniyor..."
sudo apt-get install -y \
    python3-pip \
    python3-venv \
    python3-dev \
    libatlas-base-dev \
    libhdf5-dev \
    libhdf5-serial-dev \
    libjasper-dev \
    libqtgui4 \
    libqt4-test \
    libjpeg-dev \
    libtiff5-dev \
    libpng-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libgtk-3-dev \
    libcanberra-gtk* \
    gfortran \
    git

# 3. Kamera modülünü aktif et
echo ""
echo "[3/6] Pi Kamera ayarları kontrol ediliyor..."
if command -v raspi-config &> /dev/null; then
    sudo raspi-config nonint do_camera 0
    echo "✅ Kamera aktif edildi"
else
    echo "⚠️ raspi-config bulunamadı, manuel olarak kontrol edin"
fi

# 4. Python venv oluştur
echo ""
echo "[4/6] Python sanal ortam oluşturuluyor..."
cd "$(dirname "$0")/.."
python3 -m venv venv
source venv/bin/activate

# 5. Python paketleri (Raspberry Pi optimize edilmiş)
echo ""
echo "[5/6] Python paketleri yükleniyor (10-15 dakika sürebilir)..."
pip install --upgrade pip setuptools wheel

# Raspberry Pi için optimize edilmiş paketler
pip install numpy==1.24.3
pip install opencv-python==4.8.1.78
pip install mediapipe==0.10.9
pip install pandas==2.0.3
pip install python-dotenv==1.0.0

# GPIO (Pi-only)
pip install RPi.GPIO

# 6. Systemd servis kurulumu (otomatik başlatma)
echo ""
echo "[6/6] Otomatik başlatma servisi kurulumu..."
PROJECT_DIR=$(cd "$(dirname "$0")/.." && pwd)
USER=$(whoami)

sudo tee /etc/systemd/system/fall-detection.service > /dev/null <<EOF
[Unit]
Description=Yasli Dusme Algilama Sistemi
After=multi-user.target network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$PROJECT_DIR
Environment="PATH=$PROJECT_DIR/venv/bin:/usr/bin:/bin"
ExecStart=$PROJECT_DIR/venv/bin/python $PROJECT_DIR/src/main.py
Restart=on-failure
RestartSec=10
StandardOutput=append:$PROJECT_DIR/logs/service.log
StandardError=append:$PROJECT_DIR/logs/service.log

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
echo "✅ Servis dosyası oluşturuldu"

# Logs klasörü
mkdir -p logs recordings data/falls data/normal

echo ""
echo "============================================"
echo "✅ KURULUM TAMAMLANDI"
echo "============================================"
echo ""
echo "Kullanım:"
echo "  Sanal ortamı aktif et:  source venv/bin/activate"
echo "  Kamerayı test et:       cd src && python test_camera.py"
echo "  Ana programı çalıştır:  cd src && python main.py"
echo ""
echo "Otomatik başlatma:"
echo "  Aktif et:    sudo systemctl enable fall-detection"
echo "  Başlat:      sudo systemctl start fall-detection"
echo "  Durum:       sudo systemctl status fall-detection"
echo "  Logları gör: tail -f logs/service.log"
echo ""
echo "Konfigürasyon: config.json dosyasını düzenleyin"
