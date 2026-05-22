@echo off
REM CNN-LSTM Yasli Dusme Algilama - Windows Kurulum

echo ============================================
echo CNN-LSTM Fall Detection - Windows Kurulum
echo ============================================

REM Python 3.12 kontrol
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo HATA: Python 3.12 kurulu degil!
    echo MediaPipe icin Python 3.9-3.12 gerekli
    echo https://www.python.org/downloads/release/python-3120/
    pause
    exit /b 1
)

cd /d "%~dp0\.."

echo.
echo [1/2] Sanal ortam (Python 3.12) olusturuluyor...
py -3.12 -m venv venv
call venv\Scripts\activate.bat

echo.
echo [2/2] Paketler yukleniyor (5-10 dakika)...
python -m pip install --upgrade pip
pip install opencv-python "mediapipe==0.10.14" numpy pandas tensorflow scikit-learn matplotlib seaborn tqdm python-dotenv

REM Klasorler
if not exist logs mkdir logs
if not exist recordings mkdir recordings
if not exist models mkdir models
if not exist data\falls mkdir data\falls
if not exist data\normal mkdir data\normal
if not exist data\processed mkdir data\processed

echo.
echo ============================================
echo KURULUM TAMAMLANDI
echo ============================================
echo.
echo Pipeline:
echo   1. Veri hazirla:    cd src ^&^& python data_preparation.py
echo   2. Modeli egit:     python train.py
echo                       (veya Colab'da train_lstm_colab.ipynb)
echo   3. Kamera testi:    python test_camera.py
echo   4. Ana program:     python main.py
echo.
pause
