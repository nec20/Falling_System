@echo off
REM Windows için Otomatik Kurulum Scripti
REM Kullanım: install_windows.bat

echo ============================================
echo Yasli Dusme Algilama - Windows Kurulum
echo ============================================

echo.
echo [1/3] Python kontrol ediliyor...
python --version >nul 2>&1
if errorlevel 1 (
    echo HATA: Python kurulu degil!
    echo Lutfen Python 3.9+ kurun: https://www.python.org/downloads/
    pause
    exit /b 1
)

cd /d "%~dp0\.."

echo.
echo [2/3] Sanal ortam olusturuluyor...
python -m venv venv
call venv\Scripts\activate.bat

echo.
echo [3/3] Python paketleri yukleniyor...
python -m pip install --upgrade pip
pip install opencv-python==4.8.1.78
pip install mediapipe==0.10.9
pip install numpy==1.24.3
pip install pandas==2.0.3
pip install matplotlib==3.7.2
pip install scikit-learn==1.3.0
pip install python-dotenv==1.0.0

REM Klasorler
if not exist logs mkdir logs
if not exist recordings mkdir recordings
if not exist data\falls mkdir data\falls
if not exist data\normal mkdir data\normal

echo.
echo ============================================
echo KURULUM TAMAMLANDI
echo ============================================
echo.
echo Kullanim:
echo   Sanal ortami aktif et:  venv\Scripts\activate
echo   Kamerayi test et:       cd src ^& python test_camera.py
echo   Ana programi calistir:  cd src ^& python main.py
echo.
pause
