"""
Uyarı Sistemi
Düşme tespit edildiğinde email, buzzer ve video kayıt tetikler.
"""

import smtplib
import ssl
import os
import time
import logging
import threading
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from typing import Dict, List, Optional

import cv2
import numpy as np


logger = logging.getLogger(__name__)


class AlertSystem:
    """Düşme tespit edildiğinde uyarı gönderir."""

    def __init__(self, config: Dict):
        """
        Args:
            config: config.json'dan gelen alert bölümü
        """
        self.config = config
        self.enable_email = config.get("enable_email", False)
        self.enable_buzzer = config.get("enable_buzzer", False)
        self.enable_recording = config.get("enable_recording", True)

        self.cooldown_seconds = config.get("alert_cooldown_seconds", 60)
        self.last_alert_time = 0

        # Buzzer GPIO setup (Raspberry Pi)
        self.gpio = None
        if self.enable_buzzer:
            self._setup_buzzer()

    def _setup_buzzer(self):
        """Raspberry Pi GPIO buzzer'ı hazırla."""
        try:
            import RPi.GPIO as GPIO
            self.gpio = GPIO
            self.buzzer_pin = self.config.get("buzzer_pin", 17)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.buzzer_pin, GPIO.OUT)
            GPIO.output(self.buzzer_pin, GPIO.LOW)
            logger.info(f"Buzzer GPIO {self.buzzer_pin} hazır")
        except ImportError:
            logger.warning("RPi.GPIO bulunamadı (Pi'de değilsiniz?). Buzzer devre dışı.")
            self.enable_buzzer = False
        except Exception as e:
            logger.error(f"Buzzer kurulumu başarısız: {e}")
            self.enable_buzzer = False

    def _can_alert(self) -> bool:
        """Cooldown süresi geçti mi?"""
        return (time.time() - self.last_alert_time) >= self.cooldown_seconds

    def sound_buzzer(self, duration: float = 2.0, pulses: int = 3):
        """Buzzer'ı titret."""
        if not self.enable_buzzer or self.gpio is None:
            logger.info("[SIMÜLE] Buzzer çalıyor!")
            return

        def _buzz():
            try:
                pulse_duration = duration / (pulses * 2)
                for _ in range(pulses):
                    self.gpio.output(self.buzzer_pin, self.gpio.HIGH)
                    time.sleep(pulse_duration)
                    self.gpio.output(self.buzzer_pin, self.gpio.LOW)
                    time.sleep(pulse_duration)
            except Exception as e:
                logger.error(f"Buzzer hatası: {e}")

        # Thread'de çalıştır (ana akışı bloklamayı önle)
        threading.Thread(target=_buzz, daemon=True).start()

    def send_email(self,
                    subject: str,
                    body: str,
                    screenshot_path: Optional[str] = None):
        """Düşme uyarısı email gönder."""
        if not self.enable_email:
            logger.info("[SIMÜLE] Email gönderildi: " + subject)
            return

        def _send():
            try:
                msg = MIMEMultipart()
                msg['From'] = self.config["sender_email"]
                msg['To'] = ", ".join(self.config["recipient_emails"])
                msg['Subject'] = subject

                msg.attach(MIMEText(body, 'plain', 'utf-8'))

                # Ekran görüntüsü ekle
                if screenshot_path and os.path.exists(screenshot_path):
                    with open(screenshot_path, 'rb') as f:
                        img = MIMEImage(f.read())
                        img.add_header('Content-Disposition', 'attachment',
                                       filename=os.path.basename(screenshot_path))
                        msg.attach(img)

                # SMTP
                context = ssl.create_default_context()
                with smtplib.SMTP_SSL(
                    self.config["smtp_server"],
                    self.config["smtp_port"],
                    context=context
                ) as server:
                    server.login(
                        self.config["sender_email"],
                        self.config["sender_password"]
                    )
                    server.send_message(msg)

                logger.info("✅ Email gönderildi")

            except Exception as e:
                logger.error(f"❌ Email gönderimi başarısız: {e}")

        threading.Thread(target=_send, daemon=True).start()

    def save_screenshot(self,
                         frame: np.ndarray,
                         folder: str = "recordings") -> str:
        """Düşme anının ekran görüntüsünü kaydet."""
        os.makedirs(folder, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(folder, f"fall_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        logger.info(f"Ekran görüntüsü kaydedildi: {filename}")
        return filename

    def trigger_alert(self,
                       frame: np.ndarray,
                       confidence: float,
                       debug_info: Dict) -> bool:
        """
        Düşme algılandığında çağrılır. Tüm uyarıları tetikler.

        Args:
            frame: Düşme anının frame'i
            confidence: Algılama güven değeri (0-1)
            debug_info: Debug bilgileri

        Returns:
            Alarm tetiklendi mi?
        """
        if not self._can_alert():
            logger.debug("Cooldown aktif, uyarı atlandı")
            return False

        self.last_alert_time = time.time()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        logger.warning(f"⚠️ DÜŞME ALGILANDI! Güven: {confidence:.2%}")

        # 1. Ekran görüntüsü kaydet
        screenshot_path = None
        if self.enable_recording:
            try:
                screenshot_path = self.save_screenshot(frame)
            except Exception as e:
                logger.error(f"Ekran görüntüsü hatası: {e}")

        # 2. Buzzer
        self.sound_buzzer(duration=3.0, pulses=5)

        # 3. Email
        subject = f"🚨 DÜŞME ALARMI - {timestamp}"
        body = (
            f"Yaşlı düşme algılama sistemi bir düşme tespit etti.\n\n"
            f"Zaman: {timestamp}\n"
            f"Güven Skoru: {confidence:.2%}\n\n"
            f"Detaylar:\n"
            f"  - Gövde Açısı: {debug_info.get('torso_angle', 0):.1f}°\n"
            f"  - Baş Yüksekliği: {debug_info.get('head_height', 0):.2f}\n"
            f"  - Vücut Oranı: {debug_info.get('body_ratio', 0):.2f}\n"
            f"  - Düşme Hızı: {debug_info.get('velocity', 0):.2f}\n\n"
            f"Lütfen kontrol ediniz!"
        )
        self.send_email(subject, body, screenshot_path)

        return True

    def cleanup(self):
        """Kaynakları temizle."""
        if self.gpio is not None:
            try:
                self.gpio.cleanup()
                logger.info("GPIO temizlendi")
            except Exception:
                pass
