"""
Uyarı Sistemi - CNN-LSTM Versiyonu
Email, buzzer ve ekran görüntüsü kayıt mekanizması.
"""

import os
import time
import logging
import threading
import smtplib
import ssl
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from typing import Dict, Optional

import cv2
import numpy as np


logger = logging.getLogger(__name__)


class AlertSystem:
    """Düşme tespit edildiğinde uyarı gönderir."""

    def __init__(self, config: Dict):
        self.config = config
        self.enable_email = config.get("enable_email", False)
        self.enable_buzzer = config.get("enable_buzzer", False)
        self.enable_recording = config.get("enable_recording", True)

        self.cooldown_seconds = config.get("alert_cooldown_seconds", 60)
        self.last_alert_time = 0

        self.gpio = None
        self.buzzer_pin = config.get("buzzer_pin", 17)
        if self.enable_buzzer:
            self._setup_buzzer()

    def _setup_buzzer(self):
        """Raspberry Pi GPIO setup."""
        try:
            import RPi.GPIO as GPIO
            self.gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.buzzer_pin, GPIO.OUT)
            GPIO.output(self.buzzer_pin, GPIO.LOW)
            logger.info(f"Buzzer GPIO {self.buzzer_pin} hazır")
        except ImportError:
            logger.warning("RPi.GPIO yok - buzzer devre dışı")
            self.enable_buzzer = False

    def _can_alert(self) -> bool:
        return (time.time() - self.last_alert_time) >= self.cooldown_seconds

    def sound_buzzer(self, duration: float = 2.0, pulses: int = 3):
        if not self.enable_buzzer or self.gpio is None:
            logger.info("[SIMÜLE] Buzzer!")
            return

        def _buzz():
            try:
                pulse_dur = duration / (pulses * 2)
                for _ in range(pulses):
                    self.gpio.output(self.buzzer_pin, self.gpio.HIGH)
                    time.sleep(pulse_dur)
                    self.gpio.output(self.buzzer_pin, self.gpio.LOW)
                    time.sleep(pulse_dur)
            except Exception as e:
                logger.error(f"Buzzer hatası: {e}")

        threading.Thread(target=_buzz, daemon=True).start()

    def send_email(self, subject: str, body: str,
                    screenshot_path: Optional[str] = None):
        if not self.enable_email:
            logger.info(f"[SIMÜLE] Email: {subject}")
            return

        def _send():
            try:
                msg = MIMEMultipart()
                msg["From"] = self.config["sender_email"]
                msg["To"] = ", ".join(self.config["recipient_emails"])
                msg["Subject"] = subject
                msg.attach(MIMEText(body, "plain", "utf-8"))

                if screenshot_path and os.path.exists(screenshot_path):
                    with open(screenshot_path, "rb") as f:
                        img = MIMEImage(f.read())
                        img.add_header("Content-Disposition", "attachment",
                                        filename=os.path.basename(screenshot_path))
                        msg.attach(img)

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
                logger.error(f"❌ Email hatası: {e}")

        threading.Thread(target=_send, daemon=True).start()

    def save_screenshot(self, frame: np.ndarray, folder: str = "recordings") -> str:
        os.makedirs(folder, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(folder, f"fall_lstm_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        logger.info(f"Ekran görüntüsü: {filename}")
        return filename

    def trigger_alert(self, frame: np.ndarray, probability: float,
                       debug_info: Dict) -> bool:
        """Düşme algılandığında çağrılır."""
        if not self._can_alert():
            return False

        self.last_alert_time = time.time()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        logger.warning(f"⚠️ DÜŞME (LSTM)! Olasılık: {probability:.2%}")

        screenshot_path = None
        if self.enable_recording:
            try:
                screenshot_path = self.save_screenshot(frame)
            except Exception as e:
                logger.error(f"Screenshot hatası: {e}")

        self.sound_buzzer(duration=3.0, pulses=5)

        subject = f"🚨 DÜŞME ALARMI (LSTM) - {timestamp}"
        body = (
            f"CNN-LSTM tabanlı sistem düşme tespit etti.\n\n"
            f"Zaman: {timestamp}\n"
            f"Olasılık: {probability:.2%}\n"
            f"Vote oranı: {debug_info.get('vote_ratio', 0):.2%}\n\n"
            f"Lütfen kontrol ediniz!"
        )
        self.send_email(subject, body, screenshot_path)
        return True

    def cleanup(self):
        if self.gpio is not None:
            try:
                self.gpio.cleanup()
            except Exception:
                pass
