"""
Düşme Algılama Mantığı v2
Açı analizi + zamansal oylama + ONAY PENCERESİ + GÖRÜNÜRLÜK FİLTRESİ + BÖLGE KONTROLÜ

State machine:
  UNKNOWN → NORMAL → SUSPICIOUS → FALL → LYING → CONFIRMED_FALL (alarm)
                                        ↓ 8 sn içinde kalkarsa
                                        → NORMAL (alarm yok)
"""

import time
import numpy as np
from collections import deque
from typing import Dict, Optional, Tuple, List
from enum import Enum

from angle_calculator import AngleCalculator


class FallState(Enum):
    """Düşme algılama durumları."""
    UNKNOWN = "UNKNOWN"               # Pose yok
    INVALID = "INVALID"                # Pose var ama landmark eksik
    NORMAL = "NORMAL"                  # Normal duruş
    SUSPICIOUS = "SUSPICIOUS"           # Ani hareket şüphesi
    FALL = "FALL"                      # Yatay tespit edildi
    LYING = "LYING"                    # Yerde yatış (kalıcı)
    SAFE_REGION = "SAFE_REGION"        # Yatay ama yatak/sandalyede
    CONFIRMED_FALL = "CONFIRMED_FALL"  # X saniyedir yatay → ALARM


class FallDetector:
    """
    Çok-aşamalı düşme algılayıcı v2.

    Yeni özellikler:
    - Landmark görünürlük filtresi (ankle/knee kontrolü)
    - Onay penceresi (X saniye süreyle yatış gerekli)
    - Yatak/sandalye bölge kontrolü (yatakta yatış = NORMAL)
    """

    def __init__(self, config: Dict):
        # Temel eşikler
        self.shoulder_angle_threshold = config.get("shoulder_angle_threshold", 45)
        self.hip_angle_threshold = config.get("hip_angle_threshold", 60)
        self.height_threshold = config.get("height_threshold", 0.5)
        self.velocity_threshold = config.get("vertical_velocity_threshold", 0.15)
        self.consecutive_fall_frames = config.get("consecutive_fall_frames", 5)
        self.buffer_size = config.get("fall_buffer_size", 30)

        # YENİ: Görünürlük filtresi
        self.min_ankle_visibility = config.get("min_ankle_visibility", 0.3)
        self.min_knee_visibility = config.get("min_knee_visibility", 0.3)
        self.min_hip_visibility = config.get("min_hip_visibility", 0.5)

        # YENİ: Onay penceresi (saniye)
        self.confirmation_seconds = config.get("confirmation_seconds", 8.0)
        self.assumed_fps = config.get("assumed_fps", 30)

        # YENİ: Güvenli bölgeler (yatak, sandalye)
        # Format: [{"name": "yatak1", "x1": 0.1, "y1": 0.6, "x2": 0.5, "y2": 0.9}]
        self.safe_regions = config.get("safe_regions", [])

        # Buffer ve state
        self.feature_buffer = deque(maxlen=self.buffer_size)
        self.previous_features = None
        self.suspicious_frames = 0
        self.current_state = FallState.UNKNOWN

        # Onay penceresi takibi
        self.lying_start_time = None  # LYING durumuna ilk girdiği zaman

        # Sayaçlar
        self.frame_counter = 0
        self.last_fall_frame = -1

        self.calculator = AngleCalculator()

    # -------------------- POSE QUALITY -------------------- #

    def _check_pose_quality(self, features: Dict) -> bool:
        """
        Pose tespit kalitesi yeterli mi?
        Bacaklar görünmüyorsa düşme algılaması güvenilmez (kamera çok yakın).
        """
        ankle_vis = features.get("ankle_visibility", 0.0)
        knee_vis = features.get("knee_visibility", 0.0)
        hip_vis = features.get("hip_visibility", 0.0)

        # En kritik: ayak bilekleri ve dizler
        if ankle_vis < self.min_ankle_visibility:
            return False
        if knee_vis < self.min_knee_visibility:
            return False
        if hip_vis < self.min_hip_visibility:
            return False

        return True

    # -------------------- POSTURE & VELOCITY -------------------- #

    def _check_posture(self, features: Dict) -> Tuple[bool, float]:
        """Anlık postür: kişi yatay mı?"""
        torso_angle = features["torso_vertical_angle"]
        torso_score = torso_angle / 90.0
        head_score = features["head_height"]
        aspect_score = min(features["aspect_ratio"] / 2.0, 1.0)
        body_ratio_score = 1.0 - min(features["body_ratio"] * 2, 1.0)

        confidence = (
            torso_score * 0.40 +
            head_score * 0.30 +
            aspect_score * 0.15 +
            body_ratio_score * 0.15
        )

        is_fall = (
            torso_angle > self.shoulder_angle_threshold and
            head_score > self.height_threshold
        )
        return is_fall, float(confidence)

    def _check_velocity(self, features: Dict) -> Tuple[bool, float]:
        """Ani aşağı hareket var mı?"""
        if self.previous_features is None:
            return False, 0.0

        v = self.calculator.calculate_velocity(features, self.previous_features)
        head_velocity = v["head_velocity_y"]
        is_falling = head_velocity > self.velocity_threshold
        return is_falling, float(head_velocity)

    def _check_lying(self, features: Dict) -> bool:
        """Son 10 frame yatay duruş kontrolü."""
        if len(self.feature_buffer) < 10:
            return False
        recent_angles = [f["torso_vertical_angle"] for f in list(self.feature_buffer)[-10:]]
        avg = float(np.mean(recent_angles))
        std = float(np.std(recent_angles))
        return avg > 60 and std < 10

    # -------------------- REGION CHECK (NEW) -------------------- #

    def _check_safe_region(self, features: Dict) -> Optional[str]:
        """
        Kişi yatak/sandalye bölgesinde mi?
        Yatakta yatış = NORMAL davranış, alarm tetikleme.

        Returns:
            Bölge ismi (örn: "yatak1") veya None (güvenli bölgede değil)
        """
        if not self.safe_regions:
            return None

        # Kişinin merkezi (mid_hip)
        cx = features.get("mid_hip_x", 0.5)
        cy = features.get("mid_hip_y", 0.5)

        for region in self.safe_regions:
            x1 = region.get("x1", 0)
            y1 = region.get("y1", 0)
            x2 = region.get("x2", 1)
            y2 = region.get("y2", 1)
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return region.get("name", "safe")

        return None

    # -------------------- MAIN DETECTION -------------------- #

    def detect(self, features: Optional[Dict]) -> Tuple[FallState, float, Dict]:
        """
        Mevcut frame için düşme tespiti yap.

        Returns:
            (state, confidence, debug_info)
        """
        self.frame_counter += 1

        # Pose yok
        if features is None:
            self._reset_lying_timer()
            return FallState.UNKNOWN, 0.0, {"reason": "no_pose"}

        # Buffer'a ekle
        self.feature_buffer.append(features)

        # YENİ: Görünürlük filtresi
        if not self._check_pose_quality(features):
            self._reset_lying_timer()
            debug_info = {
                "reason": "low_visibility",
                "ankle_visibility": features.get("ankle_visibility", 0.0),
                "knee_visibility": features.get("knee_visibility", 0.0),
                "hip_visibility": features.get("hip_visibility", 0.0),
            }
            self.previous_features = features
            return FallState.INVALID, 0.0, debug_info

        # Postür ve hız
        is_fall_posture, posture_conf = self._check_posture(features)
        is_falling_fast, velocity = self._check_velocity(features)

        # Suspicious sayacı
        if is_fall_posture or is_falling_fast:
            self.suspicious_frames += 1
        else:
            self.suspicious_frames = max(0, self.suspicious_frames - 1)

        # State machine
        state = FallState.NORMAL
        confidence = 1.0 - posture_conf

        if is_falling_fast and velocity > self.velocity_threshold * 2:
            state = FallState.SUSPICIOUS
            confidence = min(velocity / 0.5, 1.0)

        if self.suspicious_frames >= self.consecutive_fall_frames:
            state = FallState.FALL
            confidence = posture_conf
            self.last_fall_frame = self.frame_counter

        # Yatış doğrulaması
        if self._check_lying(features):
            if state in (FallState.FALL, FallState.SUSPICIOUS):
                state = FallState.LYING
            elif self.current_state in (FallState.FALL, FallState.LYING,
                                          FallState.CONFIRMED_FALL):
                state = FallState.LYING

        # YENİ: Güvenli bölge kontrolü
        # Yatakta/sandalyede yatış = NORMAL, alarm yok
        safe_region_name = None
        if state in (FallState.FALL, FallState.LYING):
            safe_region_name = self._check_safe_region(features)
            if safe_region_name is not None:
                state = FallState.SAFE_REGION
                confidence = 0.0
                self._reset_lying_timer()

        # YENİ: Onay penceresi
        # LYING durumunda X saniye geçtiyse → CONFIRMED_FALL (alarm)
        if state == FallState.LYING:
            if self.lying_start_time is None:
                self.lying_start_time = time.time()

            lying_duration = time.time() - self.lying_start_time
            if lying_duration >= self.confirmation_seconds:
                state = FallState.CONFIRMED_FALL
        else:
            self._reset_lying_timer()

        self.current_state = state
        self.previous_features = features

        # Lying süresini debug'a ekle
        lying_elapsed = 0.0
        if self.lying_start_time is not None:
            lying_elapsed = time.time() - self.lying_start_time

        debug_info = {
            "torso_angle": features["torso_vertical_angle"],
            "head_height": features["head_height"],
            "body_ratio": features["body_ratio"],
            "aspect_ratio": features["aspect_ratio"],
            "velocity": velocity,
            "suspicious_frames": self.suspicious_frames,
            "posture_confidence": posture_conf,
            "is_fall_posture": is_fall_posture,
            "is_falling_fast": is_falling_fast,
            "ankle_visibility": features.get("ankle_visibility", 0.0),
            "knee_visibility": features.get("knee_visibility", 0.0),
            "lying_elapsed": lying_elapsed,
            "confirmation_needed": self.confirmation_seconds,
            "safe_region": safe_region_name,
        }

        return state, float(confidence), debug_info

    def _reset_lying_timer(self):
        """Yatış zamanlayıcısını sıfırla."""
        self.lying_start_time = None

    def reset(self):
        """Durum makinesini tamamen sıfırla."""
        self.feature_buffer.clear()
        self.previous_features = None
        self.suspicious_frames = 0
        self.current_state = FallState.UNKNOWN
        self.lying_start_time = None

    def is_alert_state(self, state: FallState) -> bool:
        """
        Bu durum alarm tetiklemeli mi?
        Sadece CONFIRMED_FALL (X sn doğrulama sonrası) alarm verir.
        """
        return state == FallState.CONFIRMED_FALL
