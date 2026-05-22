"""
Açı ve Postür Hesaplama Modülü
33 vücut noktasından düşme tespiti için kritik özellikleri çıkarır.
"""

import numpy as np
import math
from typing import Dict, Optional


class AngleCalculator:
    """Vücut noktalarından açı ve postür özelliklerini hesaplar."""

    # Landmark indeksleri
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    NOSE = 0

    @staticmethod
    def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        """
        3 nokta arasındaki açıyı hesapla (B noktasında).

        Args:
            a, b, c: [x, y] veya [x, y, z] koordinatları
                     (Sadece x, y kullanılır - 2D açı)

        Returns:
            Açı (derece, 0-180)
        """
        a = np.array(a[:2], dtype=np.float32)
        b = np.array(b[:2], dtype=np.float32)
        c = np.array(c[:2], dtype=np.float32)

        ba = a - b
        bc = c - b

        # Sıfır vektör kontrolü
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba < 1e-6 or norm_bc < 1e-6:
            return 0.0

        cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        angle = np.arccos(cosine_angle)

        return float(math.degrees(angle))

    @staticmethod
    def calculate_vertical_angle(point1: np.ndarray, point2: np.ndarray) -> float:
        """
        İki nokta arasındaki çizginin dikey eksene göre açısı.
        Vücut dik durduğunda 0°, yatay olduğunda 90°.

        Args:
            point1: Üst nokta [x, y, ...]
            point2: Alt nokta [x, y, ...]

        Returns:
            Dikey ile yapılan açı (derece, 0-90)
        """
        dx = float(point2[0] - point1[0])
        dy = float(point2[1] - point1[1])

        if abs(dy) < 1e-6:
            return 90.0  # Yatay

        # Dikey eksen ile açı (arctan(dx/dy))
        angle = math.degrees(math.atan2(abs(dx), abs(dy)))
        return angle

    @classmethod
    def extract_features(cls, landmarks: np.ndarray) -> Optional[Dict]:
        """
        Landmarks'tan düşme tespiti için tüm özellikleri çıkar.

        Args:
            landmarks: (33, 4) shape - [x, y, z, visibility]

        Returns:
            Sözlük halinde özellikler veya None (geçersiz landmark)
        """
        if landmarks is None or len(landmarks) < 33:
            return None

        # Kritik noktalar
        left_shoulder = landmarks[cls.LEFT_SHOULDER]
        right_shoulder = landmarks[cls.RIGHT_SHOULDER]
        left_hip = landmarks[cls.LEFT_HIP]
        right_hip = landmarks[cls.RIGHT_HIP]
        left_knee = landmarks[cls.LEFT_KNEE]
        right_knee = landmarks[cls.RIGHT_KNEE]
        left_ankle = landmarks[cls.LEFT_ANKLE]
        right_ankle = landmarks[cls.RIGHT_ANKLE]
        nose = landmarks[cls.NOSE]

        # Orta noktalar (omuz ortası, kalça ortası)
        mid_shoulder = (left_shoulder + right_shoulder) / 2
        mid_hip = (left_hip + right_hip) / 2

        # Vücut açıları (omuz-kalça-diz)
        left_body_angle = cls.calculate_angle(left_shoulder, left_hip, left_knee)
        right_body_angle = cls.calculate_angle(right_shoulder, right_hip, right_knee)
        avg_body_angle = (left_body_angle + right_body_angle) / 2

        # Bacak açıları (kalça-diz-ayak)
        left_leg_angle = cls.calculate_angle(left_hip, left_knee, left_ankle)
        right_leg_angle = cls.calculate_angle(right_hip, right_knee, right_ankle)
        avg_leg_angle = (left_leg_angle + right_leg_angle) / 2

        # Gövde dikeylik açısı (omuz ortası - kalça ortası dik mi?)
        torso_vertical_angle = cls.calculate_vertical_angle(mid_shoulder, mid_hip)

        # Yükseklikler (Y koordinatı - 0 üst, 1 alt)
        head_height = float(nose[1])
        shoulder_height = float(mid_shoulder[1])
        hip_height = float(mid_hip[1])
        knee_height = float((left_knee[1] + right_knee[1]) / 2)
        ankle_height = float((left_ankle[1] + right_ankle[1]) / 2)

        # Vücut yükseklik oranı (omuz-kalça mesafesi / omuz-ayak mesafesi)
        # Normal durumda 0.4-0.5 civarı, yatınca yaklaşır
        shoulder_to_ankle = abs(mid_shoulder[1] - ankle_height)
        shoulder_to_hip = abs(mid_shoulder[1] - mid_hip[1])
        body_ratio = float(shoulder_to_hip / shoulder_to_ankle) if shoulder_to_ankle > 0.01 else 1.0

        # En-boy oranı (bounding box)
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        # Sadece görünür noktaları kullan
        visible = landmarks[:, 3] > 0.5
        if visible.sum() > 0:
            width = float(x_coords[visible].max() - x_coords[visible].min())
            height = float(y_coords[visible].max() - y_coords[visible].min())
            aspect_ratio = width / height if height > 0.01 else 0.0
        else:
            aspect_ratio = 0.0

        # Yatay mı? (omuz-kalça çizgisi yatay olduysa düşmüş olabilir)
        horizontal_score = abs(mid_shoulder[1] - mid_hip[1])  # Dikey fark
        # 0'a yakın = yatay; 0.3+ = dikey

        # Kritik landmark görünürlükleri (yeni)
        # Bacaklar görünmüyorsa düşme tespiti güvenilmez
        ankle_visibility = float((left_ankle[3] + right_ankle[3]) / 2)
        knee_visibility = float((left_knee[3] + right_knee[3]) / 2)
        hip_visibility = float((left_hip[3] + right_hip[3]) / 2)

        return {
            # Açılar
            "left_body_angle": float(left_body_angle),
            "right_body_angle": float(right_body_angle),
            "avg_body_angle": float(avg_body_angle),
            "left_leg_angle": float(left_leg_angle),
            "right_leg_angle": float(right_leg_angle),
            "avg_leg_angle": float(avg_leg_angle),
            "torso_vertical_angle": float(torso_vertical_angle),

            # Yükseklikler (0=üst, 1=alt)
            "head_height": head_height,
            "shoulder_height": shoulder_height,
            "hip_height": hip_height,
            "knee_height": knee_height,
            "ankle_height": ankle_height,

            # Oranlar
            "body_ratio": body_ratio,
            "aspect_ratio": aspect_ratio,
            "horizontal_score": float(horizontal_score),

            # Merkez noktalar (x koordinatı bölge kontrolü için)
            "mid_shoulder_x": float(mid_shoulder[0]),
            "mid_shoulder_y": float(mid_shoulder[1]),
            "mid_hip_x": float(mid_hip[0]),
            "mid_hip_y": float(mid_hip[1]),

            # Görünürlük (visibility filter için)
            "ankle_visibility": ankle_visibility,
            "knee_visibility": knee_visibility,
            "hip_visibility": hip_visibility,
        }

    @staticmethod
    def calculate_velocity(current_features: Dict, previous_features: Dict, dt: float = 1/30) -> Dict:
        """
        İki frame arasındaki hız özelliklerini hesapla.

        Args:
            current_features: Mevcut frame'in özellikleri
            previous_features: Önceki frame'in özellikleri
            dt: Frame'ler arası süre (saniye)

        Returns:
            Hız özellikleri sözlüğü
        """
        if previous_features is None or current_features is None:
            return {
                "head_velocity_y": 0.0,
                "hip_velocity_y": 0.0,
                "angle_velocity": 0.0
            }

        head_dy = current_features["head_height"] - previous_features["head_height"]
        hip_dy = current_features["mid_hip_y"] - previous_features["mid_hip_y"]
        angle_dy = current_features["torso_vertical_angle"] - previous_features["torso_vertical_angle"]

        return {
            "head_velocity_y": float(head_dy / dt),
            "hip_velocity_y": float(hip_dy / dt),
            "angle_velocity": float(angle_dy / dt)
        }
