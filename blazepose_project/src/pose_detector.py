"""
MediaPipe BlazePose Wrapper
Kameradan gelen frame'den 33 vücut noktasını tespit eder.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple


class PoseDetector:
    """MediaPipe BlazePose ile vücut noktası tespiti yapan sınıf."""

    # MediaPipe Pose Landmark indeksleri (referans için)
    LANDMARK_NAMES = {
        0: "nose",
        11: "left_shoulder", 12: "right_shoulder",
        13: "left_elbow", 14: "right_elbow",
        15: "left_wrist", 16: "right_wrist",
        23: "left_hip", 24: "right_hip",
        25: "left_knee", 26: "right_knee",
        27: "left_ankle", 28: "right_ankle",
        29: "left_heel", 30: "right_heel",
        31: "left_foot_index", 32: "right_foot_index"
    }

    def __init__(self,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 model_complexity: int = 1):
        """
        Args:
            min_detection_confidence: Tespit için minimum güven (0-1)
            min_tracking_confidence: Takip için minimum güven (0-1)
            model_complexity: 0=Lite, 1=Full, 2=Heavy (Pi için 0 veya 1 önerilir)
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            enable_segmentation=False,
            smooth_landmarks=True
        )

    def process_frame(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], object]:
        """
        Frame'i işle ve landmarks çıkar.

        Args:
            frame: BGR formatında kamera frame'i

        Returns:
            (landmarks_array, results): landmarks (33, 4) shape'inde [x, y, z, visibility]
                                         results MediaPipe sonuç objesi (çizim için)
        """
        # BGR → RGB (MediaPipe RGB ister)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False

        results = self.pose.process(frame_rgb)

        if results.pose_landmarks is None:
            return None, results

        # Landmarks'ı numpy array'e çevir
        landmarks = np.array([
            [lm.x, lm.y, lm.z, lm.visibility]
            for lm in results.pose_landmarks.landmark
        ])

        return landmarks, results

    def draw_landmarks(self, frame: np.ndarray, results) -> np.ndarray:
        """
        Frame üzerine landmark'ları çiz.

        Args:
            frame: BGR frame
            results: process_frame'den dönen results objesi

        Returns:
            Landmarks çizilmiş frame
        """
        if results.pose_landmarks is None:
            return frame

        self.mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
        )

        return frame

    def get_visible_landmarks_count(self, landmarks: np.ndarray, threshold: float = 0.5) -> int:
        """Görünür landmark sayısını döndür (visibility > threshold)."""
        if landmarks is None:
            return 0
        return int((landmarks[:, 3] > threshold).sum())

    def is_pose_valid(self, landmarks: np.ndarray, min_visible: int = 20) -> bool:
        """
        Pose tespit kalitesi yeterli mi kontrol et.
        Düşme algılama için kritik landmark'ların görünür olması gerekir.
        """
        if landmarks is None:
            return False

        # Kritik landmark'lar: omuzlar, kalçalar, dizler
        critical_indices = [11, 12, 23, 24, 25, 26]
        critical_visibility = landmarks[critical_indices, 3]

        # Kritik noktaların ortalama görünürlüğü
        if critical_visibility.mean() < 0.5:
            return False

        return self.get_visible_landmarks_count(landmarks) >= min_visible

    def close(self):
        """Kaynakları serbest bırak."""
        self.pose.close()
