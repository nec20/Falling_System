"""
MediaPipe BlazePose Wrapper - CNN-LSTM Versiyonu
Kameradan/videodan 33 landmark çıkarır ve feature vector hazırlar.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple, List


class PoseDetector:
    """MediaPipe BlazePose ile vücut noktası tespiti."""

    # 33 landmark içinden hangileri kullanılacak (boyut azaltma)
    # Düşme algılamada en kritik 13 nokta
    DEFAULT_LANDMARK_INDICES = [
        0,            # nose
        11, 12,       # shoulders
        13, 14,       # elbows
        15, 16,       # wrists
        23, 24,       # hips
        25, 26,       # knees
        27, 28,       # ankles
    ]

    def __init__(self,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 model_complexity: int = 1,
                 landmark_indices: Optional[List[int]] = None):
        """
        Args:
            min_detection_confidence: 0-1
            min_tracking_confidence: 0-1
            model_complexity: 0=Lite, 1=Full, 2=Heavy
            landmark_indices: Hangi landmark'lar kullanılsın (None=hepsi)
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

        self.landmark_indices = landmark_indices if landmark_indices else self.DEFAULT_LANDMARK_INDICES
        self.num_landmarks = len(self.landmark_indices)
        # Her landmark için: x, y, z, visibility = 4 değer + 7 türetilmiş feature
        # Türetilmiş: torso_vertical_angle, body_ratio, aspect_ratio,
        #            head_to_hip_dist, mid_hip_y, hip_width, shoulder_width
        self.NUM_DERIVED_FEATURES = 7
        self.feature_dim = self.num_landmarks * 4 + self.NUM_DERIVED_FEATURES

        # DEFAULT_LANDMARK_INDICES sırası: [nose=0, L_sho=1, R_sho=2, L_elb=3, R_elb=4,
        #   L_wri=5, R_wri=6, L_hip=7, R_hip=8, L_knee=9, R_knee=10, L_ank=11, R_ank=12]
        self._IDX = {
            "nose": 0, "L_sho": 1, "R_sho": 2,
            "L_hip": 7, "R_hip": 8,
            "L_knee": 9, "R_knee": 10,
            "L_ank": 11, "R_ank": 12,
        }

    def process_frame(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], object]:
        """
        Frame'i işle ve landmarks çıkar.

        Returns:
            (landmarks_array, mediapipe_results)
            landmarks_array shape: (num_landmarks, 4) - [x, y, z, visibility]
            None döner eğer pose tespit edilemediyse.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False

        results = self.pose.process(frame_rgb)

        if results.pose_landmarks is None:
            return None, results

        # Tüm 33 landmark
        all_landmarks = np.array([
            [lm.x, lm.y, lm.z, lm.visibility]
            for lm in results.pose_landmarks.landmark
        ], dtype=np.float32)

        # Sadece istenen landmark'ları seç
        selected = all_landmarks[self.landmark_indices]
        return selected, results

    def _compute_derived_features(self, lm: np.ndarray) -> np.ndarray:
        """
        Türetilmiş feature'lar hesapla.
        Bunlar subject-bağımsız genelleme için kritik (literatür: %15-20 katkı).

        Returns: shape (7,) numpy array
        """
        I = self._IDX
        mid_sho = (lm[I["L_sho"]][:2] + lm[I["R_sho"]][:2]) / 2
        mid_hip = (lm[I["L_hip"]][:2] + lm[I["R_hip"]][:2]) / 2
        mid_ank = (lm[I["L_ank"]][:2] + lm[I["R_ank"]][:2]) / 2

        # 1. Gövde-dikey açı (omuz-kalça vektörünün dikeyle açısı, derece)
        dx = mid_hip[0] - mid_sho[0]
        dy = mid_hip[1] - mid_sho[1]
        torso_angle = np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-6))

        # 2. Body ratio (omuz-kalça / omuz-ayak — yatınca artar)
        sho_hip = abs(mid_sho[1] - mid_hip[1])
        sho_ank = abs(mid_sho[1] - mid_ank[1]) + 1e-6
        body_ratio = sho_hip / sho_ank

        # 3. Aspect ratio (görünür landmark'ların bounding box w/h)
        visible = lm[:, 3] > 0.3
        if visible.sum() >= 3:
            xs = lm[visible, 0]
            ys = lm[visible, 1]
            w = float(xs.max() - xs.min())
            h = float(ys.max() - ys.min()) + 1e-6
            aspect_ratio = w / h
        else:
            aspect_ratio = 0.0

        # 4. Kafa-kalça dikey mesafe (düşünce küçülür)
        head_to_hip = abs(lm[I["nose"]][1] - mid_hip[1])

        # 5. Mid hip y (yerden yükseklik göstergesi; 1=yere yakın)
        mid_hip_y = float(mid_hip[1])

        # 6. Hip width (skeleton normalization için referans)
        hip_width = float(abs(lm[I["L_hip"]][0] - lm[I["R_hip"]][0]))

        # 7. Shoulder width
        sho_width = float(abs(lm[I["L_sho"]][0] - lm[I["R_sho"]][0]))

        return np.array([
            torso_angle / 90.0,    # normalize 0-1
            body_ratio,            # 0-1 aralığı
            aspect_ratio,          # ~0-3
            head_to_hip,           # 0-1
            mid_hip_y,             # 0-1
            hip_width,             # 0-1
            sho_width,             # 0-1
        ], dtype=np.float32)

    def _normalize_skeleton(self, lm: np.ndarray) -> np.ndarray:
        """
        Skeleton normalization: koordinatları hip-width'e göre normalize et.
        Kişi-bağımsız generalization için kritik.

        Returns: lm shape (num_landmarks, 4), normalized xy + raw z + raw visibility
        """
        I = self._IDX
        normalized = lm.copy()
        mid_hip = (lm[I["L_hip"]][:2] + lm[I["R_hip"]][:2]) / 2
        hip_w = abs(lm[I["L_hip"]][0] - lm[I["R_hip"]][0])

        if hip_w < 0.01:
            # Geçersiz hip — orijinal döndür
            return normalized

        # xy'yi mid_hip orijinli + hip_w ile scale
        normalized[:, 0] = (lm[:, 0] - mid_hip[0]) / hip_w
        normalized[:, 1] = (lm[:, 1] - mid_hip[1]) / hip_w
        # z ve visibility değişmez
        return normalized

    def extract_feature_vector(self, landmarks: Optional[np.ndarray]) -> np.ndarray:
        """
        Landmarks'ı flat feature vector'e çevir.
        LSTM formatı: (num_landmarks*4 + 7 türetilmiş,)

        v3a: Ham landmark + 7 türetilmiş feature (normalization KAPALI).
        Hip-width normalization MediaPipe gürültüsünde kararsız davrandı.
        Subject-bağımsız hassasiyet için derived feature'lar tek başına daha
        güvenilir.
        """
        if landmarks is None:
            return np.zeros(self.feature_dim, dtype=np.float32)

        derived = self._compute_derived_features(landmarks)
        # Ham landmark'lar (skeleton normalization yok)
        raw_flat = landmarks.flatten().astype(np.float32)
        return np.concatenate([raw_flat, derived]).astype(np.float32)

    def draw_landmarks(self, frame: np.ndarray, results) -> np.ndarray:
        """Frame'e landmark'ları çiz."""
        if results.pose_landmarks is None:
            return frame

        self.mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
        )
        return frame

    def get_visibility_score(self, landmarks: Optional[np.ndarray]) -> float:
        """Seçili landmark'ların ortalama görünürlüğü (0-1)."""
        if landmarks is None:
            return 0.0
        return float(landmarks[:, 3].mean())

    def is_pose_valid(self, landmarks: Optional[np.ndarray],
                       min_visibility: float = 0.5) -> bool:
        """Pose tespit kalitesi yeterli mi?"""
        if landmarks is None:
            return False
        return self.get_visibility_score(landmarks) >= min_visibility

    def close(self):
        """Kaynakları temizle."""
        self.pose.close()
