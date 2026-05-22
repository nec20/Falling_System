"""
Hybrid Fall Detector — BlazePose (rule-based) + LSTM (deep learning) Ensemble.

Literatür: Hibrit yaklaşımlar tek başına LSTM (precision ~64%) veya
BlazePose'dan (recall ~88%) daha iyi performans verir.

Karar mantığı:
    HIGH    : Her iki sistem de FALL → kesin alarm (precision artar)
    MEDIUM  : Sadece biri FALL    → log/warning (false alarm filtresi)
    LOW     : Hiçbiri FALL değil  → normal
"""

import sys
from pathlib import Path
from typing import Tuple, Dict
from enum import Enum

import numpy as np

# BlazePose modülleri (../blazepose_project/src altından import)
_BLAZEPOSE_SRC = Path(__file__).resolve().parent.parent.parent / "blazepose_project" / "src"
sys.path.insert(0, str(_BLAZEPOSE_SRC))

from fall_detector import FallDetector as BlazeRuleDetector  # noqa: E402
from fall_detector import FallState as BlazeState  # noqa: E402
from angle_calculator import AngleCalculator  # noqa: E402

from inference import LSTMFallDetector, FallState as LSTMState  # noqa: E402


class HybridState(Enum):
    """Hibrit sistem durumu."""
    UNKNOWN = "UNKNOWN"
    NORMAL = "NORMAL"
    WARNING = "WARNING"             # sadece bir sistem FALL
    CONFIRMED_FALL = "CONFIRMED_FALL"  # her iki sistem de FALL


class HybridFallDetector:
    """
    BlazePose + LSTM ensemble.

    Args:
        lstm_detector: önceden init edilmiş LSTMFallDetector
        blaze_config: BlazePose fall_detection config dict
    """

    def __init__(self,
                 lstm_detector: LSTMFallDetector,
                 blaze_config: Dict):
        self.lstm = lstm_detector
        self.blaze = BlazeRuleDetector(blaze_config)
        self.calculator = AngleCalculator()

    def reset(self):
        self.lstm.reset()
        self.blaze.reset()

    def process(self,
                landmarks_33: np.ndarray,
                lstm_feature_vec: np.ndarray) -> Tuple[HybridState, float, Dict]:
        """
        Bir frame için hibrit karar ver.

        Args:
            landmarks_33: MediaPipe'tan ham 33 landmark (BlazePose için)
            lstm_feature_vec: LSTM için pose_detector.extract_feature_vector çıktısı

        Returns:
            (hybrid_state, fall_probability, debug_info)
        """
        # 1) LSTM kararı
        lstm_state, lstm_prob, lstm_dbg = self.lstm.process_feature(lstm_feature_vec)
        lstm_fall = lstm_state in (LSTMState.FALL, LSTMState.CONFIRMED_FALL)

        # 2) BlazePose kararı — feature çıkar
        if landmarks_33 is None or len(landmarks_33) < 33:
            blaze_state = BlazeState.UNKNOWN
            blaze_conf = 0.0
            blaze_dbg = {"reason": "no_pose"}
        else:
            features = self.calculator.extract_features(landmarks_33)
            blaze_state, blaze_conf, blaze_dbg = self.blaze.detect(features)

        blaze_fall = blaze_state in (
            BlazeState.FALL,
            BlazeState.LYING,
            BlazeState.CONFIRMED_FALL,
        )

        # 3) Ensemble karar
        if lstm_fall and blaze_fall:
            hybrid = HybridState.CONFIRMED_FALL
            combined_score = (lstm_prob + blaze_conf) / 2
        elif lstm_fall or blaze_fall:
            hybrid = HybridState.WARNING
            combined_score = max(lstm_prob, blaze_conf)
        elif lstm_state == LSTMState.UNKNOWN and blaze_state == BlazeState.UNKNOWN:
            hybrid = HybridState.UNKNOWN
            combined_score = 0.0
        else:
            hybrid = HybridState.NORMAL
            combined_score = lstm_prob

        debug = {
            "lstm_state": lstm_state.value,
            "lstm_prob": float(lstm_prob),
            "blaze_state": blaze_state.value,
            "blaze_conf": float(blaze_conf),
            "lstm_dbg": lstm_dbg,
            "blaze_dbg": blaze_dbg,
        }
        return hybrid, float(combined_score), debug

    def is_alert_state(self, state: HybridState) -> bool:
        """Sadece CONFIRMED_FALL alarm tetiklesin (her iki sistem de FALL dediyse)."""
        return state == HybridState.CONFIRMED_FALL
