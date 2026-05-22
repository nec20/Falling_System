"""
LSTM Inference Modülü (PyTorch)
Eğitilmiş modeli yükler ve gerçek-zamanlı düşme tespiti yapar.

Hem .pt (state_dict) hem .torchscript modelleri destekler.
"""

import pickle
import time
from collections import deque
from typing import Tuple, Dict
from enum import Enum

import numpy as np
import torch


class FallState(Enum):
    """Düşme durumu."""
    UNKNOWN = "UNKNOWN"
    ANALYZING = "ANALYZING"
    NORMAL = "NORMAL"
    FALL = "FALL"                  # LSTM yatay tespit etti
    CONFIRMED_FALL = "CONFIRMED_FALL"  # X sn doğrulama tamamlandı (alarm)


class LSTMFallDetector:
    """
    PyTorch LSTM tabanlı düşme algılayıcı.

    Pipeline:
        Her frame -> MediaPipe landmarks -> feature vector
        20 frame birikince -> LSTM -> probability
        Probability > threshold -> FALL
        Voting (son N tahmin) -> final state
    """

    def __init__(self,
                 model_path: str,
                 scaler_path: str,
                 sequence_length: int = 20,
                 confidence_threshold: float = 0.7,
                 vote_window: int = 3,
                 vote_threshold: float = 0.6,
                 confirmation_seconds: float = 4.0,
                 device: str = None):
        """
        Args:
            model_path: .pt veya .torchscript
            scaler_path: scaler.pkl
            sequence_length: Buffer boyutu (eğitimle aynı)
            confidence_threshold: Düşme için min olasılık
            vote_window: Son N tahminden voting
            vote_threshold: Voting eşiği
            confirmation_seconds: CONFIRMED_FALL için sürekli FALL süresi (literatür: 4-8 sn)
            device: 'cuda', 'cpu' veya None
        """
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold
        self.vote_window = vote_window
        self.vote_threshold = vote_threshold
        self.confirmation_seconds = confirmation_seconds

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Buffer'lar
        self.frame_buffer = deque(maxlen=sequence_length)
        self.prediction_buffer = deque(maxlen=vote_window)

        # Onay penceresi takibi
        self.fall_start_time = None

        # Scaler
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        # Model
        self.feature_dim = None
        self._load_model(model_path)

    def _load_model(self, model_path: str):
        """Model dosyasını yükle (.pt veya .torchscript)."""
        path_str = str(model_path).lower()
        if path_str.endswith(".torchscript") or path_str.endswith(".pt.script"):
            self.model = torch.jit.load(model_path, map_location=self.device)
            self.model.eval()
            # TorchScript'te feature_dim'i bilemeyiz, scaler'dan al
            self.feature_dim = self.scaler.n_features_in_
            print(f"[LSTM] TorchScript model yüklendi (device={self.device})")
        else:
            # .pt — state_dict + meta
            from model import build_model
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            self.feature_dim = checkpoint["feature_dim"]
            self.sequence_length = checkpoint.get("sequence_length", self.sequence_length)
            model_cfg = checkpoint.get("config", {})
            arch = model_cfg.get("architecture", "lstm")
            self.model = build_model(arch, self.feature_dim, model_cfg).to(self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            print(f"[LSTM] PyTorch model yüklendi: feature_dim={self.feature_dim}, "
                  f"seq_len={self.sequence_length}, device={self.device}")

    def _predict(self, sequence: np.ndarray) -> float:
        """Tek sequence için olasılık tahmini.
        Input: (1, seq_len, feature_dim) numpy.
        """
        with torch.no_grad():
            x = torch.from_numpy(sequence).float().to(self.device)
            logits = self.model(x)
            prob = torch.sigmoid(logits).item()
        return float(prob)

    def reset(self):
        """Buffer'ları sıfırla."""
        self.frame_buffer.clear()
        self.prediction_buffer.clear()
        self.fall_start_time = None

    def process_feature(self, feature_vector: np.ndarray) -> Tuple[FallState, float, Dict]:
        """
        Tek bir frame'in feature vector'ünü işle.

        Args:
            feature_vector: shape (feature_dim,) — flat landmarks

        Returns:
            (state, probability, debug_info)
        """
        if feature_vector is None or len(feature_vector) == 0:
            self.frame_buffer.append(np.zeros(self.feature_dim, dtype=np.float32))
            return FallState.UNKNOWN, 0.0, {"reason": "no_features"}

        self.frame_buffer.append(feature_vector.astype(np.float32))

        if len(self.frame_buffer) < self.sequence_length:
            return FallState.ANALYZING, 0.0, {
                "buffer_fill": len(self.frame_buffer),
                "needed": self.sequence_length,
            }

        sequence = np.array(self.frame_buffer)  # (seq_len, feature_dim)
        sequence_scaled = self.scaler.transform(
            sequence.reshape(-1, self.feature_dim)
        ).reshape(1, self.sequence_length, self.feature_dim).astype(np.float32)

        probability = self._predict(sequence_scaled)

        is_fall_frame = probability > self.confidence_threshold
        self.prediction_buffer.append(1 if is_fall_frame else 0)

        if len(self.prediction_buffer) >= self.vote_window:
            vote_ratio = sum(self.prediction_buffer) / len(self.prediction_buffer)
            state = FallState.FALL if vote_ratio >= self.vote_threshold else FallState.NORMAL
        else:
            state = FallState.NORMAL

        # Onay penceresi (literatür: sürekli FALL süresi yeterince uzunsa CONFIRMED_FALL)
        fall_elapsed = 0.0
        if state == FallState.FALL:
            if self.fall_start_time is None:
                self.fall_start_time = time.time()
            fall_elapsed = time.time() - self.fall_start_time
            if fall_elapsed >= self.confirmation_seconds:
                state = FallState.CONFIRMED_FALL
        else:
            self.fall_start_time = None

        debug_info = {
            "probability": probability,
            "is_fall_frame": is_fall_frame,
            "vote_ratio": sum(self.prediction_buffer) / max(len(self.prediction_buffer), 1),
            "buffer_fill": len(self.frame_buffer),
            "fall_elapsed": fall_elapsed,
            "confirmation_needed": self.confirmation_seconds,
        }

        return state, probability, debug_info

    def is_alert_state(self, state: FallState) -> bool:
        """Bu durum alarm tetiklemeli mi? Sadece CONFIRMED_FALL alarm verir."""
        return state == FallState.CONFIRMED_FALL
