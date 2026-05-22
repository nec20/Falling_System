"""
LSTM Model Mimarisi - Düşme Algılama (PyTorch)
Sequence → (BiLSTM Stack → Dense) → Düşme Olasılığı

v3: PyTorch implementasyonu (TF/Keras yerine)
- BiLSTM + BatchNorm + Dropout
- L2 regularization optimizer'da weight_decay olarak uygulanır
"""

from typing import Dict, Optional

import torch
import torch.nn as nn


class FallDetectorBiLSTM(nn.Module):
    """
    Bidirectional LSTM modeli (geçmiş + gelecek context).

    Mimari:
        Input (batch, sequence_length, feature_dim)
        → BiLSTM(128, return_sequences=True) + BN + Dropout
        → BiLSTM(64) + BN + Dropout
        → Dense(32) + ReLU + Dropout
        → Dense(1) + Sigmoid
    """

    def __init__(self,
                 feature_dim: int,
                 lstm1_units: int = 128,
                 lstm2_units: int = 64,
                 dense_units: int = 32,
                 dropout: float = 0.5,
                 use_bn: bool = True,
                 use_bidirectional: bool = True):
        super().__init__()
        self.use_bn = use_bn
        self.use_bidirectional = use_bidirectional

        bi = 2 if use_bidirectional else 1

        # İlk LSTM
        self.lstm1 = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm1_units,
            num_layers=1,
            batch_first=True,
            bidirectional=use_bidirectional,
        )
        lstm1_out = lstm1_units * bi
        # BN — LSTM çıktısı (batch, time, features); BN1d (batch, features, time) bekler
        self.bn1 = nn.BatchNorm1d(lstm1_out) if use_bn else nn.Identity()
        self.dropout1 = nn.Dropout(dropout)

        # İkinci LSTM
        self.lstm2 = nn.LSTM(
            input_size=lstm1_out,
            hidden_size=lstm2_units,
            num_layers=1,
            batch_first=True,
            bidirectional=use_bidirectional,
        )
        lstm2_out = lstm2_units * bi
        self.bn2 = nn.BatchNorm1d(lstm2_out) if use_bn else nn.Identity()
        self.dropout2 = nn.Dropout(dropout)

        # Dense
        self.dense1 = nn.Linear(lstm2_out, dense_units)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout)

        # Output (logit; loss BCEWithLogitsLoss bunu sigmoid ile birleştirir)
        self.output = nn.Linear(dense_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, feature_dim)
        x, _ = self.lstm1(x)  # (batch, seq_len, lstm1_out)
        if self.use_bn:
            # BN1d: permute → BN → permute back
            x = self.bn1(x.transpose(1, 2)).transpose(1, 2)
        x = self.dropout1(x)

        x, _ = self.lstm2(x)
        # İkinci LSTM tek vektör değil, sequence döndürür (PyTorch davranışı).
        # TF'deki return_sequences=False eşdeğeri için son time step alıyoruz.
        x = x[:, -1, :]  # (batch, lstm2_out)
        if self.use_bn:
            x = self.bn2(x)
        x = self.dropout2(x)

        x = self.relu(self.dense1(x))
        x = self.dropout3(x)

        return self.output(x).squeeze(-1)  # (batch,) — logit

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Sigmoid uygulanmış olasılık döner."""
        self.eval()
        logits = self.forward(x)
        return torch.sigmoid(logits)


class FallDetectorCNNLSTM(nn.Module):
    """
    CNN + LSTM hibrit model.

    Mimari:
        Input (batch, seq_len, feature_dim)
        → Conv1D (zamansal pattern)
        → LSTM (uzun vadeli)
        → Dense → Sigmoid
    """

    def __init__(self,
                 feature_dim: int,
                 conv_filters: int = 64,
                 conv_kernel: int = 3,
                 lstm_units: int = 64,
                 dense_units: int = 32,
                 dropout: float = 0.3,
                 use_bn: bool = True):
        super().__init__()
        self.use_bn = use_bn

        self.conv1 = nn.Conv1d(feature_dim, conv_filters, conv_kernel, padding=conv_kernel // 2)
        self.bn_conv1 = nn.BatchNorm1d(conv_filters) if use_bn else nn.Identity()

        self.conv2 = nn.Conv1d(conv_filters, conv_filters, conv_kernel, padding=conv_kernel // 2)
        self.bn_conv2 = nn.BatchNorm1d(conv_filters) if use_bn else nn.Identity()

        self.dropout_conv = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        self.lstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
        )
        self.bn_lstm = nn.BatchNorm1d(lstm_units) if use_bn else nn.Identity()
        self.dropout_lstm = nn.Dropout(dropout)

        self.dense1 = nn.Linear(lstm_units, dense_units)
        self.dropout_dense = nn.Dropout(dropout)
        self.output = nn.Linear(dense_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, feature_dim) → Conv1d (batch, channels, length)
        x = x.transpose(1, 2)
        x = self.relu(self.bn_conv1(self.conv1(x)))
        x = self.dropout_conv(x)
        x = self.relu(self.bn_conv2(self.conv2(x)))
        x = self.dropout_conv(x)

        # LSTM için tekrar (batch, seq_len, channels)
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.bn_lstm(x)
        x = self.dropout_lstm(x)

        x = self.relu(self.dense1(x))
        x = self.dropout_dense(x)
        return self.output(x).squeeze(-1)


def build_model(architecture: str,
                feature_dim: int,
                config: Optional[Dict] = None) -> nn.Module:
    """Mimari seçimine göre model oluştur."""
    cfg = config or {}
    architecture = architecture.lower()

    if architecture == "lstm":
        return FallDetectorBiLSTM(
            feature_dim=feature_dim,
            lstm1_units=cfg.get("lstm_units_1", 128),
            lstm2_units=cfg.get("lstm_units_2", 64),
            dense_units=cfg.get("dense_units", 32),
            dropout=cfg.get("dropout", 0.5),
            use_bn=cfg.get("use_batch_norm", True),
            use_bidirectional=cfg.get("use_bidirectional", True),
        )
    elif architecture in ("cnn-lstm", "cnn_lstm", "cnnlstm"):
        return FallDetectorCNNLSTM(
            feature_dim=feature_dim,
            conv_filters=cfg.get("conv_filters", 64),
            conv_kernel=cfg.get("conv_kernel", 3),
            lstm_units=cfg.get("lstm_units_1", 64),
            dense_units=cfg.get("dense_units", 32),
            dropout=cfg.get("dropout", 0.3),
            use_bn=cfg.get("use_batch_norm", True),
        )
    raise ValueError(f"Bilinmeyen mimari: {architecture}. Kullanın: lstm, cnn-lstm")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Demo: model özetlerini göster
    print("=" * 60)
    print("BiLSTM Model:")
    print("=" * 60)
    lstm = build_model("lstm", feature_dim=52)
    print(lstm)
    print(f"\nToplam parametre: {count_parameters(lstm):,}")

    # Test forward pass
    dummy = torch.randn(4, 20, 52)  # (batch=4, seq=20, features=52)
    out = lstm(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}  (logit, sigmoid uygulanmamış)")

    print("\n" + "=" * 60)
    print("CNN-LSTM Hibrit Model:")
    print("=" * 60)
    cnn_lstm = build_model("cnn-lstm", feature_dim=52)
    print(cnn_lstm)
    print(f"\nToplam parametre: {count_parameters(cnn_lstm):,}")
