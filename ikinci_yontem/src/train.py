"""
LSTM/CNN-LSTM Eğitim Scripti (PyTorch)
Hem yerel (RTX 3050) hem Google Colab'da çalışır.

Kullanım (yerel):
    python train.py --data ../data/processed --output ../models

Kullanım (Colab):
    !python train.py --data /content/drive/MyDrive/fall_detection/processed \
                     --output /content/drive/MyDrive/fall_detection/models
"""

import sys
import os
import io
import json
import pickle
import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent))


def resolve_path(p: str, base: Path) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (base / pp).resolve()


def load_data(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Hazırlanmış sequence ve label'ları yükle."""
    X = np.load(data_dir / "X.npy")
    y = np.load(data_dir / "y.npy")
    print(f"Veri yüklendi: X={X.shape}, y={y.shape}")
    print(f"   Falls:  {int((y==1).sum())}")
    print(f"   Normal: {int((y==0).sum())}")
    return X, y


def apply_augmentation(X_train: np.ndarray, y_train: np.ndarray,
                        multiplier: int = 4) -> tuple:
    """Sadece training setine augmentation uygula."""
    from augmentation import augment_dataset
    print(f"\nAugmentation uygulanıyor (x{multiplier})...")
    X_aug, y_aug = augment_dataset(X_train, y_train, multiplier=multiplier)
    print(f"   Önce:  {X_train.shape}, Sonra: {X_aug.shape}")
    print(f"   Falls: {int((y_aug==1).sum())}, Normal: {int((y_aug==0).sum())}")
    return X_aug, y_aug


def split_data(X: np.ndarray, y: np.ndarray,
               test_size: float = 0.2,
               val_size: float = 0.2,
               random_state: int = 42):
    """Train/Val/Test ayrımı."""
    from sklearn.model_selection import train_test_split

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=y_temp
    )
    print(f"\nBölünme:")
    print(f"   Train:      {len(X_train)} ({(y_train==1).sum()} fall + {(y_train==0).sum()} normal)")
    print(f"   Validation: {len(X_val)} ({(y_val==1).sum()} fall + {(y_val==0).sum()} normal)")
    print(f"   Test:       {len(X_test)} ({(y_test==1).sum()} fall + {(y_test==0).sum()} normal)")
    return X_train, X_val, X_test, y_train, y_val, y_test


def normalize_data(X_train, X_val, X_test):
    """StandardScaler ile normalize et. Train'e fit, hepsine transform."""
    from sklearn.preprocessing import StandardScaler

    feature_dim = X_train.shape[2]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, feature_dim))

    def transform(X):
        return scaler.transform(X.reshape(-1, feature_dim)).reshape(X.shape).astype(np.float32)

    return transform(X_train), transform(X_val), transform(X_test), scaler


def make_dataloader(X, y, batch_size: int, shuffle: bool, device_pin: bool):
    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).float()
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=device_pin)


def compute_class_weights(y_train: np.ndarray) -> torch.Tensor:
    """Pozitif sınıf için pos_weight değeri (BCEWithLogitsLoss için)."""
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    pos_weight = n_neg / max(n_pos, 1)
    return torch.tensor([pos_weight], dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * X_batch.size(0)
        all_logits.append(logits.cpu())
        all_labels.append(y_batch.cpu())

    avg_loss = total_loss / len(loader.dataset)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    probs = torch.sigmoid(logits).numpy()
    preds = (probs > 0.5).astype(int)
    labels_np = labels.numpy().astype(int)

    accuracy = float((preds == labels_np).mean())
    tp = int(((preds == 1) & (labels_np == 1)).sum())
    fp = int(((preds == 1) & (labels_np == 0)).sum())
    fn = int(((preds == 0) & (labels_np == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels_np, probs))
    except Exception:
        auc = 0.0

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "auc": auc,
        "probs": probs,
        "labels": labels_np,
        "preds": preds,
    }


def train_model(X_train, y_train, X_val, y_val, config: dict, output_dir: Path):
    """LSTM modelini eğit."""
    from model import build_model, count_parameters

    feature_dim = X_train.shape[2]
    arch = config["model"]["architecture"]
    training_cfg = config["training"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"\nModel mimarisi: {arch}")
    model = build_model(arch, feature_dim, config["model"]).to(device)
    print(model)
    print(f"\nToplam parametre: {count_parameters(model):,}")

    # Loss (pos_weight ile sınıf dengesizliği için)
    pos_weight = compute_class_weights(y_train).to(device)
    print(f"\npos_weight (BCE): {pos_weight.item():.3f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimizer (weight_decay = L2 regularization)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_cfg["learning_rate"],
        weight_decay=config["model"].get("l2_regularization", 0.001),
    )

    # LR scheduler (val_loss plateau)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5,
        patience=training_cfg["lr_reduce_patience"], min_lr=1e-7,
    )

    # DataLoader
    pin = (device.type == "cuda")
    train_loader = make_dataloader(X_train, y_train, training_cfg["batch_size"], shuffle=True, device_pin=pin)
    val_loader   = make_dataloader(X_val,   y_val,   training_cfg["batch_size"], shuffle=False, device_pin=pin)

    epochs = training_cfg["epochs"]
    early_patience = training_cfg["early_stopping_patience"]

    best_val_auc = -1.0
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": [],
               "precision": [], "val_precision": [], "recall": [], "val_recall": [],
               "auc": [], "val_auc": []}

    log_csv = output_dir / "training_log.csv"
    with open(log_csv, "w", encoding="utf-8") as f:
        f.write("epoch,loss,val_loss,accuracy,val_accuracy,precision,val_precision,"
                "recall,val_recall,auc,val_auc,lr\n")

    print(f"\nEğitim başlıyor ({epochs} epoch, batch={training_cfg['batch_size']})")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * X_batch.size(0)
        train_loss = epoch_loss / len(train_loader.dataset)

        # Train metrics on a pass (cheap)
        train_metrics = evaluate(model, train_loader, device, criterion)
        val_metrics = evaluate(model, val_loader, device, criterion)

        history["loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["precision"].append(train_metrics["precision"])
        history["val_precision"].append(val_metrics["precision"])
        history["recall"].append(train_metrics["recall"])
        history["val_recall"].append(val_metrics["recall"])
        history["auc"].append(train_metrics["auc"])
        history["val_auc"].append(val_metrics["auc"])

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}/{epochs} | "
              f"loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} | "
              f"acc={train_metrics['accuracy']:.3f} val_acc={val_metrics['accuracy']:.3f} | "
              f"val_auc={val_metrics['auc']:.3f} | lr={current_lr:.1e}")

        with open(log_csv, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{train_loss:.6f},{val_metrics['loss']:.6f},"
                    f"{train_metrics['accuracy']:.6f},{val_metrics['accuracy']:.6f},"
                    f"{train_metrics['precision']:.6f},{val_metrics['precision']:.6f},"
                    f"{train_metrics['recall']:.6f},{val_metrics['recall']:.6f},"
                    f"{train_metrics['auc']:.6f},{val_metrics['auc']:.6f},"
                    f"{current_lr:.2e}\n")

        # Scheduler
        scheduler.step(val_metrics["loss"])

        # Best model checkpoint (val_auc)
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "model_state_dict": best_state,
                "feature_dim": feature_dim,
                "sequence_length": X_train.shape[1],
                "config": config["model"],
                "val_auc": best_val_auc,
                "epoch": epoch,
            }, output_dir / "best_model.pt")
            print(f"   [best] val_auc={best_val_auc:.4f} -> kaydedildi")

        # Early stopping (val_loss)
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_patience:
                print(f"\nEarly stopping (patience {early_patience} aşıldı)")
                break

    elapsed = time.time() - start_time
    print(f"\nEğitim süresi: {elapsed/60:.1f} dakika")
    print(f"En iyi val AUC: {best_val_auc:.4f}")

    # En iyi state'i yükle
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, device


def evaluate_model(model, X_test, y_test, device, output_dir: Path):
    """Test seti üzerinde değerlendir."""
    from sklearn.metrics import (
        confusion_matrix, classification_report,
        roc_auc_score, precision_recall_fscore_support
    )

    print("\nTest Değerlendirmesi")
    print("-" * 60)

    test_loader = make_dataloader(X_test, y_test, 64, shuffle=False,
                                   device_pin=(device.type == "cuda"))
    criterion = nn.BCEWithLogitsLoss()
    metrics = evaluate(model, test_loader, device, criterion)

    probs = metrics["probs"]
    preds = metrics["preds"]
    labels = metrics["labels"]

    print(f"  Test loss:       {metrics['loss']:.4f}")
    print(f"  Test accuracy:   {metrics['accuracy']:.4f}")
    print(f"  Test precision:  {metrics['precision']:.4f}")
    print(f"  Test recall:     {metrics['recall']:.4f}")
    print(f"  Test AUC:        {metrics['auc']:.4f}")

    cm = confusion_matrix(labels, preds)
    print(f"\n  Confusion Matrix:")
    print(f"                  Tahmin Normal   Tahmin Fall")
    print(f"   Gerçek Normal:    {cm[0,0]:6d}         {cm[0,1]:6d}")
    print(f"   Gerçek Fall:      {cm[1,0]:6d}         {cm[1,1]:6d}")

    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    print(f"\n  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    auc = float(roc_auc_score(labels, probs))
    print(f"  AUC-ROC:   {auc:.4f}")

    print("\n  " + "-" * 50)
    print(classification_report(labels, preds, target_names=["Normal", "Fall"], digits=4))

    eval_results = {
        "test_metrics": {
            "loss": metrics["loss"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "auc": metrics["auc"],
        },
        "confusion_matrix": cm.tolist(),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc_roc": auc,
    }
    with open(output_dir / "test_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)


def export_torchscript(model, sequence_length: int, feature_dim: int, output_path: Path, device):
    """Modeli TorchScript formatında kaydet (Raspberry Pi inference için)."""
    print(f"\nTorchScript export...")
    model.eval()
    dummy = torch.randn(1, sequence_length, feature_dim, device=device)
    try:
        traced = torch.jit.trace(model, dummy)
        traced.save(str(output_path))
        size_kb = output_path.stat().st_size / 1024
        print(f"   Kaydedildi: {output_path} ({size_kb:.1f} KB)")
    except Exception as e:
        print(f"   TorchScript export başarısız: {e}")


def plot_history(history, output_dir: Path):
    """Eğitim grafiklerini kaydet."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib yok, grafik atlandı")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history["loss"], label="Train")
    axes[0, 0].plot(history["val_loss"], label="Val")
    axes[0, 0].set_title("Loss"); axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend(); axes[0, 0].grid(True)

    axes[0, 1].plot(history["accuracy"], label="Train")
    axes[0, 1].plot(history["val_accuracy"], label="Val")
    axes[0, 1].set_title("Accuracy"); axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend(); axes[0, 1].grid(True)

    axes[1, 0].plot(history["precision"], label="Train")
    axes[1, 0].plot(history["val_precision"], label="Val")
    axes[1, 0].set_title("Precision"); axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend(); axes[1, 0].grid(True)

    axes[1, 1].plot(history["recall"], label="Train")
    axes[1, 1].plot(history["val_recall"], label="Val")
    axes[1, 1].set_title("Recall"); axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend(); axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=100)
    plt.close()
    print(f"   Grafik: {output_dir / 'training_history.png'}")


def main():
    parser = argparse.ArgumentParser(description="LSTM Fall Detection Training (PyTorch)")
    parser.add_argument("--data", default="../data/processed",
                        help="X.npy, y.npy klasörü")
    parser.add_argument("--output", default="../models",
                        help="Eğitilmiş model çıktısı")
    parser.add_argument("--config", default="../config.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    data_dir = resolve_path(args.data, src_dir)
    output_dir = resolve_path(args.output, src_dir)
    config_path = resolve_path(args.config, src_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 60)
    print("LSTM Eğitim Pipeline'ı (PyTorch)")
    print("=" * 60)
    print(f"Veri: {data_dir}")
    print(f"Çıktı: {output_dir}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    with open(config_path) as f:
        config = json.load(f)

    X, y = load_data(data_dir)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y,
        test_size=config["training"]["test_size"],
        val_size=config["training"]["val_size"],
        random_state=config["training"]["random_state"],
    )

    aug_multiplier = config["training"].get("augmentation_multiplier", 4)
    if aug_multiplier > 1:
        X_train, y_train = apply_augmentation(X_train, y_train, multiplier=aug_multiplier)

    X_train, X_val, X_test, scaler = normalize_data(X_train, X_val, X_test)
    with open(output_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print(f"\nScaler kaydedildi: {output_dir / 'scaler.pkl'}")

    model, history, device = train_model(X_train, y_train, X_val, y_val, config, output_dir)

    # Final model kaydı
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_dim": X_train.shape[2],
        "sequence_length": X_train.shape[1],
        "config": config["model"],
    }, output_dir / "final_model.pt")
    print(f"\nFinal model kaydedildi: {output_dir / 'final_model.pt'}")

    # Test
    evaluate_model(model, X_test, y_test, device, output_dir)

    # TorchScript (Raspberry Pi için)
    export_torchscript(model, X_train.shape[1], X_train.shape[2],
                        output_dir / "best_model.torchscript", device)

    # Grafikler
    plot_history(history, output_dir)

    print("\n" + "=" * 60)
    print("Eğitim tamamlandı")
    print("=" * 60)
    print(f"\nSonraki adım:")
    print(f"  python inference.py --model {output_dir / 'best_model.pt'} --video <video.mp4>")


if __name__ == "__main__":
    main()
