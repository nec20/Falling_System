"""
Veri Hazırlama - Video Dosyalarından LSTM Eğitim Verisi
Her video → frame-by-frame MediaPipe landmarks → 20-frame sliding window → .npy

Kullanım:
    python data_preparation.py --falls ../data/falls --normal ../data/normal --out ../data/processed
"""

import sys
import os
import io
import json
import argparse
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_detector import PoseDetector


def extract_landmarks_from_video(video_path: Path,
                                   pose_detector: PoseDetector,
                                   max_frames: int = 0) -> np.ndarray:
    """
    Video'dan frame-by-frame landmark feature vector'ları çıkar.

    Returns:
        np.ndarray shape: (num_frames, feature_dim)
        Pose tespit edilemeyen frame'ler için sıfır vektör.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Video açılamadı: {video_path}")

    features = []
    last_valid = None  # Önceki geçerli landmark (gap doldurmak için)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        landmarks, _ = pose_detector.process_frame(frame)

        if landmarks is not None and pose_detector.is_pose_valid(landmarks):
            feat = pose_detector.extract_feature_vector(landmarks)
            last_valid = feat
        else:
            # Pose tespit edilemedi - son geçerli landmark'ı kullan (gap-fill)
            feat = last_valid if last_valid is not None else np.zeros(pose_detector.feature_dim)

        features.append(feat)
        frame_count += 1

        if max_frames > 0 and frame_count >= max_frames:
            break

    cap.release()
    return np.array(features, dtype=np.float32)


def create_sliding_windows(landmarks: np.ndarray,
                            sequence_length: int = 20,
                            stride: int = 5) -> np.ndarray:
    """
    Landmarks dizisini sliding window ile sequence'lere böl.

    Args:
        landmarks: shape (num_frames, feature_dim)
        sequence_length: Her sequence kaç frame
        stride: Pencereler arası adım

    Returns:
        shape (num_sequences, sequence_length, feature_dim)
    """
    if len(landmarks) < sequence_length:
        return np.empty((0, sequence_length, landmarks.shape[1]), dtype=np.float32)

    sequences = []
    for start in range(0, len(landmarks) - sequence_length + 1, stride):
        seq = landmarks[start:start + sequence_length]
        sequences.append(seq)

    return np.array(sequences, dtype=np.float32)


def process_folder(folder: Path,
                    label: int,
                    pose_detector: PoseDetector,
                    sequence_length: int,
                    stride: int) -> Tuple[List[np.ndarray], List[int], List[str]]:
    """
    Bir klasördeki tüm videoları işle.

    Returns:
        (sequences_list, labels_list, source_files)
    """
    extensions = (".mp4", ".avi", ".mov", ".mkv")
    if not folder.exists():
        print(f"  Klasör yok: {folder}")
        return [], [], []

    videos = sorted([f for f in folder.iterdir() if f.suffix.lower() in extensions])
    if not videos:
        print(f"  Video bulunamadı: {folder}")
        return [], [], []

    all_sequences = []
    all_labels = []
    source_files = []

    label_name = "FALL" if label == 1 else "NORMAL"
    print(f"\n[{label_name}] {len(videos)} video işleniyor: {folder}")

    for video_path in tqdm(videos, desc=f"  {label_name}", ncols=80):
        try:
            landmarks = extract_landmarks_from_video(video_path, pose_detector)
            sequences = create_sliding_windows(landmarks, sequence_length, stride)

            if len(sequences) == 0:
                continue

            all_sequences.append(sequences)
            all_labels.extend([label] * len(sequences))
            source_files.extend([video_path.name] * len(sequences))

        except Exception as e:
            print(f"  ❌ {video_path.name}: {e}")
            continue

    return all_sequences, all_labels, source_files


def main():
    parser = argparse.ArgumentParser(description="Video → LSTM Training Data")
    parser.add_argument("--falls", default="../data/falls",
                        help="Düşme videoları klasörü")
    parser.add_argument("--normal", default="../data/normal",
                        help="Normal aktivite videoları klasörü")
    parser.add_argument("--out", default="../data/processed",
                        help="Çıktı klasörü (.npy dosyaları)")
    parser.add_argument("--config", default="../config.json",
                        help="Konfigürasyon dosyası")
    parser.add_argument("--model-complexity", type=int, default=1,
                        help="MediaPipe model: 0=Lite, 1=Full, 2=Heavy")
    args = parser.parse_args()

    # Config yükle
    cfg_p = Path(args.config)
    config_path = cfg_p if cfg_p.is_absolute() else (Path(__file__).resolve().parent / cfg_p).resolve()
    with open(config_path) as f:
        config = json.load(f)

    data_cfg = config["data"]
    sequence_length = data_cfg["sequence_length"]
    stride = data_cfg["stride"]
    landmark_indices = data_cfg.get("use_landmarks_indices")

    print("=" * 60)
    print("Veri Hazırlama - LSTM Eğitim Seti")
    print("=" * 60)
    print(f"Sequence uzunluğu: {sequence_length}")
    print(f"Stride: {stride}")
    print(f"Kullanılan landmark sayısı: {len(landmark_indices)}")

    # PoseDetector
    pose_cfg = config["pose_detection"]
    pose_detector = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=args.model_complexity,
        landmark_indices=landmark_indices
    )

    # Verileri işle
    start_time = time.time()

    # Absolute path verilmişse direkt kullan, yoksa script konumuna göre çöz
    src_dir = Path(__file__).resolve().parent

    def resolve_path(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (src_dir / pp).resolve()

    falls_path = resolve_path(args.falls)
    normal_path = resolve_path(args.normal)
    out_path = resolve_path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    fall_seqs, fall_labels, fall_sources = process_folder(
        falls_path, 1, pose_detector, sequence_length, stride
    )
    normal_seqs, normal_labels, normal_sources = process_folder(
        normal_path, 0, pose_detector, sequence_length, stride
    )

    pose_detector.close()

    # Birleştir
    all_sequences = fall_seqs + normal_seqs
    if not all_sequences:
        print("\n❌ Hiç sequence üretilemedi! Veri klasörünü kontrol edin.")
        return 1

    X = np.concatenate(all_sequences, axis=0)
    y = np.array(fall_labels + normal_labels, dtype=np.int32)
    sources = fall_sources + normal_sources

    elapsed = time.time() - start_time

    print(f"\n📊 Sonuçlar:")
    print(f"  Toplam sequence:  {len(X)}")
    print(f"  Sequence shape:   {X.shape}")
    print(f"  Falls:            {int((y==1).sum())}")
    print(f"  Normal:           {int((y==0).sum())}")
    print(f"  İşleme süresi:    {elapsed:.1f}s")

    # Kaydet
    np.save(out_path / "X.npy", X)
    np.save(out_path / "y.npy", y)
    with open(out_path / "sources.json", "w", encoding="utf-8") as f:
        json.dump({
            "sources": sources,
            "sequence_length": sequence_length,
            "feature_dim": X.shape[2],
            "landmark_indices": landmark_indices,
            "config": data_cfg
        }, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Kaydedildi:")
    print(f"  {out_path / 'X.npy'}  ({X.nbytes / 1e6:.1f} MB)")
    print(f"  {out_path / 'y.npy'}")
    print(f"  {out_path / 'sources.json'}")
    print(f"\nSonraki adım: python train.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
