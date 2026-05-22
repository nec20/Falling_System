"""
Hybrid Test — BlazePose + LSTM Ensemble Held-Out Değerlendirme.

İki sistem de FALL → ALARM (yüksek precision)
Tek sistem FALL    → WARNING (gözle)
Hiçbiri FALL       → NORMAL

Kullanım:
    python test_hybrid.py --falls ../data/heldout/falls --normal ../data/heldout/normal
"""

import sys
import os
import io
import json
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_detector import PoseDetector
from inference import LSTMFallDetector
from hybrid_detector import HybridFallDetector, HybridState


def evaluate_video(video_path: Path, pose33_extractor, hybrid, expected_is_fall: bool) -> dict:
    """Tek video: hybrid sistem ile değerlendir."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": "Açılamadı"}

    hybrid.reset()

    confirmed_frames = 0
    warning_frames = 0
    total = 0
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total += 1

        # MediaPipe'tan ham 33 landmark (BlazePose için)
        landmarks_13, results = pose33_extractor.process_frame(frame)

        # BlazePose'un ihtiyacı: tüm 33 landmark
        if results.pose_landmarks is not None:
            all_33 = np.array([
                [lm.x, lm.y, lm.z, lm.visibility]
                for lm in results.pose_landmarks.landmark
            ], dtype=np.float32)
        else:
            all_33 = None

        # LSTM için 13 landmark + derived feature vec
        feature_vec = pose33_extractor.extract_feature_vector(landmarks_13)

        state, score, _ = hybrid.process(all_33, feature_vec)

        if state == HybridState.CONFIRMED_FALL:
            confirmed_frames += 1
        elif state == HybridState.WARNING:
            warning_frames += 1

    cap.release()
    elapsed = time.time() - start

    confirmed_ratio = confirmed_frames / max(total, 1)
    warning_ratio = warning_frames / max(total, 1)

    # Karar: hem CONFIRMED_FALL hem WARNING birikimi düşmeyi gösteriyor
    # Strict mode: sadece CONFIRMED %5'in üzerinde olursa alarm
    detected_strict = confirmed_ratio > 0.05
    # Loose mode: CONFIRMED veya WARNING toplamı %15+ olursa alarm
    detected_loose = (confirmed_ratio + warning_ratio) > 0.15

    return {
        "video": video_path.name,
        "expected": "fall" if expected_is_fall else "normal",
        "total_frames": total,
        "confirmed_frames": confirmed_frames,
        "warning_frames": warning_frames,
        "confirmed_ratio": confirmed_ratio,
        "warning_ratio": warning_ratio,
        "detected_strict": detected_strict,
        "detected_loose": detected_loose,
        "fps": total / elapsed if elapsed > 0 else 0,
    }


def evaluate_folder(folder: Path, label: int, pose, hybrid):
    extensions = (".mp4", ".avi", ".mov", ".mkv")
    if not folder.exists():
        return []
    videos = sorted([f for f in folder.iterdir() if f.suffix.lower() in extensions])
    expected_is_fall = (label == 1)
    label_name = "FALL" if expected_is_fall else "NORMAL"
    print(f"\n[{label_name}] {len(videos)} video — {folder}")

    results = []
    for v in tqdm(videos, desc=f"  {label_name}", ncols=80):
        r = evaluate_video(v, pose, hybrid, expected_is_fall)
        if "error" in r:
            continue
        results.append(r)
        tqdm.write(f"  {v.name}: confirmed={r['confirmed_ratio']:.1%} "
                   f"warning={r['warning_ratio']:.1%} fps={r['fps']:.1f}")
    return results


def print_summary(results, decision_key: str, mode_label: str):
    total = len(results)
    if total == 0:
        return
    correct = sum(1 for r in results if (r[decision_key] == (r["expected"] == "fall")))

    tp = sum(1 for r in results if r[decision_key] and r["expected"] == "fall")
    fn = sum(1 for r in results if not r[decision_key] and r["expected"] == "fall")
    fp = sum(1 for r in results if r[decision_key] and r["expected"] == "normal")
    tn = sum(1 for r in results if not r[decision_key] and r["expected"] == "normal")

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)

    print(f"\n[{mode_label}]")
    print(f"  Toplam: {total} | Doğru: {correct}/{total} ({correct/total:.1%})")
    print(f"  Matrix: TP={tp} FN={fn} FP={fp} TN={tn}")
    print(f"  Accuracy:  {correct/total:.2%}")
    print(f"  Precision: {precision:.2%}")
    print(f"  Recall:    {recall:.2%}")
    print(f"  F1:        {f1:.2%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--falls", default="../data/heldout/falls")
    parser.add_argument("--normal", default="../data/heldout/normal")
    parser.add_argument("--lstm-config", default="../config.json")
    parser.add_argument("--blaze-config",
                        default="../../blazepose_project/config.json")
    parser.add_argument("--output", default="../test_hybrid_results.json")
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent

    # LSTM config
    with open(src_dir / args.lstm_config) as f:
        lstm_cfg = json.load(f)

    # BlazePose config
    blaze_path = (src_dir / args.blaze_config).resolve()
    with open(blaze_path) as f:
        blaze_cfg = json.load(f)

    inf_cfg = lstm_cfg["inference"]
    data_cfg = lstm_cfg["data"]
    pose_cfg = lstm_cfg["pose_detection"]

    pose = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=pose_cfg["model_complexity"],
        landmark_indices=data_cfg.get("use_landmarks_indices"),
    )

    lstm = LSTMFallDetector(
        model_path=str(src_dir.parent / inf_cfg["model_path"]),
        scaler_path=str(src_dir.parent / inf_cfg["scaler_path"]),
        sequence_length=data_cfg["sequence_length"],
        confidence_threshold=inf_cfg["confidence_threshold"],
        vote_window=inf_cfg["vote_window"],
        vote_threshold=inf_cfg["vote_threshold"],
        confirmation_seconds=0.0,  # test_video için disable (kısa videolar)
    )

    hybrid = HybridFallDetector(lstm, blaze_cfg["fall_detection"])

    print("=" * 60)
    print("HYBRID (BlazePose + LSTM) Held-Out Test")
    print("=" * 60)

    all_results = []
    all_results.extend(evaluate_folder(Path(args.falls), 1, pose, hybrid))
    all_results.extend(evaluate_folder(Path(args.normal), 0, pose, hybrid))

    pose.close()

    print("\n" + "=" * 60)
    print("SONUÇLAR")
    print("=" * 60)
    print_summary(all_results, "detected_strict",
                  "STRICT: Yalnız her iki sistem de FALL")
    print_summary(all_results, "detected_loose",
                  "LOOSE:  Birleşik CONFIRMED + WARNING > %15")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetay: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
