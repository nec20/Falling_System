"""
Video Dataset Üzerinde LSTM Toplu Performans Testi
data/falls/ ve data/normal/ klasörlerindeki tüm videolarda model performansı.

Kullanım:
    python test_video.py
    python test_video.py --tflite
"""

import sys
import os
import io
import json
import argparse
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from tqdm import tqdm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_detector import PoseDetector
from inference import LSTMFallDetector, FallState


def evaluate_video(video_path: Path, pose_detector, lstm_detector, expected_label: int) -> dict:
    """Tek video üzerinde değerlendirme."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": "Açılamadı"}

    lstm_detector.reset()

    fall_frames = 0
    total_frames = 0
    probabilities = []
    no_pose = 0
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1
        landmarks, _ = pose_detector.process_frame(frame)
        if landmarks is None:
            no_pose += 1
        feature_vec = pose_detector.extract_feature_vector(landmarks)

        state, prob, _ = lstm_detector.process_feature(feature_vec)
        probabilities.append(prob)

        if state == FallState.FALL:
            fall_frames += 1

    cap.release()
    elapsed = time.time() - start

    fall_ratio = fall_frames / max(total_frames, 1)
    detected = fall_ratio > 0.05  # %5 üzeri = düşme

    actual_is_fall = (expected_label == 1)
    correct = (detected == actual_is_fall)

    return {
        "path": video_path.name,
        "expected": "fall" if actual_is_fall else "normal",
        "detected_fall": detected,
        "correct": correct,
        "total_frames": total_frames,
        "fall_frames": fall_frames,
        "fall_ratio": fall_ratio,
        "max_probability": max(probabilities) if probabilities else 0,
        "avg_probability": sum(probabilities) / max(len(probabilities), 1),
        "no_pose_frames": no_pose,
        "processing_time_s": elapsed,
        "processing_fps": total_frames / elapsed if elapsed > 0 else 0
    }


def evaluate_folder(folder: Path, label: int, pose_detector, lstm_detector):
    """Klasördeki tüm videoları değerlendir."""
    extensions = (".mp4", ".avi", ".mov", ".mkv")
    if not folder.exists():
        print(f"  Klasör yok: {folder}")
        return []

    videos = sorted([f for f in folder.iterdir() if f.suffix.lower() in extensions])
    label_name = "FALL" if label == 1 else "NORMAL"
    print(f"\n📁 {folder.name}/ ({len(videos)} video, beklenen: {label_name})")
    print("-" * 70)

    results = []
    for video in tqdm(videos, desc=f"  {label_name}", ncols=80):
        result = evaluate_video(video, pose_detector, lstm_detector, label)
        if "error" in result:
            tqdm.write(f"  ❌ {video.name}: {result['error']}")
            continue
        results.append(result)
        status = "✅" if result["correct"] else "❌"
        tqdm.write(f"  {status} {video.name}: {result['fall_ratio']:.1%} fall, "
                    f"max_prob={result['max_probability']:.2f}, "
                    f"{result['processing_fps']:.1f} FPS")
    return results


def print_summary(all_results):
    if not all_results:
        print("\n⚠️ Sonuç yok!")
        return

    total = len(all_results)
    correct = sum(1 for r in all_results if r["correct"])

    tp = sum(1 for r in all_results if r["expected"] == "fall" and r["detected_fall"])
    fn = sum(1 for r in all_results if r["expected"] == "fall" and not r["detected_fall"])
    fp = sum(1 for r in all_results if r["expected"] == "normal" and r["detected_fall"])
    tn = sum(1 for r in all_results if r["expected"] == "normal" and not r["detected_fall"])

    accuracy = correct / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 0.0001)
    avg_fps = sum(r["processing_fps"] for r in all_results) / total

    print("\n" + "=" * 70)
    print("📊 GENEL SONUÇLAR (LSTM)")
    print("=" * 70)
    print(f"\nToplam Video: {total}")
    print(f"Doğru Tahmin: {correct}/{total} ({accuracy:.1%})")
    print(f"\nConfusion Matrix:")
    print(f"                 Tahmin: Fall    Tahmin: Normal")
    print(f"  Gerçek Fall:     {tp:3d} (TP)        {fn:3d} (FN)")
    print(f"  Gerçek Normal:   {fp:3d} (FP)        {tn:3d} (TN)")
    print(f"\nMetrikler:")
    print(f"  Accuracy:  {accuracy:.2%}")
    print(f"  Precision: {precision:.2%}")
    print(f"  Recall:    {recall:.2%}")
    print(f"  F1 Score:  {f1:.2%}")
    print(f"\nPerformans:")
    print(f"  Ortalama FPS: {avg_fps:.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--falls", default="../data/falls")
    parser.add_argument("--normal", default="../data/normal")
    parser.add_argument("--config", default="../config.json")
    parser.add_argument("--model", default=None)
    parser.add_argument("--scaler", default=None)
    parser.add_argument("--torchscript", action="store_true",
                        help="TorchScript model dosyası kullan")
    parser.add_argument("--output", default="test_results_lstm.json")
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    with open(src_dir / args.config) as f:
        config = json.load(f)

    inf_cfg = config["inference"]
    data_cfg = config["data"]
    pose_cfg = config["pose_detection"]

    model_path = args.model or (
        str(src_dir.parent / inf_cfg.get("torchscript_model_path", "models/best_model.torchscript"))
        if args.torchscript
        else str(src_dir.parent / inf_cfg["model_path"])
    )
    scaler_path = args.scaler or str(src_dir.parent / inf_cfg["scaler_path"])

    if not Path(model_path).exists():
        print(f"❌ Model bulunamadı: {model_path}")
        print("   Önce eğitim yapın: python train.py")
        return 1

    print("=" * 60)
    print("LSTM Toplu Performans Testi")
    print("=" * 60)
    print(f"Model: {model_path}")

    pose_detector = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=pose_cfg["model_complexity"],
        landmark_indices=data_cfg.get("use_landmarks_indices")
    )

    lstm_detector = LSTMFallDetector(
        model_path=model_path,
        scaler_path=scaler_path,
        sequence_length=data_cfg["sequence_length"],
        confidence_threshold=inf_cfg["confidence_threshold"],
        vote_window=inf_cfg["vote_window"],
        vote_threshold=inf_cfg["vote_threshold"],
    )

    all_results = []
    all_results.extend(
        evaluate_folder(src_dir / args.falls, 1, pose_detector, lstm_detector)
    )
    all_results.extend(
        evaluate_folder(src_dir / args.normal, 0, pose_detector, lstm_detector)
    )

    pose_detector.close()
    print_summary(all_results)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Detaylar: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
