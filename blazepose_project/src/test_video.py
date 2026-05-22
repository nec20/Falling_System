"""
Video Dosyaları Üzerinde Toplu Test
Bir klasördeki tüm video dosyaları için düşme algılama performansını ölçer.

Kullanım:
    python test_video.py --falls ../data/falls --normal ../data/normal
"""

import cv2
import json
import os
import argparse
import sys
import io
import time
from pathlib import Path

# Windows cp1254 stdout için UTF-8 wrap
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_detector import PoseDetector
from angle_calculator import AngleCalculator
from fall_detector import FallDetector, FallState


def load_config(path: str = "../config.json"):
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_video(video_path: str, pose_detector, fall_detector, expected_label: str) -> dict:
    """Tek video üzerinde değerlendirme."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": "Açılamadı", "path": video_path}

    fall_detector.reset()

    total_frames = 0
    fall_frames = 0
    suspicious_frames = 0
    no_pose_frames = 0

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1

        landmarks, _ = pose_detector.process_frame(frame)

        if landmarks is None:
            no_pose_frames += 1
            features = None
        else:
            features = AngleCalculator.extract_features(landmarks)

        state, confidence, _ = fall_detector.detect(features)

        if state == FallState.FALL or state == FallState.LYING:
            fall_frames += 1
        elif state == FallState.SUSPICIOUS:
            suspicious_frames += 1

    cap.release()
    elapsed = time.time() - start_time

    # Karar: Video'da fall tespit edildi mi?
    fall_ratio = fall_frames / max(total_frames, 1)
    detected_fall = fall_ratio > 0.05  # %5'ten fazla frame'de fall = düşme videosu

    # Doğru tahmin mi?
    actual_is_fall = (expected_label == "fall")
    correct = (detected_fall == actual_is_fall)

    return {
        "path": os.path.basename(video_path),
        "expected": expected_label,
        "detected_fall": detected_fall,
        "correct": correct,
        "total_frames": total_frames,
        "fall_frames": fall_frames,
        "suspicious_frames": suspicious_frames,
        "no_pose_frames": no_pose_frames,
        "fall_ratio": fall_ratio,
        "processing_time_s": elapsed,
        "processing_fps": total_frames / elapsed if elapsed > 0 else 0
    }


def evaluate_folder(folder: str, label: str, pose_detector, fall_detector):
    """Klasördeki tüm video'ları değerlendir."""
    results = []
    extensions = (".mp4", ".avi", ".mov", ".mkv")

    if not os.path.isdir(folder):
        print(f"⚠️ Klasör bulunamadı: {folder}")
        return results

    videos = [f for f in os.listdir(folder) if f.lower().endswith(extensions)]
    print(f"\n📁 {folder} ({len(videos)} video, beklenen: {label})")
    print("-" * 70)

    for i, video_file in enumerate(videos, 1):
        video_path = os.path.join(folder, video_file)
        print(f"  [{i}/{len(videos)}] {video_file}...", end=" ", flush=True)

        result = evaluate_video(video_path, pose_detector, fall_detector, label)

        if "error" in result:
            print(f"❌ {result['error']}")
            continue

        status = "✅" if result["correct"] else "❌"
        print(f"{status} {result['fall_ratio']:.1%} fall, "
              f"{result['processing_fps']:.1f} FPS")
        results.append(result)

    return results


def print_summary(all_results):
    """Genel performans özeti yazdır."""
    if not all_results:
        print("\n⚠️ Sonuç yok!")
        return

    total = len(all_results)
    correct = sum(1 for r in all_results if r["correct"])

    # Confusion matrix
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
    print("📊 GENEL SONUÇLAR")
    print("=" * 70)
    print(f"\nToplam Video: {total}")
    print(f"Doğru Tahmin: {correct}/{total} ({accuracy:.1%})")

    print(f"\n📈 Confusion Matrix:")
    print(f"               Tahmin: Fall    Tahmin: Normal")
    print(f"  Gerçek Fall:    {tp:3d} (TP)       {fn:3d} (FN)")
    print(f"  Gerçek Normal:  {fp:3d} (FP)       {tn:3d} (TN)")

    print(f"\n📊 Metrikler:")
    print(f"  Accuracy:  {accuracy:.2%}")
    print(f"  Precision: {precision:.2%}")
    print(f"  Recall:    {recall:.2%}")
    print(f"  F1 Score:  {f1:.2%}")

    print(f"\n⚡ Performans:")
    print(f"  Ortalama İşleme Hızı: {avg_fps:.1f} FPS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--falls", default="../data/falls", help="Düşme videoları klasörü")
    parser.add_argument("--normal", default="../data/normal", help="Normal aktivite videoları klasörü")
    args = parser.parse_args()

    config = load_config()

    # Detector'ları başlat
    pose_detector = PoseDetector(
        min_detection_confidence=config["pose_detection"]["min_detection_confidence"],
        min_tracking_confidence=config["pose_detection"]["min_tracking_confidence"],
        model_complexity=config["pose_detection"]["model_complexity"]
    )
    fall_detector = FallDetector(config["fall_detection"])

    all_results = []

    # Düşme videoları
    all_results.extend(
        evaluate_folder(args.falls, "fall", pose_detector, fall_detector)
    )

    # Normal videolar
    all_results.extend(
        evaluate_folder(args.normal, "normal", pose_detector, fall_detector)
    )

    print_summary(all_results)
    pose_detector.close()

    # JSON olarak kaydet
    output_path = "test_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Detaylı sonuçlar: {output_path}")


if __name__ == "__main__":
    main()
