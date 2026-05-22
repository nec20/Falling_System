"""
Eşik Değer Optimizasyonu
Test verileri üzerinde grid search yaparak en iyi eşik değerlerini bulur.

Kullanım:
    python tune_thresholds.py --falls ../data/falls --normal ../data/normal
"""

import cv2
import json
import os
import argparse
import sys
import itertools
from pathlib import Path
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_detector import PoseDetector
from angle_calculator import AngleCalculator
from fall_detector import FallDetector, FallState


def extract_features_from_videos(folder: str, label: int, pose_detector):
    """
    Bir klasördeki videolardan özellikleri çıkar.
    İşlemden sadece bir kez yapılır, sonra tüm eşik kombinasyonları için kullanılır.

    Returns:
        List of (features_list, label) tuples - her video bir entry
    """
    extensions = (".mp4", ".avi", ".mov", ".mkv")
    if not os.path.isdir(folder):
        return []

    videos = [f for f in os.listdir(folder) if f.lower().endswith(extensions)]
    video_features = []

    print(f"\n📁 Özellik çıkarma: {folder} ({len(videos)} video, label={label})")

    for i, video_file in enumerate(videos, 1):
        video_path = os.path.join(folder, video_file)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            continue

        features_list = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            landmarks, _ = pose_detector.process_frame(frame)
            if landmarks is not None:
                features = AngleCalculator.extract_features(landmarks)
                features_list.append(features)
            else:
                features_list.append(None)

        cap.release()
        video_features.append({
            "filename": video_file,
            "features": features_list,
            "label": label
        })
        print(f"  [{i}/{len(videos)}] {video_file}: {len(features_list)} frame")

    return video_features


def evaluate_thresholds(video_features, threshold_config: dict) -> dict:
    """Verilen eşik konfigürasyonu ile değerlendirme yap."""
    detector = FallDetector(threshold_config)

    correct = 0
    tp = fn = fp = tn = 0

    for video in video_features:
        detector.reset()
        fall_frame_count = 0
        total = 0

        for features in video["features"]:
            state, _, _ = detector.detect(features)
            total += 1
            if state in (FallState.FALL, FallState.LYING):
                fall_frame_count += 1

        # Karar
        fall_ratio = fall_frame_count / max(total, 1)
        detected = 1 if fall_ratio > 0.05 else 0
        expected = video["label"]

        if detected == expected:
            correct += 1

        if expected == 1 and detected == 1: tp += 1
        elif expected == 1 and detected == 0: fn += 1
        elif expected == 0 and detected == 1: fp += 1
        else: tn += 1

    total = len(video_features)
    accuracy = correct / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 0.0001)

    return {
        "config": threshold_config,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn
    }


def grid_search(video_features, base_config: dict):
    """Eşik değerleri için grid search."""

    # Aranacak parametre uzayı
    param_grid = {
        "shoulder_angle_threshold": [35, 40, 45, 50, 55],
        "height_threshold": [0.4, 0.5, 0.6, 0.7],
        "vertical_velocity_threshold": [0.10, 0.15, 0.20, 0.25],
        "consecutive_fall_frames": [3, 5, 7, 10],
    }

    print(f"\n🔍 Grid Search başladı...")
    total_combinations = 1
    for v in param_grid.values():
        total_combinations *= len(v)
    print(f"   Toplam kombinasyon: {total_combinations}")

    best_result = None
    all_results = []

    keys = list(param_grid.keys())
    values = list(param_grid.values())

    for i, combo in enumerate(itertools.product(*values), 1):
        config = deepcopy(base_config)
        for k, v in zip(keys, combo):
            config[k] = v

        result = evaluate_thresholds(video_features, config)
        all_results.append(result)

        if best_result is None or result["f1"] > best_result["f1"]:
            best_result = result
            print(f"  [{i}/{total_combinations}] ⭐ Yeni en iyi! "
                  f"F1={result['f1']:.3f}, Acc={result['accuracy']:.3f}")
        elif i % 20 == 0:
            print(f"  [{i}/{total_combinations}] ...")

    return best_result, all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--falls", default="../data/falls")
    parser.add_argument("--normal", default="../data/normal")
    parser.add_argument("--config", default="../config.json")
    args = parser.parse_args()

    # Config yükle
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    pose_detector = PoseDetector(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1
    )

    print("=" * 60)
    print("Eşik Değer Optimizasyonu")
    print("=" * 60)

    # Özellikleri bir kez çıkar
    print("\n[1/2] Tüm videolardan özellikler çıkarılıyor...")
    video_features = []
    video_features.extend(extract_features_from_videos(args.falls, 1, pose_detector))
    video_features.extend(extract_features_from_videos(args.normal, 0, pose_detector))

    pose_detector.close()

    if not video_features:
        print("❌ Hiç video bulunamadı!")
        return

    print(f"\n   Toplam: {len(video_features)} video işlendi")

    # Grid search
    print("\n[2/2] Grid Search ile en iyi eşikler aranıyor...")
    best, all_results = grid_search(video_features, config["fall_detection"])

    # Sonuçları yazdır
    print("\n" + "=" * 60)
    print("🏆 EN İYİ SONUÇ")
    print("=" * 60)
    print(f"\nAccuracy:  {best['accuracy']:.2%}")
    print(f"Precision: {best['precision']:.2%}")
    print(f"Recall:    {best['recall']:.2%}")
    print(f"F1 Score:  {best['f1']:.2%}")

    print(f"\nConfusion Matrix:")
    print(f"  TP: {best['tp']}, FN: {best['fn']}")
    print(f"  FP: {best['fp']}, TN: {best['tn']}")

    print(f"\nÖnerilen Eşik Değerleri:")
    for key, value in best["config"].items():
        print(f"  {key}: {value}")

    # config.json'u güncelle
    response = input("\nconfig.json'u bu değerlerle güncelle? (e/h): ")
    if response.lower() in ("e", "y", "yes"):
        config["fall_detection"].update(best["config"])
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
        print(f"✅ config.json güncellendi")

    # Tüm sonuçları kaydet
    output_path = "tuning_results.json"
    with open(output_path, "w") as f:
        json.dump({
            "best": best,
            "top_10": sorted(all_results, key=lambda x: -x["f1"])[:10]
        }, f, indent=2)
    print(f"💾 Detaylar: {output_path}")


if __name__ == "__main__":
    main()
