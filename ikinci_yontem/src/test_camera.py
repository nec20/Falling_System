"""
Kamera + LSTM Hızlı Doğrulama
Modelin yüklenip yüklenmediğini, kameranın çalıştığını test eder.

Kullanım:
    python test_camera.py
"""

import sys
import os
import io
import json
import time
from pathlib import Path

import cv2

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_detector import PoseDetector
from inference import LSTMFallDetector, FallState


def main():
    src_dir = Path(__file__).resolve().parent
    with open(src_dir / "../config.json") as f:
        config = json.load(f)

    inf_cfg = config["inference"]
    data_cfg = config["data"]
    pose_cfg = config["pose_detection"]
    cam_cfg = config["camera"]

    model_path = src_dir.parent / inf_cfg["model_path"]
    scaler_path = src_dir.parent / inf_cfg["scaler_path"]

    print("=" * 60)
    print("LSTM Kamera Testi")
    print("=" * 60)

    # 1. Model kontrol
    print(f"\n[1/4] Model dosyaları kontrol ediliyor...")
    if not model_path.exists():
        print(f"  ❌ Model yok: {model_path}")
        print(f"     Önce eğitim yapın: python train.py")
        return 1
    if not scaler_path.exists():
        print(f"  ❌ Scaler yok: {scaler_path}")
        return 1
    print(f"  ✅ Model:  {model_path}")
    print(f"  ✅ Scaler: {scaler_path}")

    # 2. Modeli yükle
    print(f"\n[2/4] Model yükleniyor...")
    try:
        detector = LSTMFallDetector(
            model_path=str(model_path),
            scaler_path=str(scaler_path),
            sequence_length=data_cfg["sequence_length"],
            confidence_threshold=inf_cfg["confidence_threshold"],
            vote_window=inf_cfg["vote_window"],
            vote_threshold=inf_cfg["vote_threshold"]
        )
        print("  ✅ LSTM modeli yüklendi")
    except Exception as e:
        print(f"  ❌ Model yükleme hatası: {e}")
        return 1

    # 3. Kamera
    print(f"\n[3/4] Kamera açılıyor (id={cam_cfg['id']})...")
    cap = cv2.VideoCapture(cam_cfg["id"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    if not cap.isOpened():
        print("  ❌ Kamera açılamadı")
        return 1
    ret, frame = cap.read()
    if not ret:
        print("  ❌ Frame okunamadı")
        cap.release()
        return 1
    print(f"  ✅ Kamera açıldı: {frame.shape[1]}x{frame.shape[0]}")

    pose_detector = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=pose_cfg["model_complexity"],
        landmark_indices=data_cfg.get("use_landmarks_indices")
    )

    # 4. Canlı test
    print(f"\n[4/4] Canlı test (q = çık)")
    print("-" * 60)

    fps_buf = []
    last = time.time()
    frame_count = 0
    pose_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        now = time.time()
        dt = now - last
        last = now
        fps = 1.0 / dt if dt > 0 else 0
        fps_buf.append(fps)
        if len(fps_buf) > 30:
            fps_buf.pop(0)
        avg_fps = sum(fps_buf) / len(fps_buf)

        landmarks, results = pose_detector.process_frame(frame)
        if landmarks is not None:
            pose_count += 1
        feature = pose_detector.extract_feature_vector(landmarks)

        frame = pose_detector.draw_landmarks(frame, results)
        state, prob, info = detector.process_feature(feature)

        # Overlay
        color = (0, 255, 0) if state == FallState.NORMAL else (
            (0, 0, 255) if state == FallState.FALL else (0, 165, 255)
        )
        cv2.putText(frame, f"{state.value} ({prob:.1%})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Buffer: {info.get('buffer_fill', 0)}/{data_cfg['sequence_length']}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("LSTM Camera Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose_detector.close()

    print("-" * 60)
    print(f"\n📊 Sonuç:")
    print(f"  Frame: {frame_count}")
    print(f"  Pose tespit: {pose_count} ({pose_count/max(frame_count,1)*100:.1f}%)")
    print(f"  Ortalama FPS: {sum(fps_buf)/max(len(fps_buf),1):.1f}")
    print(f"\n  ✅ Sistem hazır - main.py'yi çalıştırabilirsiniz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
