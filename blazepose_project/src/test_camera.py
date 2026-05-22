"""
Kamera Testi
Kameranın çalışıp çalışmadığını ve MediaPipe'in landmarks çıkarabildiğini doğrular.

Kullanım:
    python test_camera.py
    python test_camera.py --camera 1   # Farklı kamera için
"""

import cv2
import argparse
import time
import sys
from pathlib import Path

# Proje modüllerini import edebilmek için
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_detector import PoseDetector


def test_camera(camera_id: int = 0):
    """Kamerayı aç ve canlı görüntüyle MediaPipe testi yap."""

    print(f"[1/3] Kamera {camera_id} açılıyor...")
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"❌ HATA: Kamera {camera_id} açılamadı!")
        print("   - Kamera bağlı mı?")
        print("   - Başka bir uygulama kullanıyor olabilir mi?")
        print("   - Linux'ta: sudo chmod 666 /dev/video0")
        return False

    ret, frame = cap.read()
    if not ret:
        print("❌ HATA: Frame okunamadı!")
        cap.release()
        return False

    h, w = frame.shape[:2]
    print(f"✅ Kamera açıldı: {w}x{h}")

    print("\n[2/3] MediaPipe Pose hazırlanıyor...")
    try:
        detector = PoseDetector(model_complexity=1)
        print("✅ MediaPipe Pose hazır")
    except Exception as e:
        print(f"❌ MediaPipe hatası: {e}")
        cap.release()
        return False

    print("\n[3/3] Canlı test başlıyor (q = çık, s = screenshot)")
    print("-" * 50)

    frame_count = 0
    detection_count = 0
    fps_buffer = []
    last_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # FPS
        now = time.time()
        dt = now - last_time
        last_time = now
        fps = 1.0 / dt if dt > 0 else 0
        fps_buffer.append(fps)
        if len(fps_buffer) > 30:
            fps_buffer.pop(0)
        avg_fps = sum(fps_buffer) / len(fps_buffer)

        # Pose tespiti
        landmarks, results = detector.process_frame(frame)
        frame_count += 1

        if landmarks is not None:
            detection_count += 1
            frame = detector.draw_landmarks(frame, results)
            visible = detector.get_visible_landmarks_count(landmarks)
            valid = detector.is_pose_valid(landmarks)

            status_color = (0, 255, 0) if valid else (0, 165, 255)
            status_text = f"OK ({visible}/33 visible)" if valid else f"WEAK ({visible}/33)"
        else:
            status_color = (0, 0, 255)
            status_text = "NO POSE"

        # Overlay
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, status_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"Frames: {frame_count} | Detected: {detection_count}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Camera Test - MediaPipe", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"test_screenshot_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            print(f"📸 Screenshot kaydedildi: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

    # Özet
    print("-" * 50)
    print(f"\n📊 Test Sonuçları:")
    print(f"   Toplam frame:         {frame_count}")
    print(f"   Pose tespit edilen:   {detection_count}")
    print(f"   Tespit oranı:         {detection_count/max(frame_count,1)*100:.1f}%")
    print(f"   Ortalama FPS:         {sum(fps_buffer)/max(len(fps_buffer),1):.1f}")

    if detection_count > 0 and avg_fps > 10:
        print("\n✅ Sistem hazır! main.py'yi çalıştırabilirsiniz.")
        return True
    else:
        print("\n⚠️ Uyarı: Düşük performans veya tespit oranı")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="Kamera ID")
    args = parser.parse_args()

    success = test_camera(args.camera)
    sys.exit(0 if success else 1)
