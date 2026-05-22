"""
Video Player - Kamera Testi İçin
Bir video dosyasını tam ekran oynatır.
İkinci bir cihazın kamerasını bu ekrana doğrultarak end-to-end test yapabilirsiniz.

Kullanım:
    python video_player.py ../data/falls/test1.mp4
    python video_player.py ../data/falls/test1.mp4 --loop
    python video_player.py ../data/falls/test1.mp4 --fullscreen
"""

import cv2
import argparse
import time
import sys
from pathlib import Path


def play_video(video_path: str,
               loop: bool = False,
               fullscreen: bool = False,
               speed: float = 1.0,
               countdown: int = 3):
    """
    Videoyu pencerede oynat.

    Args:
        video_path: Video dosyası yolu
        loop: Video bittiğinde baştan başlatsın mı?
        fullscreen: Tam ekran modu (kamera çekimi için ideal)
        speed: Oynatma hızı (1.0 = normal)
        countdown: Başlamadan önce geri sayım (saniye)
    """
    if not Path(video_path).exists():
        print(f"❌ Dosya bulunamadı: {video_path}")
        return False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Video açılamadı: {video_path}")
        return False

    # Video bilgileri
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps

    print(f"\n📹 Video: {video_path}")
    print(f"   Boyut:  {width}x{height}")
    print(f"   FPS:    {fps:.1f}")
    print(f"   Süre:   {duration_sec:.1f}s ({total_frames} frame)")
    print(f"   Hız:    {speed}x")

    window_name = "Video Player (Kamera için)"
    cv2.namedWindow(window_name,
                    cv2.WINDOW_NORMAL if not fullscreen else cv2.WND_PROP_FULLSCREEN)

    if fullscreen:
        cv2.setWindowProperty(window_name,
                              cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

    # Geri sayım - kamerayı hazırlayın
    if countdown > 0:
        print(f"\n⏱️  {countdown} saniye geri sayım (kamerayı hazırlayın)...")
        for i in range(countdown, 0, -1):
            ret, frame = cap.read()
            if ret:
                # İlk frame'i göster, üzerine geri sayım yaz
                display = frame.copy()
                h, w = display.shape[:2]

                # Yarı saydam overlay
                overlay = display.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)

                # Geri sayım yazısı
                text = str(i)
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 8
                thickness = 12
                (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                tx = (w - tw) // 2
                ty = (h + th) // 2
                cv2.putText(display, text, (tx, ty), font, scale,
                            (255, 255, 255), thickness)
                cv2.putText(display, "Kamerayi ekrana cevirin",
                            (10, h - 30), font, 1, (255, 255, 255), 2)

                cv2.imshow(window_name, display)
                cv2.waitKey(1000)
            print(f"   {i}...")

        # Videoyu başa sar
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("\n▶️  Oynatma başladı")
    print("   q = Çık | r = Tekrar | p = Duraklat | + - hız")

    frame_delay = int(1000 / (fps * speed))
    paused = False
    loop_count = 0
    start_time = time.time()

    while True:
        if not paused:
            ret, frame = cap.read()

            if not ret:
                if loop:
                    loop_count += 1
                    print(f"   Tekrar (#{loop_count})")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            # Bilgi overlay (üst-sol)
            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            elapsed = time.time() - start_time
            cv2.putText(frame, f"Frame: {current_frame}/{total_frames}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2)
            cv2.putText(frame, f"Sure: {elapsed:.1f}s",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2)

            cv2.imshow(window_name, frame)

        key = cv2.waitKey(frame_delay if not paused else 30) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print(f"   {'⏸  Duraklatıldı' if paused else '▶  Devam'}")
        elif key == ord('r'):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            start_time = time.time()
            print("   ⏮  Baştan")
        elif key == ord('+') or key == ord('='):
            speed = min(speed * 1.25, 4.0)
            frame_delay = int(1000 / (fps * speed))
            print(f"   ⏩ Hız: {speed:.2f}x")
        elif key == ord('-') or key == ord('_'):
            speed = max(speed / 1.25, 0.25)
            frame_delay = int(1000 / (fps * speed))
            print(f"   ⏪ Hız: {speed:.2f}x")

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Oynatma sona erdi")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Test videosunu kameraya gösterme",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnek Kullanım:
  1) Tek bilgisayar ile test (telefonu kamera olarak kullan):
     python video_player.py ../data/falls/test.mp4 --fullscreen

  2) Looping ile sürekli test:
     python video_player.py ../data/falls/test.mp4 --loop --fullscreen

  3) Yavaş motion test:
     python video_player.py ../data/falls/test.mp4 --speed 0.5
        """
    )
    parser.add_argument("video", help="Video dosyası yolu")
    parser.add_argument("--loop", action="store_true",
                        help="Video bittiğinde tekrarla")
    parser.add_argument("--fullscreen", action="store_true",
                        help="Tam ekran (kamera çekimi için)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Oynatma hızı (varsayılan: 1.0)")
    parser.add_argument("--no-countdown", action="store_true",
                        help="Geri sayımı atla")

    args = parser.parse_args()

    countdown = 0 if args.no_countdown else 3
    success = play_video(args.video, args.loop, args.fullscreen,
                          args.speed, countdown)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
