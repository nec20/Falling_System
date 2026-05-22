"""
Güvenli Bölge Kalibrasyon Aracı (Yatak / Sandalye)
Kamera görüntüsünde yatak ve sandalye gibi "yatış normaldir" bölgelerini
fareyle dikdörtgen çizerek tanımlar. Bunları config.json'a kaydeder.

Kullanım:
    python calibrate_regions.py
    python calibrate_regions.py --camera 0
    python calibrate_regions.py --image room_snapshot.jpg

Kontroller:
    Sol tık + sürükle      : Dikdörtgen çiz
    Sol tık bırak          : İsim sor (yatak1, sandalye1, vs.)
    z                      : Son dikdörtgeni geri al
    c                      : Hepsini temizle
    s                      : config.json'a kaydet
    q                      : Çık (kaydetmeden)
"""

import sys
import io
import json
import argparse
from pathlib import Path
from typing import List, Dict

import cv2

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


class RegionCalibrator:
    """Mouse ile dikdörtgen çizdirme."""

    def __init__(self, frame, existing_regions: List[Dict] = None):
        self.frame = frame.copy()
        self.h, self.w = frame.shape[:2]
        self.regions = existing_regions or []
        self.drawing = False
        self.start_point = None
        self.current_box = None
        self.window_name = "Kalibrasyon - Yatak/Sandalye Bolgeleri"

    def _normalize(self, x: int, y: int) -> tuple:
        """Pixel → 0-1 normalize."""
        return (x / self.w, y / self.h)

    def _denormalize(self, nx: float, ny: float) -> tuple:
        """0-1 → pixel."""
        return (int(nx * self.w), int(ny * self.h))

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.current_box = (x, y, x, y)

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.current_box = (
                self.start_point[0], self.start_point[1], x, y
            )

        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x1, y1 = self.start_point
            x2, y2 = x, y

            # Normalize ve sırala
            xn1, yn1 = self._normalize(min(x1, x2), min(y1, y2))
            xn2, yn2 = self._normalize(max(x1, x2), max(y1, y2))

            # Çok küçükse iptal
            if (xn2 - xn1) < 0.05 or (yn2 - yn1) < 0.05:
                self.current_box = None
                return

            # İsim sor (terminal)
            print(f"\nYeni bölge: ({xn1:.2f}, {yn1:.2f}) → ({xn2:.2f}, {yn2:.2f})")
            print("İsim girin (örn: yatak1, sandalye_pencere) [boş = iptal]: ", end="", flush=True)
            name = input().strip()

            if name:
                self.regions.append({
                    "name": name,
                    "x1": xn1, "y1": yn1, "x2": xn2, "y2": yn2
                })
                print(f"  ✅ Eklendi: {name}")
            else:
                print("  ❌ İptal")

            self.current_box = None

    def _draw_overlay(self):
        """Tüm bölgeleri ve geçici kutuyu çiz."""
        display = self.frame.copy()

        # Mevcut bölgeler (yeşil)
        for region in self.regions:
            x1, y1 = self._denormalize(region["x1"], region["y1"])
            x2, y2 = self._denormalize(region["x2"], region["y2"])
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display, region["name"], (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Çizim halindeki kutu (sarı)
        if self.current_box is not None:
            x1, y1, x2, y2 = self.current_box
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # Yardım metni
        help_text = [
            "Sol tik + surukle: cizim | z: geri al | c: temizle",
            f"Bolge sayisi: {len(self.regions)} | s: kaydet | q: cikis"
        ]
        for i, line in enumerate(help_text):
            cv2.putText(display, line, (10, self.h - 35 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.putText(display, line, (10, self.h - 35 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(display, line, (10, self.h - 35 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)

        return display

    def run(self) -> bool:
        """
        Kalibrasyon UI'sını çalıştır.
        Returns: True = kaydet, False = iptal
        """
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._on_mouse)

        while True:
            display = self._draw_overlay()
            cv2.imshow(self.window_name, display)

            key = cv2.waitKey(20) & 0xFF
            if key == ord('q'):
                cv2.destroyAllWindows()
                return False
            elif key == ord('s'):
                cv2.destroyAllWindows()
                return True
            elif key == ord('z'):
                if self.regions:
                    removed = self.regions.pop()
                    print(f"  Geri alındı: {removed['name']}")
            elif key == ord('c'):
                self.regions.clear()
                print("  Tümü temizlendi")


def grab_frame_from_camera(camera_id: int = 0):
    """Kameradan tek bir snapshot al."""
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"❌ Kamera {camera_id} açılamadı")
        return None

    # Birkaç frame at (ışık ayarlansın)
    for _ in range(5):
        cap.read()

    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("❌ Frame okunamadı")
        return None
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0,
                        help="Kamera ID (varsayılan 0)")
    parser.add_argument("--image", default=None,
                        help="Kamera yerine resim dosyası kullan")
    parser.add_argument("--config", default="../config.json",
                        help="Config dosyası (kaydetmek için)")
    args = parser.parse_args()

    # Frame al
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"❌ Resim açılamadı: {args.image}")
            return 1
        print(f"✅ Resim yüklendi: {args.image}")
    else:
        print(f"📷 Kameradan snapshot alınıyor (id={args.camera})...")
        frame = grab_frame_from_camera(args.camera)
        if frame is None:
            return 1
        print("✅ Snapshot alındı")

    # Config'i yükle (mevcut bölgeleri al)
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    existing = config.get("fall_detection", {}).get("safe_regions", [])
    if existing:
        print(f"📌 Mevcut bölge sayısı: {len(existing)}")
        for r in existing:
            print(f"   - {r['name']}")

    print("\n--- KALIBRASYON BAŞLADI ---")
    print("Mouse ile yatak/sandalye bölgelerini çizin")
    print("'s' = kaydet | 'q' = iptal | 'z' = geri al | 'c' = temizle\n")

    calibrator = RegionCalibrator(frame, existing_regions=list(existing))
    save = calibrator.run()

    if not save:
        print("❌ Kaydedilmedi (iptal)")
        return 0

    # Config'e yaz
    config["fall_detection"]["safe_regions"] = calibrator.regions
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print(f"\n✅ {len(calibrator.regions)} bölge kaydedildi → {config_path}")
    for r in calibrator.regions:
        print(f"   - {r['name']}: ({r['x1']:.2f}, {r['y1']:.2f}) → ({r['x2']:.2f}, {r['y2']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
