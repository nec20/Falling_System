"""
URFD PNG sequence -> MP4 video dönüştürücü ve organizer.

URFD yapısı:
    UR_fall_detection_dataset_cam0_rgb/
        adl-01-cam0-rgb/*.png        ← normal aktivite
        adl-02-cam0-rgb/*.png
        ...
        fall-01-cam0-rgb/*.png       ← düşüş
        fall-02-cam0-rgb/*.png
        ...

Çıktı:
    data/falls/urfd_fall_01.mp4
    data/normal/urfd_adl_01.mp4
"""

import sys
import io
import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def convert_folder_to_mp4(folder: Path, output_path: Path, fps: int = 30) -> bool:
    """Bir PNG sequence klasörünü MP4 video'ya çevirir."""
    pngs = sorted(folder.glob("*.png"))
    if not pngs:
        return False

    # İlk frame'i oku boyutu al
    first = cv2.imread(str(pngs[0]))
    if first is None:
        return False
    h, w = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    if not writer.isOpened():
        return False

    for png in pngs:
        frame = cv2.imread(str(png))
        if frame is not None:
            writer.write(frame)

    writer.release()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urfd-root",
                        default="../data/external/UR_fall_detection_dataset_cam0_rgb",
                        help="URFD root klasörü (içinde adl-XX-cam0-rgb ve fall-XX-cam0-rgb)")
    parser.add_argument("--falls-out", default="../data/falls",
                        help="Düşüş videolarının yazılacağı klasör")
    parser.add_argument("--normal-out", default="../data/normal",
                        help="Normal videolarının yazılacağı klasör")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--prefix", default="urfd_",
                        help="Dosya isimlerine prefix ekle")
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    urfd_root = (src_dir / args.urfd_root).resolve() if not Path(args.urfd_root).is_absolute() else Path(args.urfd_root)
    falls_out = (src_dir / args.falls_out).resolve() if not Path(args.falls_out).is_absolute() else Path(args.falls_out)
    normal_out = (src_dir / args.normal_out).resolve() if not Path(args.normal_out).is_absolute() else Path(args.normal_out)

    falls_out.mkdir(parents=True, exist_ok=True)
    normal_out.mkdir(parents=True, exist_ok=True)

    if not urfd_root.exists():
        print(f"URFD klasörü bulunamadı: {urfd_root}")
        return 1

    # Alt klasörleri bul
    subfolders = [d for d in urfd_root.iterdir() if d.is_dir()]
    fall_folders = sorted([d for d in subfolders if d.name.startswith("fall-")])
    adl_folders = sorted([d for d in subfolders if d.name.startswith("adl-")])

    print(f"URFD root: {urfd_root}")
    print(f"  fall klasörleri: {len(fall_folders)}")
    print(f"  adl klasörleri:  {len(adl_folders)}")
    print(f"FPS: {args.fps}")
    print()

    # Falls
    print("[FALL] Dönüştürülüyor...")
    fall_ok = 0
    for folder in tqdm(fall_folders, desc="  falls", ncols=80):
        # "fall-01-cam0-rgb" -> "urfd_fall-01.mp4"
        name = folder.name.replace("-cam0-rgb", "")
        output = falls_out / f"{args.prefix}{name}.mp4"
        if convert_folder_to_mp4(folder, output, fps=args.fps):
            fall_ok += 1

    # Normal (ADL)
    print("\n[NORMAL] Dönüştürülüyor...")
    adl_ok = 0
    for folder in tqdm(adl_folders, desc="  normal", ncols=80):
        name = folder.name.replace("-cam0-rgb", "")
        output = normal_out / f"{args.prefix}{name}.mp4"
        if convert_folder_to_mp4(folder, output, fps=args.fps):
            adl_ok += 1

    print(f"\nSonuç:")
    print(f"  Fall:   {fall_ok}/{len(fall_folders)}")
    print(f"  Normal: {adl_ok}/{len(adl_folders)}")
    print(f"\nÇıktılar:")
    print(f"  {falls_out}")
    print(f"  {normal_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
