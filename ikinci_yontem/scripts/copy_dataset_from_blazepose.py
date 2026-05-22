"""
blazepose_project/data/ klasöründeki videoları ikinci_yontem/data/'ya kopyalar.
Aynı dataset'i tekrar indirmeye gerek kalmaz.

Kullanım:
    python copy_dataset_from_blazepose.py
"""

import shutil
import sys
from pathlib import Path


def main():
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    sibling_project = project_root.parent / "blazepose_project"

    if not sibling_project.exists():
        print(f"❌ blazepose_project bulunamadı: {sibling_project}")
        return 1

    src_falls = sibling_project / "data" / "falls"
    src_normal = sibling_project / "data" / "normal"
    dst_falls = project_root / "data" / "falls"
    dst_normal = project_root / "data" / "normal"

    dst_falls.mkdir(parents=True, exist_ok=True)
    dst_normal.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src, dst in [(src_falls, dst_falls), (src_normal, dst_normal)]:
        if not src.exists():
            print(f"⚠️  Yok: {src}")
            continue
        for video in src.glob("*.mp4"):
            target = dst / video.name
            if target.exists():
                continue
            shutil.copy2(video, target)
            copied += 1
            print(f"  ✅ {video.name}")

    print(f"\n{copied} video kopyalandı.")
    print(f"\nSonraki adım:")
    print(f"  cd src")
    print(f"  python data_preparation.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
