"""
Örnek Test Videolarını İndirme Scripti
GMDCSA-24 dataset'ten birkaç hafif örnek indirir (toplam ~50-100MB).

Kullanım:
    python download_samples.py
    python download_samples.py --full   # Tüm dataset'i indir (~2GB)
"""

import os
import sys
import argparse
import subprocess
import shutil
from pathlib import Path


GMDCSA_REPO = "https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos.git"

# Sentetik test videosu (kütüphane testi için)
TEST_VIDEOS_INFO = """
Bu script GitHub'dan GMDCSA-24 dataset'ini indirir.

Veri seti yapısı (indirme sonrası):
  data/falls/    → Düşme videoları
  data/normal/   → Normal aktivite videoları

İndirme boyutu:
  --light (varsayılan): İlk 5 fall + 5 normal video (~50MB)
  --full:               Tüm dataset (~2GB)
"""


def check_git():
    """Git kurulu mu kontrol et."""
    try:
        result = subprocess.run(
            ["git", "--version"],
            capture_output=True, text=True, check=True
        )
        print(f"✅ {result.stdout.strip()}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Git kurulu değil!")
        print("   Windows: https://git-scm.com/download/win")
        print("   Linux: sudo apt install git")
        return False


def clone_repo(target_dir: Path):
    """GMDCSA dataset'ini clone et."""
    if target_dir.exists():
        print(f"⚠️ Klasör zaten var: {target_dir}")
        response = input("   Silip yeniden indirmek ister misiniz? (e/h): ")
        if response.lower() in ("e", "y", "yes"):
            shutil.rmtree(target_dir)
        else:
            print("   İptal edildi.")
            return False

    print(f"\n📥 Dataset indiriliyor: {target_dir}")
    print("   (1-3 dakika sürebilir, sabırlı olun)")

    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", GMDCSA_REPO, str(target_dir)],
            check=True
        )
        print("✅ Dataset indirildi")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Clone hatası: {e}")
        return False


def organize_videos(repo_dir: Path, data_dir: Path, light: bool = True):
    """İndirilen videoları data/ klasörüne kopyala."""
    falls_target = data_dir / "falls"
    normal_target = data_dir / "normal"
    falls_target.mkdir(parents=True, exist_ok=True)
    normal_target.mkdir(parents=True, exist_ok=True)

    # GMDCSA-24 yapısını tara
    extensions = (".mp4", ".avi", ".mov", ".mkv")
    falls_found = []
    normal_found = []

    for root, dirs, files in os.walk(repo_dir):
        root_lower = root.lower()
        for f in files:
            if not f.lower().endswith(extensions):
                continue

            full_path = Path(root) / f
            if "fall" in root_lower and "no" not in root_lower:
                falls_found.append(full_path)
            elif "adl" in root_lower or "normal" in root_lower or "no_fall" in root_lower:
                normal_found.append(full_path)

    print(f"\n📊 Bulunan videolar:")
    print(f"   Falls:  {len(falls_found)}")
    print(f"   Normal: {len(normal_found)}")

    if not falls_found and not normal_found:
        print("⚠️ Hiç video bulunamadı! Repo yapısı değişmiş olabilir.")
        print(f"   Lütfen manuel olarak kontrol edin: {repo_dir}")
        return

    # Light: sadece ilk 5'er video, Full: hepsi
    if light:
        falls_found = falls_found[:5]
        normal_found = normal_found[:5]
        print(f"\n🪶 Hafif mod: {len(falls_found)} fall + {len(normal_found)} normal")

    # Kopyala
    print("\n📂 Videolar data/ klasörüne kopyalanıyor...")
    for src in falls_found:
        dest = falls_target / f"sample_{src.name}"
        shutil.copy2(src, dest)
        print(f"   ✅ falls/{dest.name}")

    for src in normal_found:
        dest = normal_target / f"sample_{src.name}"
        shutil.copy2(src, dest)
        print(f"   ✅ normal/{dest.name}")

    return True


def create_synthetic_videos(data_dir: Path):
    """
    Eğer GitHub erişimi yoksa, OpenCV ile sentetik test videoları oluştur.
    Bu sadece pipeline'ı test etmek için, gerçek düşme algılaması yapmaz.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        print("⚠️ OpenCV kurulu değil, sentetik video oluşturulamadı")
        return False

    print("\n🎨 Sentetik test videoları oluşturuluyor...")

    falls_dir = data_dir / "falls"
    normal_dir = data_dir / "normal"
    falls_dir.mkdir(parents=True, exist_ok=True)
    normal_dir.mkdir(parents=True, exist_ok=True)

    # Sentetik "düşme" videosu - bir nokta hızla aşağı düşer
    def create_video(path, falling=True, fps=30, duration_sec=5):
        h, w = 480, 640
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))

        total_frames = fps * duration_sec
        for i in range(total_frames):
            frame = np.full((h, w, 3), 240, dtype=np.uint8)  # Beyaz arkaplan

            if falling:
                # Hızlı düşüş (orta noktaya, sonra serbest düşüş)
                if i < total_frames // 3:
                    y = 100  # Ayakta
                elif i < total_frames // 2:
                    y = int(100 + (i - total_frames // 3) * 15)  # Hızlı aşağı
                else:
                    y = 400  # Yerde
            else:
                # Normal hareket - yavaş yatay yürüyüş
                y = 200 + int(np.sin(i / 10) * 20)

            # Bir "kişi" çiz (basit dikdörtgen)
            cv2.rectangle(frame, (w//2 - 30, y - 50), (w//2 + 30, y + 50),
                          (50, 50, 150), -1)
            cv2.putText(frame, "SYNTHETIC TEST", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            writer.write(frame)

        writer.release()

    create_video(falls_dir / "synthetic_fall_1.mp4", falling=True)
    create_video(falls_dir / "synthetic_fall_2.mp4", falling=True, duration_sec=3)
    create_video(normal_dir / "synthetic_normal_1.mp4", falling=False)
    create_video(normal_dir / "synthetic_normal_2.mp4", falling=False, duration_sec=3)

    print("✅ 4 sentetik video oluşturuldu (gerçek düşme algılaması için yetersiz, sadece pipeline testi)")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="Tüm dataset'i indir (~2GB)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Sentetik test videoları oluştur (GitHub yerine)")
    parser.add_argument("--keep-repo", action="store_true",
                        help="Clone edilen repo'yu silme")
    args = parser.parse_args()

    print("=" * 60)
    print("Yaşlı Düşme Algılama - Örnek Video İndirme")
    print("=" * 60)
    print(TEST_VIDEOS_INFO)

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    repo_dir = project_root / "_gmdcsa_temp"

    if args.synthetic:
        create_synthetic_videos(data_dir)
        return

    if not check_git():
        print("\n⚠️ Git bulunamadı. Sentetik video moduna geçiliyor...")
        create_synthetic_videos(data_dir)
        return

    if not clone_repo(repo_dir):
        return

    organize_videos(repo_dir, data_dir, light=not args.full)

    # Temp repo'yu sil
    if not args.keep_repo:
        print(f"\n🧹 Geçici repo siliniyor: {repo_dir}")
        try:
            shutil.rmtree(repo_dir)
        except Exception as e:
            print(f"   (Manuel silebilirsiniz: {e})")

    print("\n" + "=" * 60)
    print("✅ HAZIR! Şimdi test edebilirsiniz:")
    print("=" * 60)
    print(f"\n  Tek video test:")
    print(f"    cd src")
    print(f"    python main.py --video ../data/falls/sample_*.mp4")
    print(f"\n  Toplu performans testi:")
    print(f"    cd src")
    print(f"    python test_video.py")
    print()


if __name__ == "__main__":
    main()
