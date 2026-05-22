"""
Video-mode vs Kamera-mode Sonuç Karşılaştırma
İki JSON log dosyasını karşılaştırır:
  - Direkt video dosyası okumadan gelen sonuçlar
  - Aynı videoyu ekranda gösterip kameradan kaydeden sonuçlar

Tutarsızlıkları gösterir ve nedenlerini açıklar.

Kullanım:
    python compare_results.py video_results.json camera_results.json
"""

import json
import argparse
import sys
from pathlib import Path
from collections import Counter


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def summary_stats(data: dict) -> dict:
    """JSON log'dan özet istatistik çıkar."""
    frames = data.get("frames", [])
    if not frames:
        return {}

    states = Counter(f["state"] for f in frames)
    confidences = [f["confidence"] for f in frames if f["confidence"] > 0]
    angles = [f["torso_angle"] for f in frames if f["has_pose"]]
    velocities = [abs(f["velocity"]) for f in frames if f["has_pose"]]
    pose_detected = sum(1 for f in frames if f["has_pose"])

    return {
        "total_frames": len(frames),
        "states": dict(states),
        "fall_frames": states.get("FALL", 0) + states.get("LYING", 0),
        "fall_ratio": (states.get("FALL", 0) + states.get("LYING", 0)) / max(len(frames), 1),
        "pose_detection_ratio": pose_detected / max(len(frames), 1),
        "avg_confidence": sum(confidences) / max(len(confidences), 1),
        "avg_torso_angle": sum(angles) / max(len(angles), 1),
        "max_torso_angle": max(angles) if angles else 0,
        "avg_velocity": sum(velocities) / max(len(velocities), 1),
        "max_velocity": max(velocities) if velocities else 0,
    }


def print_stats(name: str, stats: dict):
    """İstatistikleri biçimli yazdır."""
    print(f"\n📊 {name}")
    print("-" * 60)
    print(f"  Toplam Frame:           {stats.get('total_frames', 0)}")
    print(f"  Pose Tespit Oranı:      {stats.get('pose_detection_ratio', 0):.1%}")
    print(f"  Düşme Frame Sayısı:     {stats.get('fall_frames', 0)}")
    print(f"  Düşme Oranı:            {stats.get('fall_ratio', 0):.1%}")
    print(f"  Ortalama Güven:         {stats.get('avg_confidence', 0):.2f}")
    print(f"  Ortalama Gövde Açısı:   {stats.get('avg_torso_angle', 0):.1f}°")
    print(f"  Max Gövde Açısı:        {stats.get('max_torso_angle', 0):.1f}°")
    print(f"  Ortalama Hız:           {stats.get('avg_velocity', 0):.3f}")
    print(f"  Max Hız:                {stats.get('max_velocity', 0):.3f}")
    print(f"\n  Durum Dağılımı:")
    for state, count in stats.get("states", {}).items():
        ratio = count / stats.get("total_frames", 1)
        bar = "█" * int(ratio * 30)
        print(f"    {state:12s} {count:5d} ({ratio:.1%}) {bar}")


def compare(video_data: dict, camera_data: dict):
    """İki sonucu karşılaştır."""
    video_stats = summary_stats(video_data)
    camera_stats = summary_stats(camera_data)

    print("=" * 60)
    print("🎯 VİDEO vs KAMERA KARŞILAŞTIRMA")
    print("=" * 60)

    print_stats("🎬 Video Modu (dosyadan direkt)", video_stats)
    print_stats("📷 Kamera Modu (kameradan canlı)", camera_stats)

    # Karşılaştırma
    print("\n" + "=" * 60)
    print("🔍 FARKLAR ANALİZİ")
    print("=" * 60)

    def diff_pct(v1, v2):
        """İki değer arasındaki % fark."""
        if v1 == 0:
            return "N/A" if v2 == 0 else "∞"
        return f"{((v2 - v1) / abs(v1)) * 100:+.1f}%"

    differences = [
        ("Pose Tespit Oranı", video_stats.get("pose_detection_ratio", 0),
         camera_stats.get("pose_detection_ratio", 0)),
        ("Düşme Oranı", video_stats.get("fall_ratio", 0),
         camera_stats.get("fall_ratio", 0)),
        ("Ortalama Güven", video_stats.get("avg_confidence", 0),
         camera_stats.get("avg_confidence", 0)),
        ("Ortalama Gövde Açısı", video_stats.get("avg_torso_angle", 0),
         camera_stats.get("avg_torso_angle", 0)),
        ("Max Hız", video_stats.get("max_velocity", 0),
         camera_stats.get("max_velocity", 0)),
    ]

    print(f"\n{'Metrik':<25s} {'Video':>10s} {'Kamera':>10s} {'Fark':>10s}")
    print("-" * 60)
    for name, v, c in differences:
        if isinstance(v, float):
            print(f"  {name:<23s} {v:>10.3f} {c:>10.3f} {diff_pct(v, c):>10s}")

    # Karar
    print("\n" + "=" * 60)
    print("💡 SONUÇ")
    print("=" * 60)

    video_detected = video_stats.get("fall_frames", 0) > 0
    camera_detected = camera_stats.get("fall_frames", 0) > 0

    if video_detected and camera_detected:
        print("✅ Her iki modda da düşme algılandı - TUTARLI")
    elif not video_detected and not camera_detected:
        print("✅ Her iki modda da düşme algılanmadı - TUTARLI")
    elif video_detected and not camera_detected:
        print("⚠️ Video'da düşme var, kamerada YOK")
        print("   Olası sebepler:")
        print("   - Kamera açısı/mesafe video'dakinden farklı")
        print("   - Ekran parlaklığı/ışık koşulları")
        print("   - Ekran refresh rate frame'leri kaçırıyor")
        print("   - Pose tespit oranı düşük (ekrandaki içerik küçük)")
    else:
        print("⚠️ Video'da düşme YOK, kamerada VAR")
        print("   Olası sebepler:")
        print("   - Kamera farklı bir hareket algıladı (insan vs ekran)")
        print("   - Yanlış pozitif (ışık değişimi, gölge)")

    # Pose detection farkı uyarısı
    video_pose_rate = video_stats.get("pose_detection_ratio", 0)
    cam_pose_rate = camera_stats.get("pose_detection_ratio", 0)
    if abs(video_pose_rate - cam_pose_rate) > 0.20:
        print(f"\n⚠️ Pose tespit oranları çok farklı ({video_pose_rate:.1%} vs {cam_pose_rate:.1%})")
        print("   Bu, kameradaki görüntü kalitesinin video'dan farklı olduğunu gösterir.")
        print("   Daha tutarlı test için:")
        print("   - Tam ekran modunda oynatın (video_player.py --fullscreen)")
        print("   - Kamerayı ekrana yakın ve düz tutun")
        print("   - Ekrandaki kişi büyük görünsün (zoom)")


def main():
    parser = argparse.ArgumentParser(
        description="Video vs Kamera sonuç karşılaştırma",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Kullanım akışı:

  1) Video modunda çalıştır:
     python main.py --video ../data/falls/test.mp4 --log-json video_results.json

  2) Aynı videoyu ekranda oynat:
     python video_player.py ../data/falls/test.mp4 --fullscreen

  3) Başka bir terminal/cihazda kameradan canlı kaydı başlat
     (kamerayı ekrandaki videoya doğrultun):
     python main.py --log-json camera_results.json --max-seconds 30

  4) İki sonucu karşılaştır:
     python compare_results.py video_results.json camera_results.json
        """
    )
    parser.add_argument("video_log", help="Video modundan JSON dosyası")
    parser.add_argument("camera_log", help="Kamera modundan JSON dosyası")
    args = parser.parse_args()

    if not Path(args.video_log).exists():
        print(f"❌ Bulunamadı: {args.video_log}")
        sys.exit(1)
    if not Path(args.camera_log).exists():
        print(f"❌ Bulunamadı: {args.camera_log}")
        sys.exit(1)

    video_data = load_json(args.video_log)
    camera_data = load_json(args.camera_log)

    compare(video_data, camera_data)


if __name__ == "__main__":
    main()
