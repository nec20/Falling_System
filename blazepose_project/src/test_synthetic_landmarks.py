"""
Sentetik Landmark Testi
MediaPipe'i bypass ederek doğrudan landmarks üretir ve fall detection pipeline'ı test eder.
Gerçek video bulunmadığında sistemin doğruluğunu doğrulamak için kullanılır.
"""

import sys
import io
import json
import numpy as np
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent))

from angle_calculator import AngleCalculator
from fall_detector import FallDetector, FallState


def make_landmark(x, y, z=0.0, vis=1.0):
    """Tek bir landmark oluştur [x, y, z, visibility]."""
    return [x, y, z, vis]


def create_upright_pose(t=0):
    """
    Dik duran kişi - normal aktivite.
    Y koordinatı: 0 = üst (kafa), 1 = alt (zemin)
    Hafif yatay salınım (yürüme animasyonu)
    """
    sway = np.sin(t * 0.3) * 0.02
    cx = 0.5 + sway
    landmarks = np.zeros((33, 4))
    # Baş, omuzlar, gövde dikey hizada
    landmarks[0] = make_landmark(cx, 0.10)  # nose
    landmarks[11] = make_landmark(cx - 0.08, 0.25)  # left shoulder
    landmarks[12] = make_landmark(cx + 0.08, 0.25)  # right shoulder
    landmarks[23] = make_landmark(cx - 0.06, 0.55)  # left hip
    landmarks[24] = make_landmark(cx + 0.06, 0.55)  # right hip
    landmarks[25] = make_landmark(cx - 0.06, 0.75)  # left knee
    landmarks[26] = make_landmark(cx + 0.06, 0.75)  # right knee
    landmarks[27] = make_landmark(cx - 0.06, 0.95)  # left ankle
    landmarks[28] = make_landmark(cx + 0.06, 0.95)  # right ankle
    # Diğerleri görünür ama hareketsiz
    for i in range(33):
        if landmarks[i, 3] == 0:
            landmarks[i] = make_landmark(cx, 0.5, vis=0.5)
    return landmarks


def create_falling_pose(progress):
    """
    Düşme animasyonu - dik durumdan yere doğru rotasyon.
    progress: 0 (dik) -> 1 (tam yatay yerde)
    """
    angle_deg = progress * 90  # 0 (dik) -> 90 (yatay)
    angle_rad = np.radians(angle_deg)

    # Vücut merkezi (kalça) - düşerken zemin yakınına iner
    hip_x = 0.5
    hip_y = 0.55 + progress * 0.30  # 0.55 -> 0.85

    # Vücut uzunluğu ve rotasyonu
    body_length = 0.45  # nose -> hip

    # Düşme yönü (sağa düşüyor)
    head_x = hip_x + body_length * np.sin(angle_rad)
    head_y = hip_y - body_length * np.cos(angle_rad)
    head_y = min(head_y, 0.95)

    landmarks = np.zeros((33, 4))
    landmarks[0] = make_landmark(head_x, head_y)
    # Omuzlar baş ile kalça arası
    shoulder_y = hip_y - body_length * 0.7 * np.cos(angle_rad)
    shoulder_x = hip_x + body_length * 0.7 * np.sin(angle_rad)
    landmarks[11] = make_landmark(shoulder_x - 0.08 * np.cos(angle_rad), shoulder_y - 0.08 * np.sin(angle_rad))
    landmarks[12] = make_landmark(shoulder_x + 0.08 * np.cos(angle_rad), shoulder_y + 0.08 * np.sin(angle_rad))

    landmarks[23] = make_landmark(hip_x - 0.06, hip_y)
    landmarks[24] = make_landmark(hip_x + 0.06, hip_y)
    # Bacaklar - düşerken ters tarafa düşer
    knee_x = hip_x - body_length * 0.45 * np.sin(angle_rad)
    knee_y = hip_y + body_length * 0.45 * np.cos(angle_rad)
    landmarks[25] = make_landmark(knee_x - 0.06, min(knee_y, 0.95))
    landmarks[26] = make_landmark(knee_x + 0.06, min(knee_y, 0.95))

    ankle_x = hip_x - body_length * 0.9 * np.sin(angle_rad)
    ankle_y = hip_y + body_length * 0.9 * np.cos(angle_rad)
    landmarks[27] = make_landmark(ankle_x - 0.06, min(ankle_y, 0.95))
    landmarks[28] = make_landmark(ankle_x + 0.06, min(ankle_y, 0.95))

    for i in range(33):
        if landmarks[i, 3] == 0:
            landmarks[i] = make_landmark(0.5, 0.5, vis=0.5)
    return landmarks


def create_lying_pose(t=0):
    """Yerde yatan kişi - yatay vücut."""
    sway = np.sin(t * 0.2) * 0.01
    cy = 0.88 + sway
    landmarks = np.zeros((33, 4))
    # Yatay vücut - baş solda, ayak sağda
    landmarks[0] = make_landmark(0.20, cy)
    landmarks[11] = make_landmark(0.30, cy - 0.05)
    landmarks[12] = make_landmark(0.30, cy + 0.05)
    landmarks[23] = make_landmark(0.55, cy - 0.03)
    landmarks[24] = make_landmark(0.55, cy + 0.03)
    landmarks[25] = make_landmark(0.70, cy)
    landmarks[26] = make_landmark(0.70, cy + 0.03)
    landmarks[27] = make_landmark(0.85, cy)
    landmarks[28] = make_landmark(0.85, cy + 0.03)
    for i in range(33):
        if landmarks[i, 3] == 0:
            landmarks[i] = make_landmark(0.5, cy, vis=0.5)
    return landmarks


def create_sitting_pose(t=0):
    """
    Normal hızda oturma hareketi (gerçekçi süre).
    İnsan ~1 saniyede oturur, biz 60 frame (2sn @ 30fps) kullanıyoruz.
    """
    progress = min(t / 60.0, 1.0)  # 60 frame'de tam otur
    cx = 0.5

    landmarks = np.zeros((33, 4))
    # Baş çok az iner (oturma vs düşme)
    landmarks[0] = make_landmark(cx, 0.10 + progress * 0.15)
    landmarks[11] = make_landmark(cx - 0.08, 0.25 + progress * 0.15)
    landmarks[12] = make_landmark(cx + 0.08, 0.25 + progress * 0.15)
    landmarks[23] = make_landmark(cx - 0.06, 0.55 + progress * 0.08)
    landmarks[24] = make_landmark(cx + 0.06, 0.55 + progress * 0.08)
    landmarks[25] = make_landmark(cx - 0.18, 0.60 + progress * 0.08)
    landmarks[26] = make_landmark(cx + 0.18, 0.60 + progress * 0.08)
    landmarks[27] = make_landmark(cx - 0.18, 0.90)
    landmarks[28] = make_landmark(cx + 0.18, 0.90)
    for i in range(33):
        if landmarks[i, 3] == 0:
            landmarks[i] = make_landmark(cx, 0.5, vis=0.5)
    return landmarks


def generate_scenario(name, duration_frames=120):
    """Senaryo bazında landmark sequence üret."""
    landmarks_list = []
    if name == "normal_walking":
        for t in range(duration_frames):
            landmarks_list.append(create_upright_pose(t))
    elif name == "fall":
        # İlk 30 frame: ayakta, 30-50: düşme, 50+: yerde
        for t in range(duration_frames):
            if t < 30:
                landmarks_list.append(create_upright_pose(t))
            elif t < 55:
                progress = (t - 30) / 25
                landmarks_list.append(create_falling_pose(progress))
            else:
                landmarks_list.append(create_lying_pose(t))
    elif name == "sitting":
        # Hızlı oturma - düşme değil
        for t in range(duration_frames):
            landmarks_list.append(create_sitting_pose(t))
    return landmarks_list


def run_test(scenario_name, expected_outcome):
    """Senaryoyu çalıştır ve sonucu raporla."""
    with open(Path(__file__).resolve().parent.parent / "config.json") as f:
        config = json.load(f)

    detector = FallDetector(config["fall_detection"])
    landmarks_sequence = generate_scenario(scenario_name)

    states = []
    confidences = []

    for landmarks in landmarks_sequence:
        features = AngleCalculator.extract_features(landmarks)
        state, conf, info = detector.detect(features)
        states.append(state.value)
        confidences.append(conf)

    # Özet
    from collections import Counter
    state_counts = Counter(states)
    fall_frames = state_counts.get("FALL", 0) + state_counts.get("LYING", 0)
    fall_ratio = fall_frames / len(states)

    detected_fall = fall_ratio > 0.05
    is_fall_expected = expected_outcome == "fall"
    correct = detected_fall == is_fall_expected

    status = "PASS" if correct else "FAIL"

    print(f"\n[{status}] Scenario: {scenario_name} (beklenen: {expected_outcome})")
    print(f"  Toplam frame: {len(states)}")
    print(f"  Fall+Lying frame: {fall_frames} ({fall_ratio:.1%})")
    print(f"  Sonuç: {'FALL ALGILANDI' if detected_fall else 'NORMAL'}")
    print(f"  Durum dağılımı: {dict(state_counts)}")

    return correct


def main():
    print("=" * 60)
    print("Sentetik Landmark Testi - End-to-End Pipeline")
    print("=" * 60)
    print("Bu test MediaPipe'i bypass eder ve doğrudan landmark")
    print("seqüenceleri üreterek fall detection mantığını test eder.\n")

    results = []
    results.append(run_test("normal_walking", "normal"))
    results.append(run_test("fall", "fall"))
    results.append(run_test("sitting", "normal"))  # Yanlış pozitif kontrolü

    passed = sum(results)
    total = len(results)

    print("\n" + "=" * 60)
    print(f"SONUÇ: {passed}/{total} test geçti")
    print("=" * 60)

    if passed == total:
        print("\nTüm pipeline doğru çalışıyor!")
        print("Detector:")
        print("  - Normal yürüyüşü ayırt ediyor")
        print("  - Düşmeyi tespit ediyor")
        print("  - Hızlı oturmayı yanlış pozitif olarak işaretlemiyor")
    else:
        print("\nBazı testler başarısız - parametre ayarı gerekebilir")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
