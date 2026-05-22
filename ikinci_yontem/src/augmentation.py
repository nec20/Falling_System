"""
Sequence Augmentation - LSTM Eğitim Verisini Çoğaltma
Aynı düşme/normal hareketin farklı varyantlarını üreterek modelin
genelleşmesini sağlar.

Augmentation teknikleri:
1. Horizontal flip - sol/sağ simetrik vücut (yatay aynalama)
2. Time warping - hareket hızı varyasyonu
3. Gaussian noise - landmark titremesi (kamera/MediaPipe gürültüsü simulasyonu)
4. Scale jitter - farklı kamera mesafelerini simüle eder
"""

import numpy as np
from typing import List, Tuple


# Feature layout: ilk LANDMARK_DIM landmark (13*4=52), sonra DERIVED_DIM (7) türetilmiş
# pose_detector.py ile senkron tutulmalı
LANDMARK_DIM = 52       # 13 landmark × 4 (x, y, z, visibility)
DERIVED_DIM = 7         # torso_angle, body_ratio, aspect_ratio, head_to_hip,
                        # mid_hip_y, hip_width, sho_width


def _split_features(seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sequence'i (landmark, derived) olarak ikiye böl."""
    return seq[:, :LANDMARK_DIM], seq[:, LANDMARK_DIM:]


def _merge_features(landmark: np.ndarray, derived: np.ndarray) -> np.ndarray:
    """Geri birleştir."""
    return np.concatenate([landmark, derived], axis=1)


# MediaPipe landmark eşleştirmeleri (yatay flip için sol↔sağ takas)
# Sadece config'deki use_landmarks_indices değerleri için
# Bizim sıramız: [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
#                 nose, L_sho, R_sho, L_elb, R_elb, L_wri, R_wri,
#                 L_hip, R_hip, L_knee, R_knee, L_ank, R_ank
#                 idx:  0     1      2      3      4      5      6
#                       7     8      9      10     11     12
FLIP_PAIRS = [
    (1, 2),    # shoulders
    (3, 4),    # elbows
    (5, 6),    # wrists
    (7, 8),    # hips
    (9, 10),   # knees
    (11, 12),  # ankles
]


def horizontal_flip(sequence: np.ndarray) -> np.ndarray:
    """
    Yatay flip: x → -x (normalize edilmiş skeleton için), sol↔sağ landmark takası.
    Türetilmiş feature'lar (torso_angle, body_ratio vb.) flip'e karşı invariant.

    Args:
        sequence: shape (frames, LANDMARK_DIM + DERIVED_DIM)

    Returns:
        Flipped sequence aynı shape'te
    """
    landmark, derived = _split_features(sequence)
    frames = landmark.shape[0]
    flipped = landmark.reshape(frames, -1, 4).copy()  # (frames, 13, 4)

    # x koordinatını yansıt. Skeleton normalization sonrası x mid_hip etrafında
    # ortalanmış (negatif olabilir), o yüzden işaretini değiştir.
    flipped[:, :, 0] = -flipped[:, :, 0]

    # Sol/sağ landmark takası
    for left_idx, right_idx in FLIP_PAIRS:
        flipped[:, [left_idx, right_idx]] = flipped[:, [right_idx, left_idx]]

    return _merge_features(flipped.reshape(frames, -1), derived)


def add_gaussian_noise(sequence: np.ndarray,
                        sigma: float = 0.01,
                        only_xyz: bool = True) -> np.ndarray:
    """
    Landmark koordinatlarına küçük Gaussian gürültü ekle.
    Kamera/MediaPipe titremesini simüle eder.

    Args:
        sequence: shape (frames, num_landmarks * 4)
        sigma: gürültü standart sapması (0.01 = ~1% pozisyon kayması)
        only_xyz: sadece x,y,z'ye ekle, visibility'ye dokunma

    Returns:
        Gürültülü sequence
    """
    landmark, derived = _split_features(sequence)
    if only_xyz:
        frames = landmark.shape[0]
        lm = landmark.reshape(frames, -1, 4).copy()
        # Sadece ilk 3 (x, y, z) - visibility sabit
        noise = np.random.normal(0, sigma, lm[:, :, :3].shape).astype(lm.dtype)
        lm[:, :, :3] += noise
        landmark = lm.reshape(frames, -1)
    else:
        noise = np.random.normal(0, sigma, landmark.shape).astype(landmark.dtype)
        landmark = landmark + noise
    return _merge_features(landmark, derived)


def time_warp(sequence: np.ndarray, factor: float) -> np.ndarray:
    """
    Hareket hızını değiştirir (yavaşlat/hızlandır + crop/pad).

    Args:
        sequence: shape (frames, features)
        factor: 1.0 = aynı, <1 = yavaşlat, >1 = hızlandır

    Returns:
        Aynı uzunlukta time-warped sequence
    """
    frames, features = sequence.shape
    if abs(factor - 1.0) < 0.01:
        return sequence.copy()

    # Yeni boyut (interpolation ile resample)
    new_length = int(frames / factor)
    if new_length < 2:
        return sequence.copy()

    # Linear interpolation
    old_indices = np.linspace(0, frames - 1, new_length)
    old_indices_floor = np.floor(old_indices).astype(int)
    old_indices_ceil = np.clip(old_indices_floor + 1, 0, frames - 1)
    frac = old_indices - old_indices_floor

    warped = (sequence[old_indices_floor] * (1 - frac[:, None])
              + sequence[old_indices_ceil] * frac[:, None])

    # Orijinal uzunluğa pad/crop
    if new_length >= frames:
        # Hızlandırıldı, başlangıçtan al
        return warped[:frames].astype(sequence.dtype)
    else:
        # Yavaşlatıldı, kalan kısmı son frame ile pad
        result = np.zeros((frames, features), dtype=sequence.dtype)
        result[:new_length] = warped
        result[new_length:] = warped[-1]
        return result


def scale_jitter(sequence: np.ndarray, scale_range: Tuple[float, float] = (0.9, 1.1)) -> np.ndarray:
    """
    Landmark koordinatlarını merkeze göre küçült/büyüt.
    Skeleton zaten hip-width'e normalize edildiğinden bu etkisi azalır
    ama z koordinatı ve gürültü için hâlâ faydalı.
    """
    landmark, derived = _split_features(sequence)
    scale = np.random.uniform(scale_range[0], scale_range[1])
    frames = landmark.shape[0]
    jittered = landmark.reshape(frames, -1, 4).copy()

    center = jittered[:, :, :3].mean(axis=1, keepdims=True)
    jittered[:, :, :3] = center + (jittered[:, :, :3] - center) * scale
    # Normalize edilmiş skeleton clip etmeyelim, negatif olabilir

    return _merge_features(jittered.reshape(frames, -1), derived).astype(sequence.dtype)


def body_proportion_jitter(sequence: np.ndarray,
                            limb_scale_range: Tuple[float, float] = (0.85, 1.15)) -> np.ndarray:
    """
    Vücut oranlarını değiştirir (kol/bacak uzunluğu sentetik varyasyon).
    Farklı vücut tipindeki kişileri simüle eder — en kritik augmentation.

    Yöntem: Her uzuv (üst kol, ön kol, üst bacak, alt bacak) için
    landmark'ları parent joint'e göre scale eder.

    Args:
        sequence: shape (frames, 13*4) — [nose, L_sho, R_sho, L_elb, R_elb,
                  L_wri, R_wri, L_hip, R_hip, L_knee, R_knee, L_ank, R_ank]
        limb_scale_range: her uzuv için scale faktör aralığı
    """
    frames = sequence.shape[0]
    s = sequence.copy().reshape(frames, 13, 4)

    # Parent-child eşleşmeleri: (child_idx, parent_idx)
    # Her uzuv parent'a göre scale edilecek
    LIMBS = [
        (3, 1),   # L_elbow ← L_shoulder
        (5, 3),   # L_wrist ← L_elbow
        (4, 2),   # R_elbow ← R_shoulder
        (6, 4),   # R_wrist ← R_elbow
        (9, 7),   # L_knee ← L_hip
        (11, 9),  # L_ankle ← L_knee
        (10, 8),  # R_knee ← R_hip
        (12, 10), # R_ankle ← R_knee
    ]

    for child, parent in LIMBS:
        scale = np.random.uniform(limb_scale_range[0], limb_scale_range[1])
        # parent → child vektörünü scale et (sadece xyz)
        delta = s[:, child, :3] - s[:, parent, :3]
        s[:, child, :3] = s[:, parent, :3] + delta * scale

    s[:, :, :3] = np.clip(s[:, :, :3], 0.0, 1.0)
    return s.reshape(frames, -1).astype(sequence.dtype)


def rotation_jitter(sequence: np.ndarray,
                     max_angle_deg: float = 8.0) -> np.ndarray:
    """
    Sequence'i (x, y) düzleminde küçük açı ile döndürür.
    Farklı kamera açılarını simüle eder.
    """
    frames = sequence.shape[0]
    s = sequence.copy().reshape(frames, -1, 4)

    angle = np.deg2rad(np.random.uniform(-max_angle_deg, max_angle_deg))
    cos_a, sin_a = np.cos(angle), np.sin(angle)

    # Merkez = ortalama hip pozisyonu
    center = s[:, [7, 8], :2].mean(axis=1, keepdims=True)  # (frames, 1, 2)
    xy = s[:, :, :2] - center  # (frames, 13, 2)

    # Rotation
    x_new = xy[:, :, 0] * cos_a - xy[:, :, 1] * sin_a
    y_new = xy[:, :, 0] * sin_a + xy[:, :, 1] * cos_a
    s[:, :, 0] = x_new + center[:, :, 0]
    s[:, :, 1] = y_new + center[:, :, 1]

    s[:, :, :2] = np.clip(s[:, :, :2], 0.0, 1.0)
    return s.reshape(frames, -1).astype(sequence.dtype)


def translation_jitter(sequence: np.ndarray,
                        max_shift: float = 0.05) -> np.ndarray:
    """Tüm landmark'ları rastgele kaydırır (kamera pozisyonu varyasyonu)."""
    frames = sequence.shape[0]
    s = sequence.copy().reshape(frames, -1, 4)
    dx = np.random.uniform(-max_shift, max_shift)
    dy = np.random.uniform(-max_shift, max_shift)
    s[:, :, 0] += dx
    s[:, :, 1] += dy
    s[:, :, :2] = np.clip(s[:, :, :2], 0.0, 1.0)
    return s.reshape(frames, -1).astype(sequence.dtype)


def augment_sequence(sequence: np.ndarray,
                      apply_flip: bool = True,
                      apply_noise: bool = True,
                      apply_warp: bool = True,
                      apply_scale: bool = True,
                      apply_body: bool = False,
                      apply_rotation: bool = False,
                      apply_translation: bool = False,
                      noise_sigma: float = 0.01,
                      warp_factor_range: Tuple[float, float] = (0.85, 1.15)) -> np.ndarray:
    """
    Bir sequence'e rastgele augmentation uygula.
    Varsayılan: temel teknikler (flip, noise, warp, scale).
    body/rotation/translation deneysel — gerçek veri çeşitliliğine zarar verebilir.
    """
    augmented = sequence.copy()

    if apply_flip and np.random.random() < 0.5:
        augmented = horizontal_flip(augmented)

    if apply_warp and np.random.random() < 0.5:
        factor = np.random.uniform(warp_factor_range[0], warp_factor_range[1])
        augmented = time_warp(augmented, factor)

    if apply_scale and np.random.random() < 0.5:
        augmented = scale_jitter(augmented)

    if apply_body and np.random.random() < 0.5:
        augmented = body_proportion_jitter(augmented)

    if apply_rotation and np.random.random() < 0.5:
        augmented = rotation_jitter(augmented)

    if apply_translation and np.random.random() < 0.4:
        augmented = translation_jitter(augmented)

    if apply_noise and np.random.random() < 0.7:
        augmented = add_gaussian_noise(augmented, sigma=noise_sigma)

    return augmented


def augment_dataset(X: np.ndarray,
                     y: np.ndarray,
                     multiplier: int = 4,
                     seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tüm dataset'i augmentation ile çoğalt.

    Args:
        X: shape (samples, frames, features)
        y: shape (samples,)
        multiplier: original + (multiplier - 1) augmented kopya
        seed: rastgelelik için seed

    Returns:
        (X_augmented, y_augmented) - boyut multiplier × orijinal
    """
    np.random.seed(seed)
    augmented_X = [X]  # Orijinal
    augmented_y = [y]

    for i in range(multiplier - 1):
        aug_X = np.array([augment_sequence(seq) for seq in X])
        augmented_X.append(aug_X)
        augmented_y.append(y.copy())

    X_out = np.concatenate(augmented_X, axis=0)
    y_out = np.concatenate(augmented_y, axis=0)

    return X_out, y_out


if __name__ == "__main__":
    # Demo
    print("Augmentation Demo")
    print("=" * 50)

    # Sahte sequence
    seq = np.random.rand(20, 52).astype(np.float32)
    print(f"Original shape: {seq.shape}")

    flipped = horizontal_flip(seq)
    print(f"Flipped shape:  {flipped.shape}")
    print(f"Original x[0,0]={seq[0,0]:.3f}, Flipped x[0,0]={flipped[0,0]:.3f} (should be 1-x)")

    noisy = add_gaussian_noise(seq)
    print(f"Noisy diff:     {np.abs(noisy - seq).mean():.4f} (small)")

    warped = time_warp(seq, 1.2)  # %20 hızlandır
    print(f"Warped shape:   {warped.shape}")

    # Dataset augment
    X = np.random.rand(10, 20, 52).astype(np.float32)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    X_aug, y_aug = augment_dataset(X, y, multiplier=4)
    print(f"\nOriginal:  {X.shape} → Augmented: {X_aug.shape} ({len(X_aug)/len(X)}x)")
