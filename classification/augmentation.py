

import numpy as np
from PIL import Image, ImageEnhance

from utils import config


def aug_rotation(img: np.ndarray) -> np.ndarray:
    """Rotate image by random angle in [0, 360] degrees."""
    angle = np.random.uniform(*config.AUG_ROTATION_RANGE)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = pil.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    return np.array(pil, dtype=np.float32) / 255.0


def aug_flipping(img: np.ndarray) -> np.ndarray:
    """Randomly flip horizontally and/or vertically."""
    result = img.copy()
    if np.random.random() > 0.5:
        result = np.fliplr(result).copy()
    if np.random.random() > 0.5:
        result = np.flipud(result).copy()
    return result


def aug_scaling(img: np.ndarray) -> np.ndarray:
    """Scale image by random factor in [0.8, 1.2]."""
    h, w = img.shape[:2]
    scale = np.random.uniform(*config.AUG_SCALE_RANGE)
    new_h, new_w = int(h * scale), int(w * scale)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = pil.resize((new_w, new_h), Image.BILINEAR)
    pil = pil.resize((w, h), Image.BILINEAR)
    return np.array(pil, dtype=np.float32) / 255.0


def aug_brightness(img: np.ndarray) -> np.ndarray:
    """Adjust brightness by random factor in [0.5, 1.5]."""
    factor = np.random.uniform(*config.AUG_BRIGHTNESS_RANGE)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = ImageEnhance.Brightness(pil).enhance(factor)
    return np.array(pil, dtype=np.float32) / 255.0


def aug_contrast(img: np.ndarray) -> np.ndarray:
    """Adjust contrast by random factor in [0.5, 1.5]."""
    factor = np.random.uniform(*config.AUG_CONTRAST_RANGE)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = ImageEnhance.Contrast(pil).enhance(factor)
    return np.array(pil, dtype=np.float32) / 255.0


def aug_color_jitter(img: np.ndarray) -> np.ndarray:
    """Apply color jitter: ±0.05 variation for each channel."""
    jitter = config.AUG_COLOR_JITTER
    noise = np.random.uniform(-jitter, jitter, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0)


def aug_mixup(img: np.ndarray, img2: np.ndarray = None,
              label: np.ndarray = None, label2: np.ndarray = None) -> tuple:
    """Mixup augmentation: blend two images and labels.

    Args:
        img: First image.
        img2: Second image (if None, returns original).
        label: First label (one-hot).
        label2: Second label (one-hot, if None returns original label).

    Returns:
        (mixed_img, mixed_label) tuple.
    """
    if img2 is None:
        return img, label

    alpha = np.random.uniform(*config.AUG_MIXUP_ALPHA_RANGE)
    lam = np.random.beta(alpha, alpha)
    mixed_img = lam * img + (1 - lam) * img2
    mixed_img = np.clip(mixed_img, 0.0, 1.0)

    if label is not None and label2 is not None:
        mixed_label = lam * label + (1 - lam) * label2
        return mixed_img, mixed_label

    return mixed_img, label


# Registry: order must match config.AUGMENTATION_METHODS
AUG_FUNCTIONS = [
    aug_rotation,
    aug_flipping,
    aug_scaling,
    aug_brightness,
    aug_contrast,
    aug_color_jitter,
    None,  # mixup handled separately
]


def compute_weights(Y: np.ndarray) -> np.ndarray:
    """Eq (2): w_j^t = Y_j^t / sum(Y_n^t) — normalize to sum to 1."""
    Y_abs = np.abs(Y) + 1e-10
    return Y_abs / np.sum(Y_abs)


def compute_aug_counts(weights: np.ndarray, N_t: int) -> np.ndarray:
    """Eq (1): B_j^t = w_j^t * A — compute integer counts per method."""
    counts = (weights * N_t).astype(int)
    remainder = N_t - counts.sum()
    if remainder > 0:
        top_idx = np.argsort(-weights)[:remainder]
        counts[top_idx] += 1
    return counts


def generate_augmented_data(
    X: np.ndarray,
    y: np.ndarray,
    Y_vector: np.ndarray,
    N_t: int = None,
):
    """Generate augmented images using weights from an AMIS solution vector.

    Args:
        X: Original images (N, H, W, 3) in [0, 1].
        y: One-hot labels (N, C).
        Y_vector: AMIS solution vector of length J (7 augmentation methods).
        N_t: Total augmented images to generate. Defaults to config.AMIS_NT.

    Returns:
        X_aug (np.ndarray), y_aug (np.ndarray) — augmented images and labels.
    """
    if N_t is None:
        N_t = config.AMIS_NT

    weights = compute_weights(Y_vector)
    counts = compute_aug_counts(weights, N_t)

    aug_images, aug_labels = [], []
    n_orig = len(X)

    for j, count in enumerate(counts):
        if j < len(AUG_FUNCTIONS) - 1 and AUG_FUNCTIONS[j] is not None:
            # Standard augmentation
            aug_fn = AUG_FUNCTIONS[j]
            for _ in range(count):
                idx = np.random.randint(0, n_orig)
                aug_img = aug_fn(X[idx])
                aug_images.append(aug_img)
                aug_labels.append(y[idx])
        else:
            # Mixup augmentation
            for _ in range(count):
                idx1 = np.random.randint(0, n_orig)
                idx2 = np.random.randint(0, n_orig)
                mixed_img, mixed_label = aug_mixup(
                    X[idx1], X[idx2], y[idx1], y[idx2]
                )
                aug_images.append(mixed_img)
                aug_labels.append(mixed_label)

    if len(aug_images) == 0:
        return X.copy(), y.copy()

    X_aug = np.concatenate([X, np.array(aug_images)], axis=0)
    y_aug = np.concatenate([y, np.array(aug_labels)], axis=0)

    # Shuffle
    perm = np.random.permutation(len(X_aug))
    return X_aug[perm], y_aug[perm]
