
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from utils import config


def load_segmentation_dataset(
    image_dir: str = None,
    mask_dir: str = None,
    img_size: tuple = None,
):
    """Load image-mask pairs for segmentation.

    Expects:
        image_dir/ contains class subfolders with images
        mask_dir/  contains matching masks (same filename, any class subfolder or flat)

    Returns:
        (X_train, M_train), (X_val, M_val), (X_test, M_test)
        X: images (N, H, W, 3) in [0,1]
        M: masks  (N, H, W, 1) in {0,1}
    """
    if image_dir is None:
        image_dir = config.DATASET_DIR
    if mask_dir is None:
        mask_dir = config.SEG_MASK_DIR
    if img_size is None:
        img_size = config.SEG_IMG_SIZE

    # Build a lookup: filename -> mask_path
    mask_lookup = {}
    if os.path.isdir(mask_dir):
        for root, dirs, files in os.walk(mask_dir):
            for fname in files:
                mask_lookup[fname] = os.path.join(root, fname)
                name_no_ext = os.path.splitext(fname)[0]
                mask_lookup[name_no_ext] = os.path.join(root, fname)

    images, masks = [], []

    class_names = sorted(
        [d for d in os.listdir(image_dir)
         if os.path.isdir(os.path.join(image_dir, d))]
    )

    print(f"[seg_data] Loading from {image_dir} | masks: {mask_dir} | size={img_size}")

    for cls_name in tqdm(class_names, desc="Loading seg data"):
        cls_dir = os.path.join(image_dir, cls_name)
        for fname in sorted(os.listdir(cls_dir)):
            fpath = os.path.join(cls_dir, fname)
            try:
                img = Image.open(fpath).convert("RGB")
                img = img.resize(img_size)
                img_arr = np.array(img, dtype=np.float32) / 255.0
            except Exception:
                continue

            # Try to find matching mask
            name_no_ext = os.path.splitext(fname)[0]
            mask_path = (
                mask_lookup.get(fname)
                or mask_lookup.get(name_no_ext)
                or mask_lookup.get(name_no_ext + ".png")
                or mask_lookup.get(name_no_ext + ".jpg")
            )

            if mask_path and os.path.isfile(mask_path):
                mask = Image.open(mask_path).convert("L")
                mask = mask.resize(img_size)
                mask_arr = np.array(mask, dtype=np.float32) / 255.0
                mask_arr = (mask_arr > 0.5).astype(np.float32)
            else:
                # Auto-generate mask via grayscale thresholding
                mask_arr = _auto_mask(img_arr)

            masks.append(mask_arr[..., np.newaxis])  # (H, W, 1)
            images.append(img_arr)

    X = np.array(images)
    M = np.array(masks)

    print(f"[seg_data] Loaded {len(X)} image-mask pairs")

    # Split: 73% train, 27% test
    X_train, X_temp, M_train, M_temp = train_test_split(
        X, M,
        test_size=config.TEST_RATIO,
        random_state=config.RANDOM_SEED,
    )
    # Further split for validation
    X_val, X_test, M_val, M_test = train_test_split(
        X_temp, M_temp,
        test_size=0.5,
        random_state=config.RANDOM_SEED,
    )

    print(f"[seg_data] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return (X_train, M_train), (X_val, M_val), (X_test, M_test)


def _auto_mask(img: np.ndarray) -> np.ndarray:
    """Generate a rough foreground mask using intensity thresholding.

    For dental X-rays, periapical regions often appear as darker areas.
    """
    gray = np.mean(img, axis=-1)
    # Simple threshold at mean intensity
    threshold = np.mean(gray)
    mask = (gray < threshold).astype(np.float32)
    return mask
