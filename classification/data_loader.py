
import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from PIL import Image
from tqdm import tqdm

from utils import config
from utils.utils import get_img_size


def _load_images_from_dir(dataset_dir: str, img_size: tuple):
    """Load images from class-subfolder structure.

    Args:
        dataset_dir: Root directory containing one subfolder per class.
        img_size: (H, W) to resize images.

    Returns:
        images (np.ndarray), labels (np.ndarray), class_names (list[str])
    """
    class_names = sorted(
        [d for d in os.listdir(dataset_dir)
         if os.path.isdir(os.path.join(dataset_dir, d))]
    )
    images, labels = [], []
    for idx, cls_name in enumerate(class_names):
        cls_dir = os.path.join(dataset_dir, cls_name)
        for fname in tqdm(sorted(os.listdir(cls_dir)), desc=f"Loading {cls_name}"):
            fpath = os.path.join(cls_dir, fname)
            try:
                img = Image.open(fpath).convert("RGB")
                img = img.resize(img_size)
                images.append(np.array(img, dtype=np.float32))
                labels.append(idx)
            except Exception:
                continue
    return np.array(images), np.array(labels), class_names


def load_dataset(model_name: str = "DenseNet121", dataset_dir: str = None):
    """Load and split the dental X-ray dataset.

    Uses stratified split: 73% training, 27% testing (as per paper).

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names
        Images are scaled to [0, 1]. Labels are one-hot encoded.
    """
    if dataset_dir is None:
        dataset_dir = config.DATASET_DIR

    img_size = get_img_size(model_name)
    print(f"[data_loader] Loading dataset from {dataset_dir} | size={img_size}")
    images, labels, class_names = _load_images_from_dir(dataset_dir, img_size)

    # Normalize to [0, 1]
    images = images / 255.0

    # Split: 73% train, 27% test (as per paper Section 3.1)
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels,
        test_size=config.TEST_RATIO,
        stratify=labels,
        random_state=config.RANDOM_SEED,
    )

    # Further split train into train/val (90/10 of training set)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=0.1,
        stratify=y_train,
        random_state=config.RANDOM_SEED,
    )

    # One-hot encode
    num_classes = len(class_names)
    y_train = to_categorical(y_train, num_classes)
    y_val = to_categorical(y_val, num_classes)
    y_test = to_categorical(y_test, num_classes)

    print(f"[data_loader] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"[data_loader] Classes ({len(class_names)}): {class_names}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names
