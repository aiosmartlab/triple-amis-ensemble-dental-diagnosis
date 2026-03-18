

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

from utils import config


# Helper blocks
def _conv_block(x, filters, kernel_size=3):
    """Double convolution block: Conv-BN-ReLU x2."""
    x = layers.Conv2D(filters, kernel_size, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, kernel_size, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


# U-Net (modified from Liu et al., 2024)
def build_unet(input_shape=None, num_classes=1):
    """Standard U-Net with encoder-decoder + skip connections."""
    if input_shape is None:
        input_shape = (*config.SEG_IMG_SIZE, 3)

    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = _conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)

    c2 = _conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)

    c3 = _conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)

    c4 = _conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)

    # Bottleneck
    c5 = _conv_block(p4, 1024)

    # Decoder
    u6 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    u6 = layers.Concatenate()([u6, c4])
    c6 = _conv_block(u6, 512)

    u7 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6)
    u7 = layers.Concatenate()([u7, c3])
    c7 = _conv_block(u7, 256)

    u8 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7)
    u8 = layers.Concatenate()([u8, c2])
    c8 = _conv_block(u8, 128)

    u9 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8)
    u9 = layers.Concatenate()([u9, c1])
    c9 = _conv_block(u9, 64)

    outputs = layers.Conv2D(num_classes, 1, activation="sigmoid", padding="same")(c9)

    return Model(inputs, outputs, name="UNet")


# U-Net++ (modified from Montalbo, 2024)
def build_unetpp(input_shape=None, num_classes=1):
    """U-Net++ with nested dense skip connections."""
    if input_shape is None:
        input_shape = (*config.SEG_IMG_SIZE, 3)

    inputs = layers.Input(shape=input_shape)
    filters = [64, 128, 256, 512, 1024]

    # Encoder path
    x_00 = _conv_block(inputs, filters[0])
    p0 = layers.MaxPooling2D(2)(x_00)

    x_10 = _conv_block(p0, filters[1])
    p1 = layers.MaxPooling2D(2)(x_10)

    x_20 = _conv_block(p1, filters[2])
    p2 = layers.MaxPooling2D(2)(x_20)

    x_30 = _conv_block(p2, filters[3])
    p3 = layers.MaxPooling2D(2)(x_30)

    x_40 = _conv_block(p3, filters[4])

    # Nested skip pathways

    # Level 0->1 connections
    x_01 = layers.Conv2DTranspose(filters[0], 2, strides=2, padding="same")(x_10)
    x_01 = layers.Concatenate()([x_00, x_01])
    x_01 = _conv_block(x_01, filters[0])

    # Level 1->2 connections
    x_11 = layers.Conv2DTranspose(filters[1], 2, strides=2, padding="same")(x_20)
    x_11 = layers.Concatenate()([x_10, x_11])
    x_11 = _conv_block(x_11, filters[1])

    # Level 0->2 connections
    x_02 = layers.Conv2DTranspose(filters[0], 2, strides=2, padding="same")(x_11)
    x_02 = layers.Concatenate()([x_00, x_01, x_02])
    x_02 = _conv_block(x_02, filters[0])

    # Level 2->3 connections
    x_21 = layers.Conv2DTranspose(filters[2], 2, strides=2, padding="same")(x_30)
    x_21 = layers.Concatenate()([x_20, x_21])
    x_21 = _conv_block(x_21, filters[2])

    # Level 1->3 connections
    x_12 = layers.Conv2DTranspose(filters[1], 2, strides=2, padding="same")(x_21)
    x_12 = layers.Concatenate()([x_10, x_11, x_12])
    x_12 = _conv_block(x_12, filters[1])

    # Level 0->3 connections
    x_03 = layers.Conv2DTranspose(filters[0], 2, strides=2, padding="same")(x_12)
    x_03 = layers.Concatenate()([x_00, x_01, x_02, x_03])
    x_03 = _conv_block(x_03, filters[0])

    # Level 3->4 connections
    x_31 = layers.Conv2DTranspose(filters[3], 2, strides=2, padding="same")(x_40)
    x_31 = layers.Concatenate()([x_30, x_31])
    x_31 = _conv_block(x_31, filters[3])

    # Level 2->4 connections
    x_22 = layers.Conv2DTranspose(filters[2], 2, strides=2, padding="same")(x_31)
    x_22 = layers.Concatenate()([x_20, x_21, x_22])
    x_22 = _conv_block(x_22, filters[2])

    # Level 1->4 connections
    x_13 = layers.Conv2DTranspose(filters[1], 2, strides=2, padding="same")(x_22)
    x_13 = layers.Concatenate()([x_10, x_11, x_12, x_13])
    x_13 = _conv_block(x_13, filters[1])

    # Level 0->4 connections
    x_04 = layers.Conv2DTranspose(filters[0], 2, strides=2, padding="same")(x_13)
    x_04 = layers.Concatenate()([x_00, x_01, x_02, x_03, x_04])
    x_04 = _conv_block(x_04, filters[0])

    outputs = layers.Conv2D(num_classes, 1, activation="sigmoid", padding="same")(x_04)

    return Model(inputs, outputs, name="UNetPP")


# Otsu's Thresholding (modified from A & P, 2012)
def otsu_threshold(image: np.ndarray) -> np.ndarray:
    """Apply Otsu's thresholding to a single image.

    Args:
        image: (H, W, 3) or (H, W) image in [0, 1].

    Returns:
        mask: (H, W, 1) binary mask in {0, 1}.
    """
    if len(image.shape) == 3 and image.shape[-1] == 3:
        # Convert to grayscale
        gray = np.mean(image, axis=-1)
    else:
        gray = image.copy()

    # Ensure uint8 for histogram
    gray_uint8 = (gray * 255).astype(np.uint8)

    # Otsu's method
    histogram = np.histogram(gray_uint8, bins=256, range=(0, 256))[0]
    total = gray_uint8.size
    sum_total = np.sum(np.arange(256) * histogram)

    weight_bg = 0
    sum_bg = 0
    max_variance = 0
    threshold = 0

    for t in range(256):
        weight_bg += histogram[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += t * histogram[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg

        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            threshold = t

    mask = (gray_uint8 > threshold).astype(np.float32)
    return mask[..., np.newaxis]


def otsu_threshold_batch(images: np.ndarray) -> np.ndarray:
    """Apply Otsu's thresholding to a batch of images.

    Args:
        images: (N, H, W, 3) images in [0, 1].

    Returns:
        masks: (N, H, W, 1) binary masks.
    """
    masks = []
    for i in range(len(images)):
        mask = otsu_threshold(images[i])
        masks.append(mask)
    return np.array(masks)


# Registry
SEG_MODEL_BUILDERS = {
    "UNet": build_unet,
    "UNetPP": build_unetpp,
    # Otsu is not a trainable model; handled separately
}


def build_segmentation_model(model_name, input_shape=None, num_classes=1):
    """Build a segmentation model by name."""
    if model_name == "Otsu":
        return None  # Otsu is not a trainable model
    if model_name not in SEG_MODEL_BUILDERS:
        raise ValueError(
            f"Unknown seg model: {model_name}. "
            f"Choose from {list(SEG_MODEL_BUILDERS.keys()) + ['Otsu']}"
        )
    return SEG_MODEL_BUILDERS[model_name](input_shape, num_classes)
