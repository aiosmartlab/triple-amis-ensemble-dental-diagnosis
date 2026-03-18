"""
Training and evaluation pipeline for segmentation models in A-TDCS framework.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from utils import config
from segmentation.segmentation_models import build_segmentation_model


# Loss functions and metrics
def dice_coefficient(y_true, y_pred, smooth=1.0):
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


def iou_metric(y_true, y_pred, threshold=0.5):
    y_pred_bin = tf.cast(y_pred > threshold, tf.float32)
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.reshape(y_pred_bin, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + 1e-7) / (union + 1e-7)


# Training
def train_segmentation_model(
    model_name: str,
    X_train: np.ndarray,
    M_train: np.ndarray,
    X_val: np.ndarray,
    M_val: np.ndarray,
    epochs: int = None,
    batch_size: int = None,
    save_path: str = None,
):
    """Train a single segmentation model (U-Net or U-Net++).

    Returns:
        model, history
    """
    epochs = epochs or config.SEG_EPOCHS
    batch_size = batch_size or config.SEG_BATCH_SIZE

    if save_path is None:
        save_path = os.path.join(config.MODEL_SAVE_DIR, f"{model_name}_seg_best.keras")

    model = build_segmentation_model(model_name)
    if model is None:
        raise ValueError(f"Cannot train non-trainable model: {model_name}")

    model.compile(
        optimizer=Adam(learning_rate=config.SEG_LEARNING_RATE),
        loss=bce_dice_loss,
        metrics=[dice_coefficient, iou_metric],
    )

    callbacks = [
        EarlyStopping(
            monitor="val_dice_coefficient",
            patience=10,
            restore_best_weights=True,
            mode="max",
            verbose=1,
        ),
        ModelCheckpoint(
            save_path,
            monitor="val_dice_coefficient",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    print(f"[seg_train] Training {model_name} | epochs={epochs} | batch={batch_size}")
    history = model.fit(
        X_train, M_train,
        validation_data=(X_val, M_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    return model, history


def quick_seg_evaluate(
    model_name: str,
    X_train: np.ndarray,
    M_train: np.ndarray,
    X_val: np.ndarray,
    M_val: np.ndarray,
    epochs: int = None,
):
    """Quick training for pop-AMIS fitness evaluation.

    Returns:
        val_dice (float)
    """
    epochs = epochs or 5

    model = build_segmentation_model(model_name)
    if model is None:
        return 0.0

    model.compile(
        optimizer=Adam(learning_rate=config.SEG_LEARNING_RATE),
        loss=bce_dice_loss,
        metrics=[dice_coefficient, iou_metric],
    )
    hist = model.fit(
        X_train, M_train,
        validation_data=(X_val, M_val),
        epochs=epochs,
        batch_size=config.SEG_BATCH_SIZE,
        verbose=0,
    )
    return max(hist.history["val_dice_coefficient"])


# Numpy-based metrics for evaluation
def compute_seg_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold=0.5):
    """Compute segmentation metrics on numpy arrays.

    Args:
        y_true: (N, H, W, 1) ground truth binary masks
        y_pred: (N, H, W, 1) predicted probability masks

    Returns:
        dict with dice, iou, pixel_accuracy
    """
    pred_bin = (y_pred > threshold).astype(np.float32)
    true_flat = y_true.flatten()
    pred_flat = pred_bin.flatten()

    intersection = np.sum(true_flat * pred_flat)
    union = np.sum(true_flat) + np.sum(pred_flat) - intersection

    dice = (2.0 * intersection + 1e-7) / (np.sum(true_flat) + np.sum(pred_flat) + 1e-7)
    iou = (intersection + 1e-7) / (union + 1e-7)
    pixel_acc = np.mean(true_flat == pred_flat)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "pixel_accuracy": float(pixel_acc),
    }
