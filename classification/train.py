

import os
import numpy as np
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from utils import config
from utils.utils import get_img_size, get_model_config, set_seed
from classification.models import build_model
from classification.augmentation import generate_augmented_data


def train_single_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    aug_weights: np.ndarray = None,
    epochs: int = None,
    batch_size: int = None,
    save_path: str = None,
    freeze_base: bool = True,
):
    """Train a single CNN model, optionally with AMIS-optimized augmentation.

    Args:
        model_name: One of DenseNet121, EfficientNetB0, EfficientNetB1, ViT-Base.
        X_train, y_train: Training data.
        X_val, y_val: Validation data.
        aug_weights: AMIS solution vector for augmentation. None = no augmentation.
        epochs: Training epochs (defaults to model-specific config from Table 4).
        batch_size: Batch size (defaults to model-specific config from Table 4).
        save_path: Path to save best model weights.
        freeze_base: Whether to freeze pretrained layers.

    Returns:
        model: Trained Keras model.
        history: Training history object.
    """
    mcfg = get_model_config(model_name)
    epochs = epochs or mcfg["epochs"]
    batch_size = batch_size or mcfg["batch_size"]
    lr = mcfg["lr"]
    weight_decay = mcfg["weight_decay"]

    if save_path is None:
        save_path = os.path.join(config.MODEL_SAVE_DIR, f"{model_name}_best.keras")

    # Apply augmentation if weights provided
    if aug_weights is not None:
        X_train_aug, y_train_aug = generate_augmented_data(
            X_train, y_train, aug_weights
        )
        print(f"[train] Augmented: {X_train.shape[0]} -> {X_train_aug.shape[0]} images")
    else:
        X_train_aug, y_train_aug = X_train, y_train

    # Build model
    model = build_model(model_name, freeze_base=freeze_base)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            save_path,
            monitor="val_accuracy",
            save_best_only=True,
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

    print(f"[train] Training {model_name} | epochs={epochs} | batch={batch_size} | lr={lr}")
    history = model.fit(
        X_train_aug, y_train_aug,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    return model, history


def quick_evaluate(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    aug_weights: np.ndarray,
    epochs: int = None,
):
    """Quick training for AMIS fitness evaluation (fewer epochs, no saving).

    Returns:
        val_accuracy (float)
    """
    epochs = epochs or config.AMIS_EVAL_EPOCHS

    # Apply augmentation
    X_aug, y_aug = generate_augmented_data(X_train, y_train, aug_weights)

    mcfg = get_model_config(model_name)

    # Build model
    model = build_model(model_name, freeze_base=True)
    model.compile(
        optimizer=Adam(learning_rate=mcfg["lr"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Train quickly
    history = model.fit(
        X_aug, y_aug,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=mcfg["batch_size"],
        verbose=0,
    )

    val_acc = max(history.history["val_accuracy"])
    return val_acc
