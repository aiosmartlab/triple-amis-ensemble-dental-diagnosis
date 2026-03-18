"""
Utility functions for A-TDCS framework.
"""

import os
import random
import numpy as np
import tensorflow as tf

from utils import config


def set_seed(seed=None):
    """Set random seed for reproducibility."""
    seed = seed or config.RANDOM_SEED
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_img_size(model_name: str) -> tuple:
    """Return (H, W) image size for a given model name."""
    if model_name == "ViT-Base":
        return config.IMG_SIZE_VIT
    return config.IMG_SIZE_DEFAULT


def get_model_config(model_name: str) -> dict:
    """Return training config dict for a given model name."""
    return config.MODEL_CONFIGS.get(model_name, {
        "lr": config.LEARNING_RATE,
        "batch_size": config.BATCH_SIZE,
        "epochs": 100,
        "weight_decay": config.WEIGHT_DECAY,
    })
