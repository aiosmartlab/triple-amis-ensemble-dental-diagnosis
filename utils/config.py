"""
Configuration and hyperparameters for A-TDCS framework.
All values follow Table 4 of the paper.
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")  # expects subfolders: Normal, SAP, AAP, CAA
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Dataset
NUM_CLASSES = 4  # Normal, SAP, AAP, CAA
CLASS_NAMES = ["Normal", "SAP", "AAP", "CAA"]
TRAIN_RATIO = 0.73
TEST_RATIO = 0.27
RANDOM_SEED = 42

# Image sizes
IMG_SIZE_DEFAULT = (224, 224)   # DenseNet121, EfficientNetB0, EfficientNetB1
IMG_SIZE_VIT = (224, 224)       # ViT-Base

# Training hyperparameters (Table 4)
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Per-model training config (Table 4)
MODEL_CONFIGS = {
    "DenseNet121": {
        "lr": 1e-3, "batch_size": 32, "epochs": 100, "weight_decay": 1e-4,
    },
    "EfficientNetB0": {
        "lr": 1e-3, "batch_size": 32, "epochs": 150, "weight_decay": 1e-5,
    },
    "EfficientNetB1": {
        "lr": 1e-3, "batch_size": 32, "epochs": 150, "weight_decay": 1e-5,
    },
    "ViT-Base": {
        "lr": 1e-4, "batch_size": 16, "epochs": 300, "weight_decay": 1e-4,
    },
}

# Heterogeneous ensemble composition (Section 3.4)
ENSEMBLE_COMPOSITION = {
    "DenseNet121": 6,
    "EfficientNetB0": 9,
    "EfficientNetB1": 6,
    "ViT-Base": 1,
}
TOTAL_ENSEMBLE_MODELS = sum(ENSEMBLE_COMPOSITION.values())  # 22

# Augmentation methods (Section 3.2.1)
AUGMENTATION_METHODS = [
    "rotation",
    "flipping",
    "scaling",
    "brightness",
    "contrast",
    "color_jitter",
    "mixup",
]
NUM_AUG_METHODS = len(AUGMENTATION_METHODS)  # J = 7

# Augmentation ranges (Table 4)
AUG_ROTATION_RANGE = (0, 360)
AUG_SCALE_RANGE = (0.8, 1.2)
AUG_BRIGHTNESS_RANGE = (0.5, 1.5)
AUG_CONTRAST_RANGE = (0.5, 1.5)
AUG_COLOR_JITTER = 0.05  # ±0.05 for each channel
AUG_MIXUP_ALPHA_RANGE = (0.1, 0.4)

# np-AMIS parameters (Section 3.2.2, Table 4)
NP_AMIS_MAX_ITER = 50          # I = 50
NP_AMIS_F1 = 2.0              # Scaling factor F1
NP_AMIS_CR = 0.8              # Crossover rate
NP_AMIS_NUM_IB = 8            # 8 Intelligence Boxes (Eqs 3-10)
# Probability selection scaling factors (Eq 11)
NP_AMIS_F2 = 1.0              # for N_e
NP_AMIS_F3 = 2.0              # for A_e
NP_AMIS_F4 = 2.0              # for I_e

# pop-AMIS parameters (Section 3.5, Table 4)
POP_AMIS_ALPHA = 0.08         # Evaporation rate α
POP_AMIS_G1 = 2.0             # Scaling factor G1
POP_AMIS_G2 = 3.0             # Scaling factor G2
POP_AMIS_OMEGA = 0.05         # Inertia weight ω for PSO-style IB
POP_AMIS_CR = 0.8             # Crossover rate
POP_AMIS_B = 1.0              # Spiral constant b for WOA-style IB
POP_AMIS_NUM_IB = 8           # 8 Intelligence Boxes (Eqs 14-21)
POP_AMIS_F_SCALE = 0.7        # Scaling factor F in Eq 22
# Scaling factors for Eq 22
POP_AMIS_H1 = 3.0             # for N_b
POP_AMIS_H2 = 1.0             # for A_b
POP_AMIS_H3 = 3.0             # for S_b
POP_AMIS_POP_SIZE = 10        # Number of work packages
POP_AMIS_MAX_ITER = 50        # Maximum iterations

# Quick-evaluation mode (fewer epochs for AMIS fitness eval)
AMIS_EVAL_EPOCHS = 10

# Segmentation (Section 3.3, Table 4)
SEG_IMG_SIZE = (256, 256)
SEG_BATCH_SIZE = 8
SEG_EPOCHS = 50
SEG_LEARNING_RATE = 1e-4
SEG_MODEL_NAMES = ["UNet", "UNetPP", "Otsu"]
NUM_SEG_MODELS = len(SEG_MODEL_NAMES)

# Mask directory
SEG_MASK_DIR = os.path.join(BASE_DIR, "masks")

# pop-AMIS for segmentation fusion
SEG_AMIS_MAX_ITER = 20

# Total augmented images per iteration
AMIS_NT = 500

# Fusion strategies to compare (Section 3.5)
FUSION_STRATEGIES = [
    "AMIS", "MV", "UWA", "DE", "PSO", "GA", "WOA", "ABC", "ACO",
]
