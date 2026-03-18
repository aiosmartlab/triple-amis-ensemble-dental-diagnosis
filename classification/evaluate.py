

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import pandas as pd

from utils import config


def compute_metrics(y_true_onehot: np.ndarray, y_pred_probs: np.ndarray):
    """Compute classification metrics (Eqs 15-18).

    Args:
        y_true_onehot: One-hot encoded true labels (N, C).
        y_pred_probs: Predicted probabilities (N, C).

    Returns:
        dict with accuracy, precision, recall, f1 (macro-averaged as per paper).
    """
    y_true = np.argmax(y_true_onehot, axis=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def print_classification_report(
    y_true_onehot: np.ndarray,
    y_pred_probs: np.ndarray,
    class_names: list = None,
    title: str = "",
):
    """Print sklearn classification report."""
    y_true = np.argmax(y_true_onehot, axis=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    print(f"\n{'=' * 60}")
    print(f"Classification Report: {title}")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


def plot_confusion_matrix(
    y_true_onehot: np.ndarray,
    y_pred_probs: np.ndarray,
    class_names: list = None,
    title: str = "Confusion Matrix",
    save_path: str = None,
):
    """Plot and optionally save a confusion matrix."""
    y_true = np.argmax(y_true_onehot, axis=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[evaluate] Confusion matrix saved: {save_path}")
    plt.close(fig)


def plot_training_history(history, model_name: str, save_dir: str = None):
    """Plot accuracy and loss curves from a Keras training history."""
    save_dir = save_dir or config.RESULTS_DIR

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history["accuracy"], label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title(f"{model_name} - Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    # Loss
    ax2.plot(history.history["loss"], label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title(f"{model_name} - Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"{model_name}_training_curves.png")
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"[evaluate] Training curves saved: {save_path}")
    plt.close(fig)


def plot_amis_convergence(history: list, title: str, save_path: str = None):
    """Plot AMIS optimization convergence."""
    iterations = [h["iteration"] for h in history]
    best_acc = [h.get("best_accuracy", h.get("accuracy", 0)) for h in history]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iterations, best_acc, "b-o", markersize=4, label="Best Accuracy")

    if "mean_accuracy" in history[0]:
        mean_acc = [h["mean_accuracy"] for h in history]
        ax.plot(iterations, mean_acc, "r--s", markersize=3, label="Mean Accuracy")

    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[evaluate] Convergence plot saved: {save_path}")
    plt.close(fig)


def build_comparison_table(results: dict, save_path: str = None):
    """Build a comparison table of different methods/models.

    Args:
        results: dict of {method_name: metrics_dict}
        save_path: Optional CSV path.

    Returns:
        pd.DataFrame
    """
    df = pd.DataFrame(results).T
    df.index.name = "Method"
    df = df.round(4)

    print("\n" + "=" * 70)
    print("COMPARISON TABLE")
    print("=" * 70)
    print(df.to_string())

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path)
        print(f"\n[evaluate] Comparison table saved: {save_path}")

    return df
