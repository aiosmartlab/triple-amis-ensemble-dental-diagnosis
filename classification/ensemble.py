
import numpy as np
from tensorflow.keras.models import load_model

from utils import config
from classification.models import build_model


def build_heterogeneous_ensemble(num_classes=None, freeze_base=True):
    """Build the full 22-model heterogeneous ensemble as described in Section 3.4.

    Returns:
        models: List of 22 Keras models.
        model_names: List of 22 model name strings.
    """
    models = []
    model_names = []

    for arch_name, count in config.ENSEMBLE_COMPOSITION.items():
        for idx in range(count):
            model = build_model(arch_name, num_classes=num_classes, freeze_base=freeze_base)
            models.append(model)
            model_names.append(f"{arch_name}_{idx}")

    print(f"[ensemble] Built {len(models)} models: "
          f"{dict(config.ENSEMBLE_COMPOSITION)}")
    return models, model_names


def ensemble_predict(
    models: list,
    X: np.ndarray,
    model_weights: np.ndarray = None,
) -> np.ndarray:
    """Weighted ensemble prediction from multiple CNN models.

    Implements Eq (13): U_ik^t = sum(Z_ij^t * V_jk^t) for j=1..J
    where Z_ij^t are normalized weights and V_jk^t are model predictions.

    Args:
        models: List of trained Keras models.
        X: Input images (N, H, W, 3).
        model_weights: Weight for each model's prediction (Z values).
                       If None, equal weights (UWA strategy).

    Returns:
        predictions: (N, num_classes) weighted average softmax probabilities.
    """
    n_models = len(models)
    if model_weights is None:
        model_weights = np.ones(n_models) / n_models
    else:
        model_weights = np.array(model_weights)
        model_weights = model_weights / model_weights.sum()

    weighted_preds = None
    for i, model in enumerate(models):
        preds = model.predict(X, verbose=0)
        if weighted_preds is None:
            weighted_preds = model_weights[i] * preds
        else:
            weighted_preds += model_weights[i] * preds

    return weighted_preds


def ensemble_predict_majority_voting(
    models: list,
    X: np.ndarray,
) -> np.ndarray:
    """Majority Voting (MV) fusion strategy.

    Each model votes for a class; the class with most votes wins.

    Returns:
        predictions: (N, num_classes) one-hot style vote counts (normalized).
    """
    n_models = len(models)
    all_preds = []
    for model in models:
        preds = model.predict(X, verbose=0)
        all_preds.append(np.argmax(preds, axis=1))

    all_preds = np.array(all_preds)  # (n_models, N)
    n_samples = X.shape[0]
    num_classes = models[0].output_shape[-1]

    vote_matrix = np.zeros((n_samples, num_classes))
    for i in range(n_models):
        for s in range(n_samples):
            vote_matrix[s, all_preds[i, s]] += 1

    # Normalize
    vote_matrix = vote_matrix / n_models
    return vote_matrix


def ensemble_accuracy(
    models: list,
    X: np.ndarray,
    y_true: np.ndarray,
    model_weights: np.ndarray = None,
) -> float:
    """Compute ensemble accuracy.

    Args:
        y_true: One-hot encoded true labels.
    """
    preds = ensemble_predict(models, X, model_weights)
    y_pred = np.argmax(preds, axis=1)
    y_true_cls = np.argmax(y_true, axis=1)
    return float(np.mean(y_pred == y_true_cls))


def make_ensemble_fitness_fn(models, X_val, y_val):
    """Create fitness function for pop-AMIS ensemble fusion optimization.

    Pre-computes all model predictions to avoid recomputing during optimization.

    Args:
        models: List of trained models.
        X_val: Validation images.
        y_val: Validation labels (one-hot).

    Returns:
        fitness function: Callable(Z_vector) -> accuracy (float).
    """
    cached_preds = []
    print("[ensemble] Pre-computing model predictions for AMIS fitness...")
    for i, model in enumerate(models):
        pred = model.predict(X_val, verbose=0)
        cached_preds.append(pred)
        if (i + 1) % 5 == 0:
            print(f"  Computed {i + 1}/{len(models)} predictions")
    print(f"  All {len(models)} predictions cached.")

    y_true_cls = np.argmax(y_val, axis=1)

    def fitness(Z_vector):
        # Normalize weights
        w = np.abs(Z_vector) + 1e-10
        w = w / w.sum()

        # Weighted fusion (Eq 13)
        weighted_preds = np.zeros_like(cached_preds[0])
        for i, pred in enumerate(cached_preds):
            weighted_preds += w[i] * pred

        y_pred = np.argmax(weighted_preds, axis=1)
        accuracy = float(np.mean(y_pred == y_true_cls))
        return accuracy

    return fitness
