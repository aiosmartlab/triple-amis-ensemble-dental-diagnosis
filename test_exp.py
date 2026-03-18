import os
import json
import numpy as np
from functools import partial

from utils import config
from utils.utils import set_seed, get_img_size, get_model_config
from classification.data_loader import load_dataset
from classification.train import train_single_model, quick_evaluate
from classification.ensemble import (
    build_heterogeneous_ensemble,
    ensemble_predict,
    ensemble_predict_majority_voting,
    ensemble_accuracy,
    make_ensemble_fitness_fn,
)
from classification.evaluate import (
    compute_metrics,
    print_classification_report,
    plot_confusion_matrix,
    plot_training_history,
    plot_amis_convergence,
    build_comparison_table,
)
from amis import NpAMIS, PopAMIS


# Fitness function factory for np-AMIS
def make_fitness_fn(model_name, X_train, y_train, X_val, y_val):
    """Create a fitness function that evaluates augmentation weights."""
    def fitness(Y_vector):
        acc = quick_evaluate(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            aug_weights=Y_vector,
        )
        return acc
    return fitness


# Train a single model instance
def run_single_model_experiment(
    model_name, X_train, y_train, X_val, y_val, X_test, y_test,
    aug_weights=None, tag="baseline", model_idx=0,
):
    """Train and evaluate a single model. Returns (model, metrics, preds)."""
    print(f"\n{'#' * 60}")
    print(f"# Training {model_name} [{tag}] (instance {model_idx})")
    print(f"{'#' * 60}")

    save_path = os.path.join(
        config.MODEL_SAVE_DIR, f"{model_name}_{tag}_{model_idx}_best.keras"
    )

    model, history = train_single_model(
        model_name=model_name,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        aug_weights=aug_weights,
        save_path=save_path,
    )

    # Plot training curves
    plot_training_history(
        history, f"{model_name}_{tag}_{model_idx}",
        save_dir=config.RESULTS_DIR,
    )

    # Evaluate on test set
    preds = model.predict(X_test, verbose=0)
    metrics = compute_metrics(y_test, preds)
    print(f"[{model_name} {tag} #{model_idx}] Test accuracy: {metrics['accuracy']:.4f}")

    return model, metrics, preds


# Main experiment
def main():
    set_seed(config.RANDOM_SEED)

    # STEP 1: Load dataset
    print("\n" + "=" * 60)
    print("STEP 1: Loading dataset")
    print("=" * 60)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = \
        load_dataset(model_name="DenseNet121")

    # STEP 2: np-AMIS Augmentation Optimization
    print("\n" + "=" * 60)
    print("STEP 2: np-AMIS Augmentation Optimization")
    print("=" * 60)

    # Use DenseNet121 as representative model for fitness evaluation (fastest)
    fitness_fn = make_fitness_fn("DenseNet121", X_train, y_train, X_val, y_val)

    np_optimizer = NpAMIS(fitness_fn=fitness_fn)
    np_result = np_optimizer.optimize()

    plot_amis_convergence(
        np_result["history"],
        "np-AMIS Augmentation Convergence",
        save_path=os.path.join(config.RESULTS_DIR, "np_amis_convergence.png"),
    )

    # Save np-AMIS results
    np_result_save = {
        "best_weights": np_result["best_weights"].tolist(),
        "best_accuracy": float(np_result["best_accuracy"]),
    }
    with open(os.path.join(config.RESULTS_DIR, "np_amis_result.json"), "w") as f:
        json.dump(np_result_save, f, indent=2)

    optimal_aug_weights = np_result["best_vector"]

    # STEP 3: Train Heterogeneous Ensemble (22 CNNs)
    print("\n" + "=" * 60)
    print("STEP 3: Training Heterogeneous Ensemble (22 CNNs)")
    print("=" * 60)

    all_models = []
    all_model_names = []
    all_metrics = {}
    all_preds = []

    for arch_name, count in config.ENSEMBLE_COMPOSITION.items():
        for idx in range(count):
            model, metrics, preds = run_single_model_experiment(
                model_name=arch_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                aug_weights=optimal_aug_weights,
                tag="amis_aug",
                model_idx=idx,
            )
            model_tag = f"{arch_name}_{idx}"
            all_models.append(model)
            all_model_names.append(model_tag)
            all_metrics[model_tag] = metrics
            all_preds.append(preds)

    print(f"\nTrained {len(all_models)} models total.")

    # STEP 4: pop-AMIS Decision Fusion Optimization
    print("\n" + "=" * 60)
    print("STEP 4: pop-AMIS Decision Fusion Optimization")
    print("=" * 60)

    # Create fitness function for ensemble fusion
    ensemble_fitness_fn = make_ensemble_fitness_fn(all_models, X_val, y_val)

    pop_optimizer = PopAMIS(
        fitness_fn=ensemble_fitness_fn,
        J=len(all_models),  # 22 weights
        max_iter=config.POP_AMIS_MAX_ITER,
        pop_size=config.POP_AMIS_POP_SIZE,
    )
    pop_result = pop_optimizer.optimize()

    plot_amis_convergence(
        pop_result["history"],
        "pop-AMIS Decision Fusion Convergence",
        save_path=os.path.join(config.RESULTS_DIR, "pop_amis_convergence.png"),
    )

    # Save pop-AMIS results
    pop_result_save = {
        "best_weights": pop_result["best_weights"].tolist(),
        "best_accuracy": float(pop_result["best_accuracy"]),
    }
    with open(os.path.join(config.RESULTS_DIR, "pop_amis_result.json"), "w") as f:
        json.dump(pop_result_save, f, indent=2)

    optimal_fusion_weights = pop_result["best_weights"]

    # STEP 5: Evaluate all fusion strategies
    print("\n" + "=" * 60)
    print("STEP 5: Evaluate Fusion Strategies")
    print("=" * 60)

    # A-TDCS-AMIS (proposed)
    amis_preds = ensemble_predict(all_models, X_test, optimal_fusion_weights)
    amis_metrics = compute_metrics(y_test, amis_preds)
    all_metrics["A-TDCS-AMIS"] = amis_metrics

    # Majority Voting (MV)
    mv_preds = ensemble_predict_majority_voting(all_models, X_test)
    mv_metrics = compute_metrics(y_test, mv_preds)
    all_metrics["A-TDCS-MV"] = mv_metrics

    # Unweighted Average (UWA)
    uwa_preds = ensemble_predict(all_models, X_test, None)
    uwa_metrics = compute_metrics(y_test, uwa_preds)
    all_metrics["A-TDCS-UWA"] = uwa_metrics

    print(f"\n[A-TDCS-AMIS] Accuracy: {amis_metrics['accuracy']:.4f}")
    print(f"[A-TDCS-MV]   Accuracy: {mv_metrics['accuracy']:.4f}")
    print(f"[A-TDCS-UWA]  Accuracy: {uwa_metrics['accuracy']:.4f}")

    # STEP 6: Final Comparison and Reporting
    print("\n" + "=" * 60)
    print("STEP 6: Final Comparison")
    print("=" * 60)

    comparison_df = build_comparison_table(
        all_metrics,
        save_path=os.path.join(config.RESULTS_DIR, "comparison_table.csv"),
    )

    # Confusion matrices for ensemble strategies
    for tag, preds_arr, label in [
        ("amis", amis_preds, "A-TDCS-AMIS"),
        ("mv", mv_preds, "A-TDCS-MV"),
        ("uwa", uwa_preds, "A-TDCS-UWA"),
    ]:
        print_classification_report(y_test, preds_arr, class_names, title=label)
        plot_confusion_matrix(
            y_test, preds_arr, class_names,
            title=f"Confusion Matrix - {label}",
            save_path=os.path.join(config.RESULTS_DIR, f"cm_{tag}.png"),
        )

    # STEP 7: Ensemble Segmentation
    print("\n" + "=" * 60)
    print("STEP 7: Ensemble Image Segmentation with pop-AMIS")
    print("=" * 60)

    from segmentation import run_ensemble_segmentation
    seg_results = run_ensemble_segmentation()

    # Done
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print(f"Results saved to: {config.RESULTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
