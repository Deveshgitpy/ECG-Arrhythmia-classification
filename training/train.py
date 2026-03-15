"""
training/train.py
==================
Main training entry point for ECG arrhythmia classification.

Usage
-----
    python training/train.py --config configs/training_config.yaml
    python training/train.py --config configs/training_config.yaml --debug

Pipeline
--------
  1. Set random seeds for reproducibility
  2. Load and validate configuration
  3. Load MIT-BIH dataset with patient-wise split
  4. Build tf.data pipelines (train/val/test)
  5. Build CNN-LSTM model
  6. Compile with loss function and metrics
  7. Train with callbacks (LR schedule, early stopping, checkpointing)
  8. Evaluate on held-out test set
  9. Save results and generate plots

Author: ECG Arrhythmia Classification Project
"""

import argparse
import logging
import os
import random
import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
import yaml

from datasets.mitbih_dataset import MITBIHDataset
from evaluation.metrics import ECGEvaluator
from models.cnn_lstm_model import build_model_from_config, compile_model
from training.loss_functions import (
    compute_class_weights_from_labels,
    get_loss_function,
)
from training.trainer import ECGTrainer, MacroF1Score
from visualization.ecg_visualization import ECGVisualizer

logger = logging.getLogger(__name__)


def set_global_seeds(seed: int = 42) -> None:
    """
    Set all random seeds for full reproducibility.

    Covers: Python random, NumPy, TensorFlow/Keras, CUDA (if available).
    Note: TF deterministic ops may slow down training slightly.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"

    logger.info(f"Random seeds set to {seed} for reproducibility.")


def configure_gpu() -> None:
    """
    Configure GPU memory growth to prevent TF from allocating all GPU memory.

    Allows multiple processes to share a GPU — important for research settings.
    """
    gpus = tf.config.experimental.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"GPU memory growth enabled for {len(gpus)} GPU(s).")
        except RuntimeError as e:
            logger.warning(f"GPU configuration error: {e}")
    else:
        logger.info("No GPUs detected. Training on CPU.")


def load_config(config_path: str) -> dict:
    """
    Load and validate the YAML training configuration.

    Parameters
    ----------
    config_path : str — Path to training_config.yaml

    Returns
    -------
    config : dict — Validated configuration dictionary
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            "Make sure you run from the project root directory."
        )

    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger.info(f"Configuration loaded from: {config_path}")
    return config


def setup_logging(config: dict, debug: bool = False) -> None:
    """
    Set up logging to both console and file.

    Parameters
    ----------
    config : dict — Training configuration
    debug  : bool — Enable DEBUG level logging
    """
    log_cfg = config.get("logging", {})
    log_level = logging.DEBUG if debug else getattr(
        logging, log_cfg.get("level", "INFO").upper(), logging.INFO
    )

    log_file = log_cfg.get("log_file", "outputs/training.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_cfg.get("log_file"):
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def run_training(config: dict) -> None:
    """
    Main training pipeline.

    Parameters
    ----------
    config : dict — Full training configuration
    """
    training_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    eval_cfg = config.get("evaluation", {})

    # ── 1. Setup ──────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info(" ECG Arrhythmia Classification — Training")
    logger.info("=" * 60)

    seed = config.get("seed", 42)
    set_global_seeds(seed)
    configure_gpu()

    # ── 2. Data Loading ───────────────────────────────────────────────────────
    logger.info("\n[Step 1/5] Loading MIT-BIH Arrhythmia Dataset...")

    dataset = MITBIHDataset(
        data_dir=data_cfg.get("raw_data_dir", "data/mitdb"),
        config=config,
        seed=seed,
    )

    # Patient-wise split (no data leakage between patients)
    X_train, X_test, y_train, y_test = dataset.get_train_test_split()

    logger.info(
        f"Data loaded: "
        f"Train={X_train.shape[0]} beats, Test={X_test.shape[0]} beats"
    )

    # ── 3. Class Weight Computation ───────────────────────────────────────────
    logger.info("\n[Step 2/5] Computing class weights for imbalanced data...")

    use_class_weights = training_cfg.get("loss", {}).get("use_class_weights", True)
    class_weights_array = None
    class_weights_dict = None

    if use_class_weights:
        class_weights_array = compute_class_weights_from_labels(
            y_train,
            num_classes=data_cfg.get("num_classes", 5),
        )
        class_weights_dict = dict(enumerate(class_weights_array))

    # ── 4. Build tf.data Pipelines ────────────────────────────────────────────
    logger.info("\n[Step 3/5] Building data pipelines...")

    batch_size = training_cfg.get("batch_size", 64)
    val_split = training_cfg.get("validation_split", 0.15)

    # Split training data further into train and validation (patient-within-set)
    n_train = len(X_train)
    n_val = int(n_train * val_split)
    n_fit = n_train - n_val

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_train)

    X_fit, y_fit = X_train[perm[:n_fit]], y_train[perm[:n_fit]]
    X_val, y_val = X_train[perm[n_fit:]], y_train[perm[n_fit:]]

    logger.info(
        f"Train: {X_fit.shape[0]} | Validation: {X_val.shape[0]} | Test: {X_test.shape[0]}"
    )

    augment_cfg = config.get("augmentation", {})
    augment = augment_cfg.get("enabled", True)

    train_dataset = dataset.build_tf_dataset(
        X_fit, y_fit,
        batch_size=batch_size,
        shuffle=True,
        augment=augment,
        use_class_weights=use_class_weights,
    )
    val_dataset = dataset.build_tf_dataset(
        X_val, y_val,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        use_class_weights=False,
    )
    test_dataset = dataset.build_tf_dataset(
        X_test, y_test,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        use_class_weights=False,
    )

    # ── 5. Build and Compile Model ────────────────────────────────────────────
    logger.info("\n[Step 4/5] Building CNN-LSTM model...")

    model = build_model_from_config(config)
    model.summary(print_fn=logger.info)

    # Loss function
    loss_cfg = training_cfg.get("loss", {})
    loss_fn = get_loss_function(
        loss_name=loss_cfg.get("name", "categorical_crossentropy"),
        class_weights=class_weights_array,
        label_smoothing=loss_cfg.get("label_smoothing", 0.1),
    )

    # Optimizer
    opt_cfg = training_cfg.get("optimizer", {})
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=opt_cfg.get("learning_rate", 0.001),
        beta_1=opt_cfg.get("beta_1", 0.9),
        beta_2=opt_cfg.get("beta_2", 0.999),
        epsilon=opt_cfg.get("epsilon", 1e-7),
        clipnorm=opt_cfg.get("clipnorm", 1.0),
    )

    # Metrics including MacroF1Score for early stopping
    num_classes = data_cfg.get("num_classes", 5)
    metrics = [
        tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        MacroF1Score(num_classes=num_classes, name="f1_score"),
    ]

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=metrics,
    )

    logger.info("Model compiled successfully.")

    # ── 6. Train ──────────────────────────────────────────────────────────────
    logger.info("\n[Step 5/5] Training model...")

    trainer = ECGTrainer(
        model=model,
        config=config,
        output_dir="outputs",
    )

    history = trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )

    # Log training summary
    summary = trainer.get_training_summary()
    logger.info("\nTraining Summary:")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")

    # ── 7. Evaluate on Test Set ───────────────────────────────────────────────
    logger.info("\n[Evaluation] Running evaluation on held-out test set...")

    output_dir = eval_cfg.get("output_dir", "outputs/predictions")
    os.makedirs(output_dir, exist_ok=True)

    evaluator = ECGEvaluator(
        model=model,
        num_classes=num_classes,
        class_names=["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"],
        output_dir=output_dir,
    )

    results = evaluator.evaluate(X_test, y_test)

    logger.info("\n" + "=" * 60)
    logger.info(" FINAL TEST RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Overall Accuracy:  {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    logger.info(f"  Macro F1-Score:    {results['macro_f1']:.4f}")
    logger.info(f"  Weighted F1-Score: {results['weighted_f1']:.4f}")
    logger.info(f"  Macro AUC-ROC:     {results.get('macro_auc', 0):.4f}")
    logger.info("=" * 60)
    logger.info(f"\nClassification Report:\n{results['classification_report']}")

    # ── 8. Visualizations ─────────────────────────────────────────────────────
    if eval_cfg.get("generate_plots", True):
        logger.info("\nGenerating visualizations...")

        visualizer = ECGVisualizer(output_dir=output_dir)

        # Confusion matrix
        visualizer.plot_confusion_matrix(
            y_true=y_test,
            y_pred=results["y_pred"],
            class_names=["N", "S", "V", "F", "Q"],
            title="Arrhythmia Classification — Confusion Matrix",
        )

        # Training curves
        visualizer.plot_training_curves(history=history.history)

        # ROC curves
        if "y_prob" in results:
            visualizer.plot_roc_curves(
                y_true=y_test,
                y_prob=results["y_prob"],
                class_names=["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"],
            )

        logger.info(f"Plots saved to: {output_dir}")

    logger.info("\nTraining pipeline complete.")
    return results


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Train ECG Arrhythmia Classification Model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to the training configuration YAML file.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Setup logging
    setup_logging(config, debug=args.debug)

    # Run training
    try:
        run_training(config)
    except FileNotFoundError as e:
        logger.error(str(e))
        logger.error(
            "Did you download the MIT-BIH dataset? "
            "See data/dataset_instructions.md for instructions."
        )
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Training interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"Unexpected error during training: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
