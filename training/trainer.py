"""
training/trainer.py
====================
Training loop, callbacks, and learning rate scheduling.

This module wraps Keras training with:
  - Custom F1-score metric tracking
  - Cosine annealing learning rate schedule with warm-up
  - Early stopping on validation F1 (macro)
  - ModelCheckpoint saving best model
  - TensorBoard logging
  - Per-epoch console reporting

Author: ECG Arrhythmia Classification Project
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Custom Keras Metric: Macro F1-Score
# ─────────────────────────────────────────────────────────────────────────────

class MacroF1Score(keras.metrics.Metric):
    """
    Macro-averaged F1 score metric for multi-class classification.

    Tracks true positives, false positives, and false negatives per class
    across batches, then computes F1 at epoch end.

    Macro averaging: compute F1 per class, then average.
    This treats all classes equally regardless of frequency — important
    for imbalanced ECG arrhythmia datasets.

    Parameters
    ----------
    num_classes : int  — Number of arrhythmia classes
    name        : str  — Metric name for logging
    threshold   : float — Minimum probability to assign a class (default: 0.5)
    """

    def __init__(
        self,
        num_classes: int = 5,
        name: str = "f1_score",
        threshold: float = 0.5,
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.threshold = threshold

        # Accumulate TP, FP, FN across all batches in an epoch
        self.true_positives = self.add_weight(
            name="tp", shape=(num_classes,), initializer="zeros"
        )
        self.false_positives = self.add_weight(
            name="fp", shape=(num_classes,), initializer="zeros"
        )
        self.false_negatives = self.add_weight(
            name="fn", shape=(num_classes,), initializer="zeros"
        )

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: Optional[tf.Tensor] = None,
    ) -> None:
        """Update TP/FP/FN counts from a batch."""
        # Convert probabilities to predicted class indices
        y_pred_classes = tf.argmax(y_pred, axis=-1)
        y_true_classes = tf.argmax(y_true, axis=-1)

        for cls in range(self.num_classes):
            # Create binary masks for this class
            pred_positive = tf.equal(y_pred_classes, cls)
            true_positive_mask = tf.equal(y_true_classes, cls)

            # TP: predicted cls AND true cls
            tp = tf.reduce_sum(
                tf.cast(pred_positive & true_positive_mask, tf.float32)
            )
            # FP: predicted cls BUT NOT true cls
            fp = tf.reduce_sum(
                tf.cast(pred_positive & ~true_positive_mask, tf.float32)
            )
            # FN: NOT predicted cls BUT IS true cls
            fn = tf.reduce_sum(
                tf.cast(~pred_positive & true_positive_mask, tf.float32)
            )

            self.true_positives[cls].assign_add(tp)
            self.false_positives[cls].assign_add(fp)
            self.false_negatives[cls].assign_add(fn)

    def result(self) -> tf.Tensor:
        """Compute macro-averaged F1 score."""
        precision = self.true_positives / (
            self.true_positives + self.false_positives + 1e-7
        )
        recall = self.true_positives / (
            self.true_positives + self.false_negatives + 1e-7
        )
        f1_per_class = 2 * precision * recall / (precision + recall + 1e-7)
        macro_f1 = tf.reduce_mean(f1_per_class)
        return macro_f1

    def reset_state(self) -> None:
        """Reset accumulators at the start of each epoch."""
        self.true_positives.assign(tf.zeros(self.num_classes))
        self.false_positives.assign(tf.zeros(self.num_classes))
        self.false_negatives.assign(tf.zeros(self.num_classes))


# ─────────────────────────────────────────────────────────────────────────────
# Learning Rate Schedules
# ─────────────────────────────────────────────────────────────────────────────

class CosineAnnealingWithWarmup(keras.callbacks.Callback):
    """
    Cosine annealing learning rate schedule with linear warm-up.

    Schedule:
      - Warm-up phase (epochs 0 → warmup_epochs):
          LR linearly increases from 0 to initial_lr
      - Annealing phase (epochs warmup_epochs → total_epochs):
          LR follows cosine decay from initial_lr to min_lr

    This schedule:
      1. Prevents large gradient updates at the start (warm-up)
      2. Allows LR to restart or decay smoothly (cosine)
      3. Avoids oscillation near the minimum (smooth decay)

    Parameters
    ----------
    initial_lr    : float — Peak learning rate after warm-up
    min_lr        : float — Minimum learning rate at end of training
    total_epochs  : int   — Total training epochs
    warmup_epochs : int   — Warm-up epochs
    """

    def __init__(
        self,
        initial_lr: float = 0.001,
        min_lr: float = 1e-6,
        total_epochs: int = 100,
        warmup_epochs: int = 5,
    ) -> None:
        super().__init__()
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self._lr_history: List[float] = []

    def on_epoch_begin(self, epoch: int, logs: Optional[dict] = None) -> None:
        """Update learning rate at the beginning of each epoch."""
        if epoch < self.warmup_epochs:
            # Linear warm-up from 0 to initial_lr
            lr = self.initial_lr * (epoch + 1) / max(self.warmup_epochs, 1)
        else:
            # Cosine annealing from initial_lr to min_lr
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1
            )
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            lr = self.min_lr + (self.initial_lr - self.min_lr) * cosine_decay

        # Apply to optimizer
        tf.keras.backend.set_value(self.model.optimizer.lr, lr)
        self._lr_history.append(lr)
        logger.debug(f"Epoch {epoch+1}: LR = {lr:.6f}")

    def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
        """Log current learning rate."""
        current_lr = float(tf.keras.backend.get_value(self.model.optimizer.lr))
        if logs is not None:
            logs["lr"] = current_lr

    @property
    def lr_history(self) -> List[float]:
        return self._lr_history


# ─────────────────────────────────────────────────────────────────────────────
# Training Progress Logger
# ─────────────────────────────────────────────────────────────────────────────

class TrainingProgressLogger(keras.callbacks.Callback):
    """
    Verbose per-epoch training progress logger.

    Prints a formatted table of train/val metrics including:
    - Loss, Accuracy, F1 (macro), AUC
    - Learning rate
    - Time per epoch
    """

    def __init__(self, log_file: Optional[str] = None) -> None:
        super().__init__()
        self.log_file = log_file
        self._epoch_start_time: float = 0.0

    def on_train_begin(self, logs: Optional[dict] = None) -> None:
        header = (
            f"\n{'Epoch':>6} | {'Loss':>8} | {'Val Loss':>9} | "
            f"{'Acc':>7} | {'Val Acc':>8} | "
            f"{'F1':>7} | {'Val F1':>8} | {'LR':>10}"
        )
        separator = "-" * 80
        print(header)
        print(separator)

    def on_epoch_begin(self, epoch: int, logs: Optional[dict] = None) -> None:
        import time
        self._epoch_start_time = time.time()

    def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
        import time
        logs = logs or {}
        elapsed = time.time() - self._epoch_start_time

        row = (
            f"{epoch+1:>6} | "
            f"{logs.get('loss', 0):>8.4f} | "
            f"{logs.get('val_loss', 0):>9.4f} | "
            f"{logs.get('accuracy', 0):>7.4f} | "
            f"{logs.get('val_accuracy', 0):>8.4f} | "
            f"{logs.get('f1_score', 0):>7.4f} | "
            f"{logs.get('val_f1_score', 0):>8.4f} | "
            f"{logs.get('lr', 0):>10.2e}"
            f"  [{elapsed:.1f}s]"
        )
        print(row)


# ─────────────────────────────────────────────────────────────────────────────
# Trainer Class
# ─────────────────────────────────────────────────────────────────────────────

class ECGTrainer:
    """
    End-to-end training manager for ECG arrhythmia classification.

    Handles:
      - Model compilation with custom metrics
      - Callback assembly (LR schedule, early stopping, checkpointing, TB)
      - Training execution
      - Training history management

    Parameters
    ----------
    model      : keras.Model — Compiled model (or will compile internally)
    config     : dict        — Training configuration from YAML
    output_dir : str         — Directory for saving checkpoints and logs
    """

    def __init__(
        self,
        model: keras.Model,
        config: dict,
        output_dir: str = "outputs",
    ) -> None:
        self.model = model
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._history: Optional[keras.callbacks.History] = None

        training_cfg = config.get("training", {})
        self.epochs = training_cfg.get("epochs", 100)
        self.batch_size = training_cfg.get("batch_size", 64)

        logger.info(
            f"ECGTrainer initialized | epochs={self.epochs} | "
            f"batch_size={self.batch_size}"
        )

    def build_callbacks(self) -> List[keras.callbacks.Callback]:
        """
        Assemble all training callbacks.

        Returns
        -------
        callbacks : list of keras.callbacks.Callback
        """
        callbacks: List[keras.callbacks.Callback] = []
        training_cfg = self.config.get("training", {})
        lr_cfg = training_cfg.get("lr_schedule", {})
        es_cfg = training_cfg.get("early_stopping", {})
        ckpt_cfg = training_cfg.get("checkpointing", {})
        tb_cfg = training_cfg.get("tensorboard", {})
        opt_cfg = training_cfg.get("optimizer", {})
        log_cfg = self.config.get("logging", {})

        # ── Learning Rate Schedule ────────────────────────────────────────────
        if lr_cfg.get("enabled", True):
            lr_callback = CosineAnnealingWithWarmup(
                initial_lr=opt_cfg.get("learning_rate", 0.001),
                min_lr=lr_cfg.get("min_lr", 1e-6),
                total_epochs=self.epochs,
                warmup_epochs=lr_cfg.get("warmup_epochs", 5),
            )
            callbacks.append(lr_callback)
            logger.info("Cosine annealing LR schedule enabled")

        # ── Early Stopping ────────────────────────────────────────────────────
        if es_cfg.get("enabled", True):
            early_stopping = keras.callbacks.EarlyStopping(
                monitor=es_cfg.get("monitor", "val_f1_score"),
                patience=es_cfg.get("patience", 15),
                restore_best_weights=es_cfg.get("restore_best_weights", True),
                mode=es_cfg.get("mode", "max"),
                verbose=1,
            )
            callbacks.append(early_stopping)
            logger.info(
                f"Early stopping: monitor={es_cfg.get('monitor')}, "
                f"patience={es_cfg.get('patience')}"
            )

        # ── Model Checkpointing ───────────────────────────────────────────────
        if ckpt_cfg.get("enabled", True):
            ckpt_dir = Path(ckpt_cfg.get("save_dir", "outputs/checkpoints"))
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = str(ckpt_dir / ckpt_cfg.get("filename", "best_model.h5"))

            model_checkpoint = keras.callbacks.ModelCheckpoint(
                filepath=ckpt_path,
                monitor=ckpt_cfg.get("monitor", "val_f1_score"),
                save_best_only=ckpt_cfg.get("save_best_only", True),
                mode=ckpt_cfg.get("mode", "max"),
                save_weights_only=False,
                verbose=1,
            )
            callbacks.append(model_checkpoint)
            logger.info(f"Checkpointing to: {ckpt_path}")

        # ── TensorBoard ───────────────────────────────────────────────────────
        if tb_cfg.get("enabled", True):
            tb_dir = str(
                Path(tb_cfg.get("log_dir", "outputs/tensorboard"))
            )
            os.makedirs(tb_dir, exist_ok=True)
            tensorboard = keras.callbacks.TensorBoard(
                log_dir=tb_dir,
                histogram_freq=1,
                update_freq=tb_cfg.get("update_freq", "epoch"),
                write_graph=True,
                write_images=False,
            )
            callbacks.append(tensorboard)
            logger.info(f"TensorBoard logs: {tb_dir}")

        # ── CSV Logger ────────────────────────────────────────────────────────
        log_file = log_cfg.get("log_file", "outputs/training.log")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        csv_logger = keras.callbacks.CSVLogger(
            filename=log_file,
            append=False,
        )
        callbacks.append(csv_logger)

        # ── Training Progress Logger ──────────────────────────────────────────
        progress_logger = TrainingProgressLogger(log_file=log_file)
        callbacks.append(progress_logger)

        return callbacks

    def train(
        self,
        train_dataset: tf.data.Dataset,
        val_dataset: tf.data.Dataset,
        class_weights: Optional[Dict[int, float]] = None,
    ) -> keras.callbacks.History:
        """
        Execute the training loop.

        Parameters
        ----------
        train_dataset : tf.data.Dataset — Training data pipeline
        val_dataset   : tf.data.Dataset — Validation data pipeline
        class_weights : dict, optional  — {class_idx: weight} for loss weighting

        Returns
        -------
        history : keras.callbacks.History — Training metrics history
        """
        callbacks = self.build_callbacks()

        logger.info("Starting training...")
        logger.info(f"  Epochs: {self.epochs}")
        logger.info(f"  Batch size: {self.batch_size}")

        # The train dataset includes sample weights as the 3rd element.
        # Keras automatically uses them if dataset yields (X, y, sample_weight).
        self._history = self.model.fit(
            train_dataset,
            epochs=self.epochs,
            validation_data=val_dataset,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=0,  # Use custom logger instead
        )

        logger.info("Training complete.")

        # Report best epoch
        if "val_f1_score" in self._history.history:
            best_epoch = np.argmax(self._history.history["val_f1_score"]) + 1
            best_f1 = max(self._history.history["val_f1_score"])
            logger.info(
                f"Best model: epoch {best_epoch} | val_f1={best_f1:.4f}"
            )

        return self._history

    def add_f1_metric(self, num_classes: int = 5) -> None:
        """
        Recompile model with MacroF1Score metric added.

        This must be called before training to enable F1-based early stopping
        and checkpointing.

        Parameters
        ----------
        num_classes : int — Number of arrhythmia classes
        """
        f1_metric = MacroF1Score(num_classes=num_classes, name="f1_score")

        # Recompile keeping existing optimizer and loss
        self.model.compile(
            optimizer=self.model.optimizer,
            loss=self.model.loss,
            metrics=self.model.metrics + [f1_metric],
        )
        logger.info("MacroF1Score metric added to model.")

    @property
    def history(self) -> Optional[keras.callbacks.History]:
        """Return training history (None if not yet trained)."""
        return self._history

    def get_training_summary(self) -> dict:
        """
        Return a summary of training results.

        Returns
        -------
        summary : dict with keys for final metrics and best epoch
        """
        if self._history is None:
            return {}

        h = self._history.history
        n_epochs = len(h.get("loss", []))

        summary = {
            "total_epochs": n_epochs,
            "final_train_loss": h["loss"][-1] if h.get("loss") else None,
            "final_val_loss": h["val_loss"][-1] if h.get("val_loss") else None,
            "final_train_acc": h["accuracy"][-1] if h.get("accuracy") else None,
            "final_val_acc": h["val_accuracy"][-1] if h.get("val_accuracy") else None,
        }

        if h.get("val_f1_score"):
            best_idx = np.argmax(h["val_f1_score"])
            summary.update({
                "best_epoch": int(best_idx + 1),
                "best_val_f1": float(h["val_f1_score"][best_idx]),
                "best_val_acc": float(h["val_accuracy"][best_idx])
                    if h.get("val_accuracy") else None,
            })

        return summary
