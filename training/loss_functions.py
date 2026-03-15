"""
training/loss_functions.py
==========================
Custom loss functions for ECG arrhythmia classification.

Class Imbalance in MIT-BIH
---------------------------
The MIT-BIH dataset has severe class imbalance:
  N (Normal):          ~68% of beats
  V (Ventricular):     ~6.6%
  S (Supraventricular):~2.5%
  F (Fusion):          ~0.7%   ← most under-represented
  Q (Unknown):         ~7.3%

Standard cross-entropy loss will bias the model towards Normal beats,
potentially missing dangerous ventricular arrhythmias.

This module provides two approaches to address class imbalance:

1. Weighted Cross-Entropy Loss
   - Multiply each sample's loss by its class weight
   - Weights are inversely proportional to class frequency
   - Simple, widely used, interpretable

2. Focal Loss (Lin et al., 2017)
   - Down-weights the loss on easy (well-classified) examples
   - Forces the model to focus on hard, rare examples
   - Particularly effective for extreme class imbalance
   - Originally proposed for object detection but highly effective for ECG

References
----------
Lin, T.Y. et al. (2017). Focal Loss for Dense Object Detection.
ICCV 2017. arXiv:1708.02002.

Author: ECG Arrhythmia Classification Project
"""

import logging
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


class WeightedCategoricalCrossentropy(keras.losses.Loss):
    """
    Categorical cross-entropy with per-class sample weighting.

    This loss assigns higher penalty to errors on rare classes,
    addressing the class imbalance problem in MIT-BIH.

    Formula:
        L = -sum_c(w_c * y_c * log(p_c))

    where w_c is the weight for class c, y_c is the one-hot label,
    and p_c is the predicted probability.

    Parameters
    ----------
    class_weights : array-like of shape (num_classes,)
        Per-class weights. Higher weight = more penalty for misclassification.
        Typically set to inverse class frequency.
    label_smoothing : float
        Smooth labels toward uniform distribution (0 = no smoothing).
        Prevents overconfident predictions. Typical: 0.05–0.15.
    name : str
        Loss function name for logging.

    Example
    -------
    >>> weights = [1.0, 5.0, 4.0, 10.0, 3.0]  # N, S, V, F, Q
    >>> loss_fn = WeightedCategoricalCrossentropy(class_weights=weights)
    """

    def __init__(
        self,
        class_weights: Optional[np.ndarray] = None,
        label_smoothing: float = 0.1,
        name: str = "weighted_categorical_crossentropy",
    ) -> None:
        super().__init__(name=name)
        self.label_smoothing = label_smoothing

        if class_weights is not None:
            self.class_weights = tf.constant(
                class_weights, dtype=tf.float32, name="class_weights"
            )
        else:
            self.class_weights = None

    def call(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
    ) -> tf.Tensor:
        """
        Compute weighted categorical cross-entropy.

        Parameters
        ----------
        y_true : tf.Tensor of shape (batch, num_classes) — One-hot encoded
        y_pred : tf.Tensor of shape (batch, num_classes) — Softmax probabilities

        Returns
        -------
        loss : tf.Tensor — Scalar mean loss
        """
        # Apply label smoothing
        num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
        if self.label_smoothing > 0:
            y_true = y_true * (1.0 - self.label_smoothing) + \
                     self.label_smoothing / num_classes

        # Clip predictions to avoid log(0)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # Standard cross-entropy: -sum(y_true * log(y_pred))
        cross_entropy = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)

        if self.class_weights is not None:
            # Per-sample weight = weight of the true class
            # For one-hot labels: argmax gives the true class index
            true_classes = tf.argmax(y_true, axis=-1)
            sample_weights = tf.gather(self.class_weights, true_classes)
            cross_entropy = cross_entropy * sample_weights

        return tf.reduce_mean(cross_entropy)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "label_smoothing": self.label_smoothing,
            "class_weights": (
                self.class_weights.numpy().tolist()
                if self.class_weights is not None
                else None
            ),
        })
        return config


class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for addressing class imbalance in multi-class classification.

    Focal Loss modifies standard cross-entropy by adding a modulating factor
    (1 - p_t)^gamma that reduces loss for well-classified examples.

    Formula:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where:
      - p_t    : predicted probability for the true class
      - gamma  : focusing parameter (0 = standard CE, 2 = recommended)
      - alpha_t: per-class balancing weight

    With gamma > 0:
      - Easy examples (p_t → 1.0): loss down-weighted by (1-p_t)^gamma ≈ 0
      - Hard examples (p_t → 0.0): loss unchanged
      - Model focuses on hard, rare, misclassified examples

    Parameters
    ----------
    gamma : float
        Focusing parameter. 0 = standard cross-entropy. Default: 2.0.
        Higher gamma = more focus on hard examples.
    alpha : array-like, optional
        Per-class alpha balancing weights. Shape: (num_classes,).
        If None, no per-class weighting is applied.
    label_smoothing : float
        Label smoothing coefficient. Default: 0.0.

    References
    ----------
    Lin, T.Y. et al. (2017). Focal Loss for Dense Object Detection.
    ICCV 2017. arXiv:1708.02002.

    Example
    -------
    >>> focal_loss = FocalLoss(gamma=2.0, alpha=[1.0, 2.5, 2.0, 5.0, 1.5])
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[np.ndarray] = None,
        label_smoothing: float = 0.0,
        name: str = "focal_loss",
    ) -> None:
        super().__init__(name=name)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

        if alpha is not None:
            self.alpha = tf.constant(alpha, dtype=tf.float32, name="focal_alpha")
        else:
            self.alpha = None

    def call(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
    ) -> tf.Tensor:
        """
        Compute focal loss.

        Parameters
        ----------
        y_true : tf.Tensor (batch, num_classes) — One-hot encoded
        y_pred : tf.Tensor (batch, num_classes) — Softmax probabilities

        Returns
        -------
        loss : tf.Tensor — Scalar mean focal loss
        """
        # Apply label smoothing
        num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
        if self.label_smoothing > 0:
            y_true = y_true * (1.0 - self.label_smoothing) + \
                     self.label_smoothing / num_classes

        # Clip for numerical stability
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # p_t: predicted probability for the correct class
        # For one-hot labels: sum(y_true * y_pred) gives p_t per sample
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1)

        # Cross-entropy component
        ce = -tf.math.log(p_t)

        # Focal modulation: down-weight easy examples
        focal_factor = tf.pow(1.0 - p_t, self.gamma)

        # Focal loss = modulation * cross-entropy
        focal = focal_factor * ce

        # Apply class balancing weights (alpha)
        if self.alpha is not None:
            true_classes = tf.argmax(y_true, axis=-1)
            alpha_t = tf.gather(self.alpha, true_classes)
            focal = alpha_t * focal

        return tf.reduce_mean(focal)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "gamma": self.gamma,
            "label_smoothing": self.label_smoothing,
            "alpha": (
                self.alpha.numpy().tolist() if self.alpha is not None else None
            ),
        })
        return config


def compute_class_weights_from_labels(
    labels: np.ndarray,
    num_classes: int = 5,
    strategy: str = "balanced",
) -> np.ndarray:
    """
    Compute per-class weights for use in weighted loss functions.

    Parameters
    ----------
    labels     : np.ndarray (N,) — Integer class indices
    num_classes: int             — Total number of classes
    strategy   : str             — 'balanced', 'inverse_freq', or 'sqrt_inverse'

    Returns
    -------
    weights : np.ndarray of shape (num_classes,)

    Notes
    -----
    - 'balanced': sklearn balanced strategy (n_samples / (n_classes * bin_count))
    - 'inverse_freq': 1 / class_frequency (more aggressive)
    - 'sqrt_inverse': sqrt(1 / class_frequency) (moderate)
    """
    class_counts = np.bincount(labels, minlength=num_classes)
    class_counts = np.maximum(class_counts, 1)  # Avoid division by zero

    total = len(labels)

    if strategy == "balanced":
        # sklearn balanced: n_samples / (n_classes * n_per_class)
        weights = total / (num_classes * class_counts)

    elif strategy == "inverse_freq":
        # Direct inverse frequency
        frequencies = class_counts / total
        weights = 1.0 / frequencies

    elif strategy == "sqrt_inverse":
        # Square root of inverse frequency (less aggressive)
        frequencies = class_counts / total
        weights = np.sqrt(1.0 / frequencies)

    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. Use: balanced, inverse_freq, sqrt_inverse"
        )

    # Normalize so the minimum weight is 1.0 (maintain interpretability)
    weights = weights / weights.min()

    logger.info(f"Class weights ({strategy}):")
    for i, w in enumerate(weights):
        logger.info(f"  Class {i}: count={class_counts[i]}, weight={w:.3f}")

    return weights.astype(np.float32)


def get_loss_function(
    loss_name: str,
    class_weights: Optional[np.ndarray] = None,
    label_smoothing: float = 0.1,
    focal_gamma: float = 2.0,
) -> keras.losses.Loss:
    """
    Factory function: return the appropriate loss function by name.

    Parameters
    ----------
    loss_name       : str         — 'categorical_crossentropy', 'weighted_ce', 'focal'
    class_weights   : np.ndarray  — Per-class weights (used if loss supports it)
    label_smoothing : float
    focal_gamma     : float       — Gamma for focal loss only

    Returns
    -------
    loss_fn : keras.losses.Loss
    """
    if loss_name == "categorical_crossentropy":
        return keras.losses.CategoricalCrossentropy(
            label_smoothing=label_smoothing,
            name="categorical_crossentropy",
        )

    elif loss_name == "weighted_ce":
        return WeightedCategoricalCrossentropy(
            class_weights=class_weights,
            label_smoothing=label_smoothing,
        )

    elif loss_name == "focal":
        return FocalLoss(
            gamma=focal_gamma,
            alpha=class_weights,
            label_smoothing=label_smoothing,
        )

    else:
        raise ValueError(
            f"Unknown loss function: '{loss_name}'. "
            "Options: categorical_crossentropy, weighted_ce, focal"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Standalone testing
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Simulate class distribution similar to MIT-BIH
    labels = np.array([0] * 7500 + [1] * 280 + [2] * 720 + [3] * 80 + [4] * 800)

    weights = compute_class_weights_from_labels(labels, num_classes=5)
    print(f"\nComputed class weights: {weights}")

    # Test loss functions
    batch_size = 8
    num_classes = 5

    y_true = tf.one_hot(np.random.randint(0, 5, batch_size), depth=5)
    y_pred = tf.nn.softmax(tf.random.normal((batch_size, num_classes)))

    for loss_name in ["categorical_crossentropy", "weighted_ce", "focal"]:
        loss_fn = get_loss_function(loss_name, class_weights=weights)
        loss_val = loss_fn(y_true, y_pred)
        print(f"{loss_name}: {loss_val:.4f}")
