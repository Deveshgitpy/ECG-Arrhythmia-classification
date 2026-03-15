"""
evaluation/metrics.py
======================
Comprehensive evaluation suite for ECG arrhythmia classification.

Metrics Implemented
-------------------
1. Accuracy         — Overall correctness
2. Precision        — Per-class and macro/weighted averages
3. Recall           — Sensitivity (critical: missing arrhythmia is dangerous)
4. F1-Score         — Harmonic mean of precision and recall
5. Specificity      — True negative rate (TN / (TN + FP))
6. AUC-ROC          — Area under the ROC curve (per class + macro)
7. Confusion Matrix — Full breakdown of prediction vs ground truth
8. Matthews MCC     — Best single metric for imbalanced datasets
9. Cohen's Kappa    — Agreement beyond chance

Clinical Note on Metrics
-------------------------
For arrhythmia classification, RECALL (sensitivity) is the most critical metric:
  - A missed ventricular arrhythmia (False Negative) can be life-threatening
  - A false alarm (False Positive) causes alert fatigue but is less dangerous

Therefore, we optimize for recall on dangerous classes (V, S) while
maintaining high overall accuracy via class-weighted loss functions.

Author: ECG Arrhythmia Classification Project
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from tensorflow import keras

logger = logging.getLogger(__name__)

# Default AAMI 5-class names
DEFAULT_CLASS_NAMES = [
    "Normal (N)",
    "Supraventricular (S)",
    "Ventricular (V)",
    "Fusion (F)",
    "Unknown (Q)",
]


class ECGEvaluator:
    """
    Comprehensive evaluation suite for ECG arrhythmia classification models.

    Computes all metrics needed for clinical assessment and research reporting,
    following conventions from IEEE EMBC and CINC challenge publications.

    Parameters
    ----------
    model       : keras.Model — Trained classifier
    num_classes : int         — Number of arrhythmia classes (default: 5)
    class_names : list        — Human-readable class names
    output_dir  : str         — Directory to save results and plots
    batch_size  : int         — Inference batch size
    """

    def __init__(
        self,
        model: keras.Model,
        num_classes: int = 5,
        class_names: Optional[List[str]] = None,
        output_dir: str = "outputs/predictions",
        batch_size: int = 256,
    ) -> None:
        self.model = model
        self.num_classes = num_classes
        self.class_names = class_names or DEFAULT_CLASS_NAMES[:num_classes]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        save_results: bool = True,
    ) -> Dict:
        """
        Run full evaluation on the test set.

        Parameters
        ----------
        X_test       : np.ndarray of shape (N, segment_length, 1)
        y_test       : np.ndarray of shape (N,) — Integer class labels
        save_results : bool — Save JSON results and plots to output_dir

        Returns
        -------
        results : dict containing all computed metrics
        """
        logger.info(f"Evaluating on {len(X_test)} test samples...")

        # ── Get Predictions ────────────────────────────────────────────────────
        y_prob = self._predict_probabilities(X_test)
        y_pred = np.argmax(y_prob, axis=-1)

        # ── Compute All Metrics ────────────────────────────────────────────────
        results = self._compute_all_metrics(y_test, y_pred, y_prob)

        # ── Print Report ───────────────────────────────────────────────────────
        self._print_evaluation_report(results)

        # ── Save Results ───────────────────────────────────────────────────────
        if save_results:
            self._save_results(results, y_test, y_pred, y_prob)

        return results

    def evaluate_per_patient(
        self,
        record_segments: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> Dict:
        """
        Evaluate per-patient performance across multiple ECG recordings.

        Useful for reporting patient-level statistics in addition to
        the beat-level metrics.

        Parameters
        ----------
        record_segments : dict
            {record_id: (X_segments, y_labels)} for each test record

        Returns
        -------
        per_patient_results : dict of {record_id: metrics}
        """
        per_patient_results = {}

        for record_id, (X, y) in record_segments.items():
            if len(X) == 0:
                continue

            y_prob = self._predict_probabilities(X)
            y_pred = np.argmax(y_prob, axis=-1)

            acc = accuracy_score(y, y_pred)
            f1 = f1_score(y, y_pred, average="macro", zero_division=0)

            per_patient_results[record_id] = {
                "n_beats": len(y),
                "accuracy": float(acc),
                "macro_f1": float(f1),
            }

            logger.debug(
                f"Record {record_id}: {len(y)} beats | "
                f"acc={acc:.3f} | f1={f1:.3f}"
            )

        # Aggregate statistics
        all_accs = [v["accuracy"] for v in per_patient_results.values()]
        all_f1s = [v["macro_f1"] for v in per_patient_results.values()]

        logger.info(
            f"\nPer-Patient Statistics ({len(per_patient_results)} records):"
        )
        logger.info(f"  Mean Accuracy: {np.mean(all_accs):.4f} ± {np.std(all_accs):.4f}")
        logger.info(f"  Mean F1 Score: {np.mean(all_f1s):.4f} ± {np.std(all_f1s):.4f}")

        return per_patient_results

    # ─────────────────────────────────────────────────────────────────────────
    # Private methods
    # ─────────────────────────────────────────────────────────────────────────

    def _predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        """
        Run batch inference and return softmax probabilities.

        Uses batched inference to avoid OOM errors on large test sets.
        """
        n_samples = len(X)
        all_probs = []

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            batch = X[start:end]
            probs = self.model(batch, training=False).numpy()
            all_probs.append(probs)

        return np.vstack(all_probs)

    def _compute_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
    ) -> Dict:
        """
        Compute the complete metrics dictionary.

        Parameters
        ----------
        y_true : (N,) integer ground truth labels
        y_pred : (N,) integer predicted labels
        y_prob : (N, C) predicted class probabilities

        Returns
        -------
        metrics : dict with all evaluation results
        """
        results = {}

        # ── Overall Accuracy ──────────────────────────────────────────────────
        results["accuracy"] = float(accuracy_score(y_true, y_pred))

        # ── Per-Class and Averaged Precision/Recall/F1 ─────────────────────────
        report = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0,
        )
        results["classification_report"] = classification_report(
            y_true, y_pred, target_names=self.class_names, zero_division=0
        )
        results["per_class_metrics"] = {
            name: report[name]
            for name in self.class_names
            if name in report
        }

        results["macro_precision"] = float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        )
        results["macro_recall"] = float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        )
        results["macro_f1"] = float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        )
        results["weighted_precision"] = float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        )
        results["weighted_recall"] = float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        )
        results["weighted_f1"] = float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        )

        # ── Confusion Matrix ───────────────────────────────────────────────────
        cm = confusion_matrix(y_true, y_pred, labels=list(range(self.num_classes)))
        results["confusion_matrix"] = cm.tolist()

        # ── Per-Class Specificity (TN / (TN + FP)) ────────────────────────────
        specificity_per_class = []
        for cls in range(self.num_classes):
            # Binary: this class vs all others
            y_true_bin = (y_true == cls).astype(int)
            y_pred_bin = (y_pred == cls).astype(int)
            tn = np.sum((y_true_bin == 0) & (y_pred_bin == 0))
            fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
            spec = tn / (tn + fp + 1e-8)
            specificity_per_class.append(float(spec))

        results["specificity_per_class"] = specificity_per_class
        results["macro_specificity"] = float(np.mean(specificity_per_class))

        # ── AUC-ROC ───────────────────────────────────────────────────────────
        # Binarize labels for multi-class ROC computation
        y_true_bin = label_binarize(y_true, classes=list(range(self.num_classes)))

        try:
            # Per-class AUC
            auc_per_class = []
            for cls in range(self.num_classes):
                if np.sum(y_true_bin[:, cls]) > 0:  # Skip missing classes
                    auc = roc_auc_score(y_true_bin[:, cls], y_prob[:, cls])
                    auc_per_class.append(float(auc))
                else:
                    auc_per_class.append(None)

            results["auc_per_class"] = auc_per_class

            # Macro AUC (average of valid class AUCs)
            valid_aucs = [a for a in auc_per_class if a is not None]
            results["macro_auc"] = float(np.mean(valid_aucs)) if valid_aucs else 0.0

        except Exception as e:
            logger.warning(f"AUC computation failed: {e}")
            results["macro_auc"] = 0.0

        # ── Matthews Correlation Coefficient (MCC) ────────────────────────────
        # Best single metric for imbalanced datasets
        try:
            results["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        except Exception:
            results["mcc"] = 0.0

        # ── Cohen's Kappa ─────────────────────────────────────────────────────
        try:
            results["cohen_kappa"] = float(cohen_kappa_score(y_true, y_pred))
        except Exception:
            results["cohen_kappa"] = 0.0

        # ── Store predictions for downstream use ──────────────────────────────
        results["y_pred"] = y_pred
        results["y_prob"] = y_prob

        return results

    def _print_evaluation_report(self, results: Dict) -> None:
        """Print a formatted evaluation report to the logger."""
        logger.info("\n" + "=" * 65)
        logger.info(" EVALUATION RESULTS")
        logger.info("=" * 65)
        logger.info(f"  Overall Accuracy:     {results['accuracy']:.4f}  "
                    f"({results['accuracy']*100:.2f}%)")
        logger.info(f"  Macro F1-Score:       {results['macro_f1']:.4f}")
        logger.info(f"  Weighted F1-Score:    {results['weighted_f1']:.4f}")
        logger.info(f"  Macro AUC-ROC:        {results.get('macro_auc', 0):.4f}")
        logger.info(f"  Matthews MCC:         {results.get('mcc', 0):.4f}")
        logger.info(f"  Cohen's Kappa:        {results.get('cohen_kappa', 0):.4f}")
        logger.info(f"  Macro Specificity:    {results.get('macro_specificity', 0):.4f}")

        logger.info("\n  Per-Class Summary:")
        logger.info(f"  {'Class':<28} {'Precision':>10} {'Recall':>8} "
                    f"{'F1':>8} {'Specificity':>12}")
        logger.info("  " + "-" * 68)

        for i, name in enumerate(self.class_names):
            pm = results["per_class_metrics"].get(name, {})
            spec = results["specificity_per_class"][i] if i < len(
                results["specificity_per_class"]
            ) else 0.0
            logger.info(
                f"  {name:<28} "
                f"{pm.get('precision', 0):>10.4f} "
                f"{pm.get('recall', 0):>8.4f} "
                f"{pm.get('f1-score', 0):>8.4f} "
                f"{spec:>12.4f}"
            )
        logger.info("=" * 65)

    def _save_results(
        self,
        results: Dict,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
    ) -> None:
        """Save all results to disk in JSON and numpy formats."""
        # Save scalar metrics as JSON (exclude numpy arrays)
        json_results = {
            k: v for k, v in results.items()
            if k not in ("y_pred", "y_prob", "confusion_matrix")
        }
        # confusion_matrix is already a list — include it
        json_results["confusion_matrix"] = results["confusion_matrix"]

        json_path = self.output_dir / "evaluation_results.json"
        with open(json_path, "w") as f:
            json.dump(json_results, f, indent=2, default=str)
        logger.info(f"Results saved to: {json_path}")

        # Save raw predictions as numpy arrays
        np.save(self.output_dir / "y_true.npy", y_true)
        np.save(self.output_dir / "y_pred.npy", y_pred)
        np.save(self.output_dir / "y_prob.npy", y_prob)
        logger.info(f"Predictions saved to: {self.output_dir}/")


def compute_sensitivity_specificity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-class sensitivity (recall) and specificity.

    Parameters
    ----------
    y_true      : np.ndarray (N,) — Ground truth integer labels
    y_pred      : np.ndarray (N,) — Predicted integer labels
    num_classes : int

    Returns
    -------
    sensitivity : np.ndarray (num_classes,)
    specificity : np.ndarray (num_classes,)
    """
    sensitivity = np.zeros(num_classes)
    specificity = np.zeros(num_classes)

    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        tn = np.sum((y_true != cls) & (y_pred != cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))

        sensitivity[cls] = tp / (tp + fn + 1e-8)
        specificity[cls] = tn / (tn + fp + 1e-8)

    return sensitivity, specificity


def print_per_class_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    num_classes: int = 5,
) -> None:
    """
    Print a detailed per-class evaluation report.

    Parameters
    ----------
    y_true      : np.ndarray (N,) — Ground truth
    y_pred      : np.ndarray (N,) — Predictions
    class_names : list of str
    num_classes : int
    """
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    sensitivity, specificity = compute_sensitivity_specificity(
        y_true, y_pred, num_classes
    )

    print(f"\n{'Class':<28} {'Prec':>7} {'Recall':>8} {'F1':>8} "
          f"{'Spec':>8} {'Support':>9}")
    print("-" * 72)

    for i, name in enumerate(class_names[:num_classes]):
        p = precision_score(y_true == i, y_pred == i, zero_division=0)
        r = sensitivity[i]
        f1 = 2 * p * r / (p + r + 1e-8)
        sp = specificity[i]
        support = np.sum(y_true == i)

        print(f"{name:<28} {p:>7.4f} {r:>8.4f} {f1:>8.4f} "
              f"{sp:>8.4f} {support:>9d}")

    print("-" * 72)
    overall_acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"{'Overall':28} {overall_acc:>8.4f} (Macro F1: {macro_f1:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# Command-line evaluation of a saved model
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import yaml
    from datasets.mitbih_dataset import MITBIHDataset

    parser = argparse.ArgumentParser(description="Evaluate a saved ECG model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/best_model.h5",
        help="Path to saved .h5 model file",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/mitdb",
        help="Path to MIT-BIH data directory",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/predictions",
        help="Directory to save evaluation outputs",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Load model
    logger.info(f"Loading model from: {args.checkpoint}")
    from training.trainer import MacroF1Score
    model = keras.models.load_model(
        args.checkpoint,
        custom_objects={"MacroF1Score": MacroF1Score},
    )

    # Load test data
    dataset = MITBIHDataset(data_dir=args.data_dir, config=config)
    _, X_test, _, y_test = dataset.get_train_test_split()

    # Evaluate
    evaluator = ECGEvaluator(
        model=model,
        num_classes=5,
        class_names=["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"],
        output_dir=args.output_dir,
    )

    results = evaluator.evaluate(X_test, y_test)
