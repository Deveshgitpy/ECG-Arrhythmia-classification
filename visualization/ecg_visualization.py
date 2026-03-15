"""
visualization/ecg_visualization.py
=====================================
ECG signal and arrhythmia prediction visualization utilities.

Provides publication-quality figures for:
  1. Raw vs Filtered ECG waveforms
  2. R-peak detection overlay
  3. Heartbeat segment gallery (one per class)
  4. Prediction timeline on continuous ECG
  5. Confusion matrix heatmap (normalized)
  6. Training loss/metric curves
  7. ROC curves per class
  8. Class distribution bar chart

All plots use a consistent clinical style with:
  - ECG grid lines (major: 5 mm, minor: 1 mm at standard 25 mm/s, 10 mm/mV)
  - Color scheme per arrhythmia class (clinical convention)
  - Export at 300 DPI for publication

Author: ECG Arrhythmia Classification Project
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

logger = logging.getLogger(__name__)

# Use non-interactive backend for server/CI environments
matplotlib.use("Agg")

# ── Class color palette (clinical convention) ─────────────────────────────────
CLASS_COLORS = {
    0: "#2196F3",   # Normal — Blue
    1: "#FF9800",   # Supraventricular — Orange
    2: "#F44336",   # Ventricular — Red (danger)
    3: "#9C27B0",   # Fusion — Purple
    4: "#607D8B",   # Unknown — Gray
}

CLASS_NAMES_SHORT = ["N", "S", "V", "F", "Q"]
CLASS_NAMES_FULL = [
    "Normal (N)",
    "Supraventricular (S)",
    "Ventricular (V)",
    "Fusion (F)",
    "Unknown (Q)",
]


class ECGVisualizer:
    """
    Publication-quality ECG visualization toolkit.

    Parameters
    ----------
    output_dir  : str  — Directory to save generated figures
    fs          : float — Sampling frequency in Hz (default: 360)
    dpi         : int   — Figure DPI for saved images (default: 150)
    style       : str   — Matplotlib style (default: 'seaborn-v0_8-whitegrid')
    """

    def __init__(
        self,
        output_dir: str = "outputs/predictions",
        fs: float = 360.0,
        dpi: int = 150,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fs = fs
        self.dpi = dpi

        # Use a clean matplotlib style
        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except OSError:
            try:
                plt.style.use("seaborn-whitegrid")
            except OSError:
                pass  # Fall back to default

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Raw vs Filtered ECG Comparison
    # ─────────────────────────────────────────────────────────────────────────

    def plot_filter_comparison(
        self,
        raw_signal: np.ndarray,
        filtered_signal: np.ndarray,
        start_s: float = 0.0,
        duration_s: float = 5.0,
        title: str = "ECG Bandpass Filtering (0.5–40 Hz)",
        save_name: str = "filter_comparison.png",
    ) -> str:
        """
        Plot raw vs bandpass-filtered ECG signal side-by-side.

        Parameters
        ----------
        raw_signal      : np.ndarray — Original unfiltered ECG
        filtered_signal : np.ndarray — Bandpass-filtered ECG
        start_s         : float      — Start time in seconds
        duration_s      : float      — Duration to show
        title           : str        — Figure title
        save_name       : str        — Output filename

        Returns
        -------
        save_path : str — Full path to saved figure
        """
        start_idx = int(start_s * self.fs)
        end_idx = int((start_s + duration_s) * self.fs)
        t = np.arange(start_idx, end_idx) / self.fs

        raw = raw_signal[start_idx:end_idx]
        filt = filtered_signal[start_idx:end_idx]

        fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
        fig.suptitle(title, fontsize=14, fontweight="bold")

        # Raw ECG
        axes[0].plot(t, raw, color="#546E7A", linewidth=0.8, alpha=0.9)
        axes[0].set_ylabel("Amplitude (mV)", fontsize=10)
        axes[0].set_title("Raw ECG (with baseline wander & noise)", fontsize=10)
        axes[0].grid(True, alpha=0.3)
        self._add_ecg_grid(axes[0])

        # Filtered ECG
        axes[1].plot(t, filt, color="#1565C0", linewidth=0.9)
        axes[1].set_ylabel("Amplitude (mV)", fontsize=10)
        axes[1].set_xlabel("Time (s)", fontsize=10)
        axes[1].set_title("Filtered ECG (0.5–40 Hz Butterworth)", fontsize=10)
        axes[1].grid(True, alpha=0.3)
        self._add_ecg_grid(axes[1])

        plt.tight_layout()
        save_path = self._save_figure(fig, save_name)
        return save_path

    # ─────────────────────────────────────────────────────────────────────────
    # 2. R-Peak Detection Overlay
    # ─────────────────────────────────────────────────────────────────────────

    def plot_rpeak_detection(
        self,
        ecg_signal: np.ndarray,
        r_peaks: np.ndarray,
        start_s: float = 0.0,
        duration_s: float = 5.0,
        true_peaks: Optional[np.ndarray] = None,
        title: str = "R-Peak Detection",
        save_name: str = "rpeak_detection.png",
    ) -> str:
        """
        Overlay detected R-peaks on ECG signal.

        Parameters
        ----------
        ecg_signal  : np.ndarray — Filtered ECG signal
        r_peaks     : np.ndarray — Detected R-peak sample indices
        start_s     : float      — Display start time (s)
        duration_s  : float      — Display duration (s)
        true_peaks  : np.ndarray, optional — Reference annotations
        title       : str
        save_name   : str

        Returns
        -------
        save_path : str
        """
        start_idx = int(start_s * self.fs)
        end_idx = int((start_s + duration_s) * self.fs)
        t = np.arange(start_idx, end_idx) / self.fs

        signal = ecg_signal[start_idx:end_idx]

        # Filter peaks within display window
        visible_peaks = r_peaks[
            (r_peaks >= start_idx) & (r_peaks < end_idx)
        ]
        visible_peak_times = visible_peaks / self.fs
        visible_peak_vals = ecg_signal[visible_peaks]

        fig, ax = plt.subplots(figsize=(14, 4))
        ax.set_title(title, fontsize=13, fontweight="bold")

        # ECG trace
        ax.plot(t, signal, color="#1565C0", linewidth=0.9, label="ECG (filtered)")

        # Detected R-peaks
        ax.scatter(
            visible_peak_times,
            visible_peak_vals,
            color="#F44336",
            s=50,
            zorder=5,
            label=f"Detected R-peaks ({len(visible_peaks)})",
            marker="v",
        )

        # Reference annotations (if available)
        if true_peaks is not None:
            visible_true = true_peaks[
                (true_peaks >= start_idx) & (true_peaks < end_idx)
            ]
            ax.scatter(
                visible_true / self.fs,
                ecg_signal[visible_true],
                color="#4CAF50",
                s=80,
                zorder=4,
                label=f"Reference ({len(visible_true)})",
                marker="^",
                alpha=0.7,
            )

        ax.set_xlabel("Time (s)", fontsize=10)
        ax.set_ylabel("Amplitude (mV)", fontsize=10)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)
        self._add_ecg_grid(ax)

        plt.tight_layout()
        save_path = self._save_figure(fig, save_name)
        return save_path

    # ─────────────────────────────────────────────────────────────────────────
    # 3. Heartbeat Segment Gallery
    # ─────────────────────────────────────────────────────────────────────────

    def plot_heartbeat_gallery(
        self,
        segments: np.ndarray,
        labels: np.ndarray,
        n_examples_per_class: int = 5,
        title: str = "Heartbeat Morphology Gallery",
        save_name: str = "heartbeat_gallery.png",
    ) -> str:
        """
        Plot a grid of example heartbeat segments, one row per class.

        Parameters
        ----------
        segments             : np.ndarray (N, length) or (N, length, 1)
        labels               : np.ndarray (N,) — Integer class labels
        n_examples_per_class : int — Number of examples per row
        title                : str
        save_name            : str

        Returns
        -------
        save_path : str
        """
        if segments.ndim == 3:
            segments = segments[:, :, 0]

        num_classes = len(np.unique(labels))
        n_cols = n_examples_per_class
        n_rows = num_classes
        t = np.arange(segments.shape[1]) / self.fs * 1000  # Time in ms

        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.0)
        )
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

        if n_rows == 1:
            axes = axes.reshape(1, -1)

        for cls in range(num_classes):
            cls_indices = np.where(labels == cls)[0]
            color = CLASS_COLORS.get(cls, "#333333")
            name = CLASS_NAMES_FULL[cls] if cls < len(CLASS_NAMES_FULL) else f"Class {cls}"

            for col in range(n_cols):
                ax = axes[cls][col]

                if col < len(cls_indices):
                    idx = cls_indices[col]
                    seg = segments[idx]
                    ax.plot(t, seg, color=color, linewidth=1.0)
                    ax.axvline(x=t[len(t) // 2], color="gray", linestyle="--",
                               linewidth=0.5, alpha=0.5)
                    ax.set_xlim(t[0], t[-1])
                else:
                    ax.axis("off")
                    continue

                # Labels on left column only
                if col == 0:
                    ax.set_ylabel(
                        CLASS_NAMES_SHORT[cls] if cls < len(CLASS_NAMES_SHORT) else str(cls),
                        fontsize=10,
                        color=color,
                        fontweight="bold",
                        rotation=0,
                        labelpad=20,
                    )

                ax.set_xticks([])
                ax.set_yticks([])

                # Title on top row only
                if cls == 0:
                    ax.set_title(f"#{col+1}", fontsize=8)

        # Class legend on the right
        patches = [
            mpatches.Patch(color=CLASS_COLORS.get(i, "#333333"),
                           label=CLASS_NAMES_FULL[i])
            for i in range(num_classes)
            if i < len(CLASS_NAMES_FULL)
        ]
        fig.legend(
            handles=patches,
            loc="lower center",
            ncol=num_classes,
            fontsize=9,
            bbox_to_anchor=(0.5, -0.03),
        )

        plt.tight_layout()
        save_path = self._save_figure(fig, save_name)
        return save_path

    # ─────────────────────────────────────────────────────────────────────────
    # 4. Prediction Timeline
    # ─────────────────────────────────────────────────────────────────────────

    def plot_prediction_timeline(
        self,
        ecg_signal: np.ndarray,
        r_peaks: np.ndarray,
        predictions: np.ndarray,
        start_s: float = 0.0,
        duration_s: float = 10.0,
        title: str = "Arrhythmia Classification Timeline",
        save_name: str = "prediction_timeline.png",
    ) -> str:
        """
        Overlay classification results on a continuous ECG trace.

        Each detected R-peak is annotated with its predicted class label,
        color-coded by arrhythmia type.

        Parameters
        ----------
        ecg_signal  : np.ndarray — Filtered ECG signal
        r_peaks     : np.ndarray — R-peak sample indices
        predictions : np.ndarray — Predicted class indices (aligned with r_peaks)
        start_s     : float      — Start time in seconds
        duration_s  : float      — Duration to display
        title       : str
        save_name   : str

        Returns
        -------
        save_path : str
        """
        start_idx = int(start_s * self.fs)
        end_idx = int((start_s + duration_s) * self.fs)
        t = np.arange(start_idx, end_idx) / self.fs

        signal = ecg_signal[start_idx:end_idx]

        # Filter to visible window
        mask = (r_peaks >= start_idx) & (r_peaks < end_idx)
        visible_peaks = r_peaks[mask]
        visible_preds = predictions[mask]

        fig, ax = plt.subplots(figsize=(16, 4))
        ax.set_title(title, fontsize=13, fontweight="bold")

        # Plot ECG
        ax.plot(t, signal, color="#455A64", linewidth=0.8, alpha=0.9, zorder=2)

        # Annotate each beat
        for peak_idx, pred_class in zip(visible_peaks, visible_preds):
            peak_time = peak_idx / self.fs
            peak_val = ecg_signal[peak_idx]
            color = CLASS_COLORS.get(int(pred_class), "#333333")
            symbol = CLASS_NAMES_SHORT[int(pred_class)] if int(pred_class) < len(CLASS_NAMES_SHORT) else "?"

            ax.annotate(
                symbol,
                xy=(peak_time, peak_val),
                xytext=(peak_time, peak_val + 0.3),
                fontsize=9,
                color=color,
                fontweight="bold",
                ha="center",
                va="bottom",
            )
            ax.scatter(
                peak_time, peak_val,
                color=color, s=25, zorder=5,
            )

        ax.set_xlabel("Time (s)", fontsize=10)
        ax.set_ylabel("Amplitude (mV)", fontsize=10)
        ax.grid(True, alpha=0.2)

        # Legend
        patches = [
            mpatches.Patch(color=CLASS_COLORS.get(i, "#333333"),
                           label=f"{CLASS_NAMES_SHORT[i]}: {CLASS_NAMES_FULL[i]}")
            for i in range(len(CLASS_NAMES_SHORT))
        ]
        ax.legend(
            handles=patches, fontsize=8,
            loc="upper right", ncol=5
        )

        plt.tight_layout()
        save_path = self._save_figure(fig, save_name)
        return save_path

    # ─────────────────────────────────────────────────────────────────────────
    # 5. Confusion Matrix
    # ─────────────────────────────────────────────────────────────────────────

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: Optional[List[str]] = None,
        title: str = "Confusion Matrix",
        save_name: str = "confusion_matrix.png",
        normalize: bool = True,
    ) -> str:
        """
        Plot a normalized confusion matrix heatmap.

        Parameters
        ----------
        y_true      : np.ndarray (N,) — Ground truth labels
        y_pred      : np.ndarray (N,) — Predicted labels
        class_names : list — Class label names
        title       : str
        save_name   : str
        normalize   : bool — If True, show row-normalized percentages

        Returns
        -------
        save_path : str
        """
        from sklearn.metrics import confusion_matrix
        import matplotlib.colors as mcolors

        if class_names is None:
            class_names = CLASS_NAMES_SHORT

        num_classes = len(class_names)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

        if normalize:
            cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        else:
            cm_display = cm.astype(float)

        fig, ax = plt.subplots(figsize=(8, 7))

        im = ax.imshow(cm_display, interpolation="nearest", cmap="Blues",
                       vmin=0, vmax=1 if normalize else cm.max())

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("Predicted Class", fontsize=11, labelpad=10)
        ax.set_ylabel("True Class", fontsize=11, labelpad=10)

        tick_marks = np.arange(num_classes)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_names, fontsize=10)
        ax.set_yticklabels(class_names, fontsize=10)

        # Annotate cells
        thresh = cm_display.max() / 2.0
        for i in range(num_classes):
            for j in range(num_classes):
                val = cm_display[i, j]
                raw = cm[i, j]
                text = f"{val:.2%}\n({raw})" if normalize else str(raw)
                color = "white" if val > thresh else "black"
                ax.text(j, i, text, ha="center", va="center",
                        color=color, fontsize=8)

        plt.tight_layout()
        save_path = self._save_figure(fig, save_name)
        return save_path

    # ─────────────────────────────────────────────────────────────────────────
    # 6. Training Curves
    # ─────────────────────────────────────────────────────────────────────────

    def plot_training_curves(
        self,
        history: Dict,
        title: str = "Training History",
        save_name: str = "training_curves.png",
    ) -> str:
        """
        Plot training and validation loss/accuracy/F1 curves.

        Parameters
        ----------
        history   : dict — Keras history.history dict
        title     : str
        save_name : str

        Returns
        -------
        save_path : str
        """
        epochs = range(1, len(history.get("loss", [])) + 1)

        # Determine which metrics are available
        has_f1 = "f1_score" in history
        has_auc = "auc" in history

        n_plots = 2 + has_f1 + has_auc
        fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
        if n_plots == 1:
            axes = [axes]

        fig.suptitle(title, fontsize=14, fontweight="bold")

        plot_idx = 0

        # ── Loss ──────────────────────────────────────────────────────────────
        ax = axes[plot_idx]
        ax.plot(epochs, history["loss"], "b-", label="Train", linewidth=1.5)
        if "val_loss" in history:
            ax.plot(epochs, history["val_loss"], "r--", label="Val", linewidth=1.5)
        ax.set_title("Loss", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plot_idx += 1

        # ── Accuracy ──────────────────────────────────────────────────────────
        if "accuracy" in history:
            ax = axes[plot_idx]
            ax.plot(epochs, history["accuracy"], "b-", label="Train", linewidth=1.5)
            if "val_accuracy" in history:
                ax.plot(epochs, history["val_accuracy"], "r--", label="Val", linewidth=1.5)
            ax.set_title("Accuracy", fontsize=11)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Accuracy")
            ax.set_ylim([0, 1])
            ax.legend()
            ax.grid(True, alpha=0.3)
            plot_idx += 1

        # ── F1 Score ──────────────────────────────────────────────────────────
        if has_f1:
            ax = axes[plot_idx]
            ax.plot(epochs, history["f1_score"], "b-", label="Train F1", linewidth=1.5)
            if "val_f1_score" in history:
                ax.plot(epochs, history["val_f1_score"], "r--", label="Val F1", linewidth=1.5)

            # Mark best epoch
            if "val_f1_score" in history:
                best_epoch = np.argmax(history["val_f1_score"])
                best_f1 = history["val_f1_score"][best_epoch]
                ax.axvline(x=best_epoch + 1, color="green", linestyle=":",
                           alpha=0.7, label=f"Best (ep={best_epoch+1})")
                ax.axhline(y=best_f1, color="green", linestyle=":",
                           alpha=0.4)

            ax.set_title("Macro F1-Score", fontsize=11)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("F1-Score")
            ax.set_ylim([0, 1])
            ax.legend()
            ax.grid(True, alpha=0.3)
            plot_idx += 1

        # ── AUC ───────────────────────────────────────────────────────────────
        if has_auc:
            ax = axes[plot_idx]
            ax.plot(epochs, history["auc"], "b-", label="Train AUC", linewidth=1.5)
            if "val_auc" in history:
                ax.plot(epochs, history["val_auc"], "r--", label="Val AUC", linewidth=1.5)
            ax.set_title("AUC-ROC", fontsize=11)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("AUC")
            ax.set_ylim([0, 1])
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = self._save_figure(fig, save_name)
        return save_path

    # ─────────────────────────────────────────────────────────────────────────
    # 7. ROC Curves
    # ─────────────────────────────────────────────────────────────────────────

    def plot_roc_curves(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        class_names: Optional[List[str]] = None,
        title: str = "ROC Curves — Per-Class AUC",
        save_name: str = "roc_curves.png",
    ) -> str:
        """
        Plot per-class ROC curves with AUC annotations.

        Parameters
        ----------
        y_true      : np.ndarray (N,)    — Ground truth integer labels
        y_prob      : np.ndarray (N, C)  — Predicted probabilities
        class_names : list               — Class names
        title       : str
        save_name   : str

        Returns
        -------
        save_path : str
        """
        from sklearn.metrics import roc_curve, auc
        from sklearn.preprocessing import label_binarize

        num_classes = y_prob.shape[1]
        if class_names is None:
            class_names = CLASS_NAMES_FULL[:num_classes]

        y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.set_title(title, fontsize=13, fontweight="bold")

        for cls in range(num_classes):
            if y_true_bin[:, cls].sum() == 0:
                continue

            fpr, tpr, _ = roc_curve(y_true_bin[:, cls], y_prob[:, cls])
            auc_score = auc(fpr, tpr)
            color = CLASS_COLORS.get(cls, "#333333")
            name = class_names[cls] if cls < len(class_names) else f"Class {cls}"

            ax.plot(
                fpr, tpr,
                color=color,
                linewidth=2.0,
                label=f"{name}  (AUC = {auc_score:.3f})",
            )

        # Diagonal reference line
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.5, label="Random")

        ax.set_xlabel("False Positive Rate", fontsize=11)
        ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])

        plt.tight_layout()
        save_path = self._save_figure(fig, save_name)
        return save_path

    # ─────────────────────────────────────────────────────────────────────────
    # 8. Class Distribution
    # ─────────────────────────────────────────────────────────────────────────

    def plot_class_distribution(
        self,
        labels: np.ndarray,
        title: str = "Arrhythmia Class Distribution",
        save_name: str = "class_distribution.png",
    ) -> str:
        """
        Bar chart of class sample counts.

        Parameters
        ----------
        labels    : np.ndarray (N,) — Integer class labels
        title     : str
        save_name : str

        Returns
        -------
        save_path : str
        """
        num_classes = int(labels.max()) + 1
        counts = np.bincount(labels, minlength=num_classes)
        names = CLASS_NAMES_FULL[:num_classes]
        colors = [CLASS_COLORS.get(i, "#333333") for i in range(num_classes)]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_title(title, fontsize=13, fontweight="bold")

        bars = ax.bar(names, counts, color=colors, edgecolor="white",
                      linewidth=1.5, alpha=0.9)

        # Annotate bars
        for bar, count in zip(bars, counts):
            pct = 100.0 * count / len(labels)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 50,
                f"{count:,}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=9,
            )

        ax.set_ylabel("Number of Beats", fontsize=11)
        ax.set_xlabel("Arrhythmia Class", fontsize=11)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(0, counts.max() * 1.15)

        plt.tight_layout()
        save_path = self._save_figure(fig, save_name)
        return save_path

    # ─────────────────────────────────────────────────────────────────────────
    # Helper utilities
    # ─────────────────────────────────────────────────────────────────────────

    def _add_ecg_grid(self, ax: plt.Axes) -> None:
        """
        Add standard ECG paper grid to an axis.

        ECG paper standard:
          - Major gridlines every 5 mm (0.2 s / 0.5 mV at 25 mm/s, 10 mm/mV)
          - Minor gridlines every 1 mm (0.04 s / 0.1 mV)

        For display purposes, we approximate with subtle background grids.
        """
        ax.grid(True, which="major", color="#FFCDD2", linewidth=0.5, alpha=0.6)
        ax.grid(True, which="minor", color="#FFEBEE", linewidth=0.3, alpha=0.4)
        ax.minorticks_on()

    def _save_figure(
        self, fig: plt.Figure, filename: str
    ) -> str:
        """Save figure to output directory and close it."""
        save_path = str(self.output_dir / filename)
        fig.savefig(save_path, dpi=self.dpi, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)
        logger.info(f"Figure saved: {save_path}")
        return save_path


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    viz = ECGVisualizer(output_dir="outputs/test_plots", fs=360.0)

    # Generate synthetic data for demo
    np.random.seed(42)
    fs = 360.0
    n_samples = int(fs * 10)  # 10 seconds
    t = np.arange(n_samples) / fs

    # Fake ECG with noise
    raw_ecg = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 0.15 * t) + \
              0.05 * np.random.randn(n_samples)
    filtered_ecg = np.sin(2 * np.pi * 1.2 * t) + 0.01 * np.random.randn(n_samples)

    # Fake R-peaks
    r_peaks = np.arange(180, n_samples - 180, 300)
    predictions = np.random.choice([0, 0, 0, 0, 1, 2], size=len(r_peaks))

    # Plot demos
    viz.plot_filter_comparison(raw_ecg, filtered_ecg)
    viz.plot_rpeak_detection(filtered_ecg, r_peaks)
    viz.plot_prediction_timeline(filtered_ecg, r_peaks, predictions)

    # Fake confusion matrix
    y_true = np.random.choice([0, 1, 2, 3, 4], size=1000,
                               p=[0.68, 0.025, 0.066, 0.007, 0.222])
    y_pred = y_true.copy()
    # Add some errors
    err_mask = np.random.random(1000) < 0.05
    y_pred[err_mask] = np.random.choice(5, size=err_mask.sum())

    viz.plot_confusion_matrix(y_true, y_pred)
    viz.plot_class_distribution(y_true)

    # Fake training history
    history = {
        "loss": [1.0 - i * 0.01 for i in range(50)],
        "val_loss": [1.1 - i * 0.009 for i in range(50)],
        "accuracy": [0.8 + i * 0.004 for i in range(50)],
        "val_accuracy": [0.78 + i * 0.004 for i in range(50)],
        "f1_score": [0.7 + i * 0.005 for i in range(50)],
        "val_f1_score": [0.68 + i * 0.0048 for i in range(50)],
    }
    viz.plot_training_curves(history)

    # Fake ROC
    y_prob = np.random.dirichlet(np.ones(5), size=1000)
    viz.plot_roc_curves(y_true, y_prob)

    print("All demo plots saved to outputs/test_plots/")
