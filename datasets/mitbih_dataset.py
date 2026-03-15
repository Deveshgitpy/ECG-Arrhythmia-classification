"""
datasets/mitbih_dataset.py
==========================
MIT-BIH Arrhythmia Database loader and TensorFlow data pipeline.

This module handles:
  - Loading raw ECG signals and annotations using wfdb
  - Applying the AAMI EC57 5-class label mapping
  - Building a full tf.data.Dataset pipeline with augmentation
  - Patient-wise train/test splitting to prevent data leakage
  - Class balancing via sample weights

Author: ECG Arrhythmia Classification Project
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
import wfdb
from sklearn.utils import class_weight
from tqdm import tqdm

from preprocessing.bandpass_filter import BandpassFilter
from segmentation.heartbeat_segmentation import HeartbeatSegmenter

logger = logging.getLogger(__name__)

# ── AAMI EC57 Superclass Mapping ──────────────────────────────────────────────
# Maps raw MIT-BIH annotation symbols to 5-class AAMI standard
AAMI_MAPPING: Dict[str, int] = {
    # Class 0 — Normal beats
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    # Class 1 — Supraventricular ectopic beats
    "A": 1, "a": 1, "J": 1, "S": 1,
    # Class 2 — Ventricular ectopic beats
    "V": 2, "E": 2,
    # Class 3 — Fusion beats
    "F": 3,
    # Class 4 — Unknown / paced / unclassifiable
    "/": 4, "f": 4, "Q": 4, "!": 4,
}

CLASS_NAMES: List[str] = [
    "Normal (N)",
    "Supraventricular (S)",
    "Ventricular (V)",
    "Fusion (F)",
    "Unknown (Q)",
]

# Standard MIT-BIH record IDs (48 recordings, 47 unique patients)
ALL_RECORDS: List[str] = [
    "100", "101", "102", "103", "104", "105", "106", "107",
    "108", "109", "111", "112", "113", "114", "115", "116",
    "117", "118", "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]

# Default patient-wise split (no data leakage between patients)
DEFAULT_TRAIN_RECORDS: List[str] = [
    "100", "101", "103", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118",
    "119", "121", "122", "123", "124", "200", "201", "202",
    "203", "205", "207", "208", "209", "210", "212", "213",
    "214", "215", "217", "219", "220",
]

DEFAULT_TEST_RECORDS: List[str] = [
    "221", "222", "223", "228", "230", "231", "232", "233", "234",
]


class MITBIHDataset:
    """
    MIT-BIH Arrhythmia Database loader with full preprocessing pipeline.

    This class:
      1. Reads raw .dat/.hea/.atr files using wfdb
      2. Applies bandpass filtering per recording
      3. Detects R-peaks and segments heartbeats
      4. Maps annotations to AAMI 5-class labels
      5. Builds tf.data.Dataset pipelines for training and evaluation

    Parameters
    ----------
    data_dir : str
        Path to directory containing MIT-BIH .dat/.hea/.atr files.
    config : dict
        Preprocessing and segmentation configuration parameters.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        data_dir: str,
        config: dict,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config = config
        self.seed = seed

        # Initialize preprocessing modules
        bp_cfg = config.get("preprocessing", {}).get("bandpass", {})
        seg_cfg = config.get("preprocessing", {}).get("segmentation", {})

        self.bandpass = BandpassFilter(
            lowcut=bp_cfg.get("lowcut", 0.5),
            highcut=bp_cfg.get("highcut", 40.0),
            fs=config.get("data", {}).get("sampling_rate", 360),
            order=bp_cfg.get("order", 4),
        )

        self.segmenter = HeartbeatSegmenter(
            fs=config.get("data", {}).get("sampling_rate", 360),
            samples_before=seg_cfg.get("samples_before", 180),
            samples_after=seg_cfg.get("samples_after", 180),
            normalize=seg_cfg.get("normalize", True),
        )

        self.num_classes: int = config.get("data", {}).get("num_classes", 5)
        self.segment_length: int = seg_cfg.get("segment_length", 360)
        self.lead_index: int = seg_cfg.get("lead", 0)

        # Cache for loaded segments
        self._segments_cache: Optional[Dict] = None

        logger.info(
            f"MITBIHDataset initialized | data_dir={self.data_dir} | "
            f"segment_length={self.segment_length} | lead={self.lead_index}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def load_records(
        self,
        record_ids: Optional[List[str]] = None,
        force_reload: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load, preprocess, and segment all specified MIT-BIH records.

        Parameters
        ----------
        record_ids : list of str, optional
            MIT-BIH record identifiers. Defaults to ALL_RECORDS.
        force_reload : bool
            If True, reload even if cache exists.

        Returns
        -------
        segments : np.ndarray of shape (N, segment_length, 1)
        labels   : np.ndarray of shape (N,) with integer class indices
        """
        if record_ids is None:
            record_ids = ALL_RECORDS

        if self._segments_cache is not None and not force_reload:
            logger.info("Using cached segments.")
            return self._segments_cache["segments"], self._segments_cache["labels"]

        all_segments: List[np.ndarray] = []
        all_labels: List[int] = []

        logger.info(f"Loading {len(record_ids)} MIT-BIH records...")

        for record_id in tqdm(record_ids, desc="Loading records", unit="record"):
            try:
                segs, lbls = self._process_record(record_id)
                all_segments.extend(segs)
                all_labels.extend(lbls)
            except FileNotFoundError:
                logger.warning(
                    f"Record {record_id} not found in {self.data_dir}. Skipping."
                )
            except Exception as exc:
                logger.error(f"Error processing record {record_id}: {exc}")

        if not all_segments:
            raise RuntimeError(
                "No segments were loaded. Check that MIT-BIH data exists in "
                f"'{self.data_dir}'. See data/dataset_instructions.md."
            )

        segments = np.array(all_segments, dtype=np.float32)
        labels = np.array(all_labels, dtype=np.int32)

        # Reshape to (N, length, 1) for Conv1D input
        segments = segments.reshape(-1, self.segment_length, 1)

        # Cache the result
        self._segments_cache = {"segments": segments, "labels": labels}

        # Log class distribution
        self._log_class_distribution(labels)

        return segments, labels

    def get_train_test_split(
        self,
        train_records: Optional[List[str]] = None,
        test_records: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load data with patient-wise train/test split.

        IMPORTANT: Segments from the same patient NEVER appear in both
        training and testing sets. This prevents data leakage and ensures
        the model generalizes to unseen patients.

        Parameters
        ----------
        train_records : list of str, optional
        test_records  : list of str, optional

        Returns
        -------
        X_train, X_test : np.ndarray — ECG segments
        y_train, y_test : np.ndarray — Integer class labels
        """
        if train_records is None:
            train_records = DEFAULT_TRAIN_RECORDS
        if test_records is None:
            test_records = DEFAULT_TEST_RECORDS

        # Verify no record appears in both sets
        overlap = set(train_records) & set(test_records)
        if overlap:
            raise ValueError(
                f"Data leakage detected! Records in both train and test: {overlap}"
            )

        logger.info(
            f"Patient-wise split: {len(train_records)} train records, "
            f"{len(test_records)} test records"
        )

        X_train, y_train = self.load_records(train_records)
        X_test, y_test = self.load_records(test_records)

        logger.info(
            f"Train: {X_train.shape[0]} beats | Test: {X_test.shape[0]} beats"
        )

        return X_train, X_test, y_train, y_test

    def build_tf_dataset(
        self,
        segments: np.ndarray,
        labels: np.ndarray,
        batch_size: int = 64,
        shuffle: bool = True,
        augment: bool = False,
        use_class_weights: bool = True,
        buffer_size: int = 10000,
    ) -> tf.data.Dataset:
        """
        Build a tf.data.Dataset pipeline from numpy arrays.

        Parameters
        ----------
        segments         : np.ndarray (N, length, 1)
        labels           : np.ndarray (N,) integer class indices
        batch_size       : int
        shuffle          : bool — Shuffle the dataset each epoch
        augment          : bool — Apply online data augmentation
        use_class_weights: bool — Return (X, y, sample_weight) triples
        buffer_size      : int — Shuffle buffer size

        Returns
        -------
        tf.data.Dataset yielding (segments, one_hot_labels[, weights])
        """
        # Convert labels to one-hot encoding
        labels_onehot = tf.keras.utils.to_categorical(labels, num_classes=self.num_classes)

        # Compute inverse-frequency sample weights for class balancing
        if use_class_weights:
            weights = self._compute_sample_weights(labels)
            dataset = tf.data.Dataset.from_tensor_slices(
                (segments.astype(np.float32), labels_onehot.astype(np.float32), weights)
            )
        else:
            dataset = tf.data.Dataset.from_tensor_slices(
                (segments.astype(np.float32), labels_onehot.astype(np.float32))
            )

        # Shuffle before batching to ensure balanced batches
        if shuffle:
            dataset = dataset.shuffle(
                buffer_size=min(buffer_size, len(segments)),
                seed=self.seed,
                reshuffle_each_iteration=True,
            )

        # Apply ECG-specific augmentation (training only)
        if augment:
            if use_class_weights:
                dataset = dataset.map(
                    lambda x, y, w: (self._augment_ecg(x), y, w),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )
            else:
                dataset = dataset.map(
                    lambda x, y: (self._augment_ecg(x), y),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )

        # Batch and prefetch for performance
        dataset = dataset.batch(batch_size, drop_remainder=False)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def get_class_weights(self, labels: np.ndarray) -> Dict[int, float]:
        """
        Compute inverse-frequency class weights for weighted loss.

        Returns
        -------
        dict mapping class index → weight scalar
        """
        weights = class_weight.compute_class_weight(
            class_weight="balanced",
            classes=np.arange(self.num_classes),
            y=labels,
        )
        return dict(enumerate(weights))

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _process_record(
        self, record_id: str
    ) -> Tuple[List[np.ndarray], List[int]]:
        """
        Load a single MIT-BIH record, preprocess it, and extract segments.

        Steps:
          1. Read ECG signal via wfdb
          2. Extract the target lead
          3. Apply bandpass filter
          4. Load beat annotations and map to AAMI classes
          5. Segment heartbeats around annotated R-peaks
        """
        record_path = str(self.data_dir / record_id)

        # ── Read ECG signal ──────────────────────────────────────────────────
        record = wfdb.rdrecord(record_path)
        signal = record.p_signal[:, self.lead_index].astype(np.float64)

        # ── Read beat annotations ────────────────────────────────────────────
        ann = wfdb.rdann(record_path, "atr")

        # ── Bandpass filtering ───────────────────────────────────────────────
        filtered_signal = self.bandpass.filter(signal)

        # ── Extract annotated beats ──────────────────────────────────────────
        segments: List[np.ndarray] = []
        labels: List[int] = []

        for sample_idx, symbol in zip(ann.sample, ann.symbol):
            # Map annotation symbol to AAMI class; skip unrecognized symbols
            aami_class = AAMI_MAPPING.get(symbol)
            if aami_class is None:
                continue

            # Extract fixed-length window centered at annotated R-peak
            segment = self.segmenter.extract_segment(
                signal=filtered_signal,
                r_peak_idx=sample_idx,
            )

            if segment is not None:
                segments.append(segment)
                labels.append(aami_class)

        return segments, labels

    def _compute_sample_weights(self, labels: np.ndarray) -> np.ndarray:
        """
        Compute per-sample weights inversely proportional to class frequency.
        Used to address class imbalance during training.
        """
        class_weights_dict = self.get_class_weights(labels)
        sample_weights = np.array(
            [class_weights_dict[lbl] for lbl in labels], dtype=np.float32
        )
        return sample_weights

    @tf.function
    def _augment_ecg(self, segment: tf.Tensor) -> tf.Tensor:
        """
        Apply random ECG-specific augmentation to a single segment.

        Augmentation is stochastic and only applied with probability 0.5
        for each technique. This is applied online during training.

        Techniques:
          - Gaussian noise injection (simulate electrode contact noise)
          - Time shifting (simulate R-peak detection jitter)
          - Amplitude scaling (inter-patient QRS amplitude variation)
          - Signal stretching (simulate heart rate variability)
        """
        segment = tf.cast(segment, tf.float32)

        # ── Gaussian noise ───────────────────────────────────────────────────
        if tf.random.uniform(()) > 0.5:
            noise_std = tf.random.uniform((), minval=0.01, maxval=0.05)
            noise = tf.random.normal(tf.shape(segment), stddev=noise_std)
            segment = segment + noise

        # ── Amplitude scaling ────────────────────────────────────────────────
        if tf.random.uniform(()) > 0.5:
            scale = tf.random.uniform((), minval=0.9, maxval=1.1)
            segment = segment * scale

        # ── Time shift (roll along time axis) ────────────────────────────────
        if tf.random.uniform(()) > 0.5:
            shift = tf.random.uniform(
                (), minval=-10, maxval=10, dtype=tf.int32
            )
            segment = tf.roll(segment, shift, axis=0)

        return segment

    def _log_class_distribution(self, labels: np.ndarray) -> None:
        """Log the class distribution of loaded labels."""
        total = len(labels)
        logger.info("Class distribution:")
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            count = np.sum(labels == cls_idx)
            pct = 100.0 * count / total if total > 0 else 0.0
            logger.info(f"  Class {cls_idx} ({cls_name}): {count:6d} ({pct:.1f}%)")
        logger.info(f"  Total beats: {total}")


# ─────────────────────────────────────────────────────────────────────────────
# Standalone testing
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)

    with open("configs/training_config.yaml") as f:
        cfg = yaml.safe_load(f)

    dataset = MITBIHDataset(data_dir="data/mitdb", config=cfg)

    X_train, X_test, y_train, y_test = dataset.get_train_test_split()

    train_ds = dataset.build_tf_dataset(
        X_train, y_train, batch_size=64, shuffle=True, augment=True
    )
    test_ds = dataset.build_tf_dataset(
        X_test, y_test, batch_size=64, shuffle=False, augment=False
    )

    print(f"\nTrain dataset: {X_train.shape}, labels: {y_train.shape}")
    print(f"Test  dataset: {X_test.shape},  labels: {y_test.shape}")

    # Inspect one batch
    for batch in train_ds.take(1):
        x_batch, y_batch, w_batch = batch
        print(f"\nBatch shapes: X={x_batch.shape}, y={y_batch.shape}, w={w_batch.shape}")
        print(f"X range: [{x_batch.numpy().min():.3f}, {x_batch.numpy().max():.3f}]")
