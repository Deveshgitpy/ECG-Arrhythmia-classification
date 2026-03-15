"""
segmentation/heartbeat_segmentation.py
=======================================
Heartbeat segmentation and windowing around detected R-peaks.

Segmentation Strategy
---------------------
Each heartbeat is extracted as a fixed-length window centered at the R-peak:
  - 180 samples before the R-peak  (= 500 ms at 360 Hz)
  - 180 samples after the R-peak   (= 500 ms at 360 Hz)
  - Total: 360 samples             (= 1 second at 360 Hz)

This window is chosen to capture the complete PQRST morphology:
  - P-wave:  ~80 ms before QRS onset
  - QRS:     ~100 ms (onset to offset)
  - T-wave:  ~160 ms after QRS offset
  - Baseline before and after for context

Clinical Significance of Each Segment
--------------------------------------
  P-wave:  Atrial depolarization — relevant for supraventricular arrhythmias
  QRS:     Ventricular depolarization — dominant feature for classification
  ST:      Ventricular repolarization onset — relevant for ischemia detection
  T-wave:  Ventricular repolarization — shape changes in arrhythmias

Normalization
-------------
Each extracted segment is independently Z-score normalized:
  x_norm = (x - mean(x)) / (std(x) + epsilon)

This removes inter-patient amplitude differences (electrode placement,
body impedance) and ensures the model learns morphological patterns
rather than absolute amplitude values.

Author: ECG Arrhythmia Classification Project
"""

import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class HeartbeatSegmenter:
    """
    Extracts and normalizes fixed-length heartbeat windows from ECG signals.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz. Default: 360 Hz.
    samples_before : int
        Number of samples to include before the R-peak. Default: 180.
    samples_after : int
        Number of samples to include after the R-peak. Default: 180.
    normalize : bool
        If True, apply Z-score normalization to each segment. Default: True.
    padding_value : float
        Value used to pad segments at signal boundaries. Default: 0.0.

    Example
    -------
    >>> segmenter = HeartbeatSegmenter(fs=360)
    >>> segment = segmenter.extract_segment(filtered_ecg, r_peak_idx=1234)
    >>> print(segment.shape)  # (360,)
    """

    def __init__(
        self,
        fs: float = 360.0,
        samples_before: int = 180,
        samples_after: int = 180,
        normalize: bool = True,
        padding_value: float = 0.0,
    ) -> None:
        self.fs = fs
        self.samples_before = samples_before
        self.samples_after = samples_after
        self.normalize = normalize
        self.padding_value = padding_value
        self.segment_length: int = samples_before + samples_after

        logger.debug(
            f"HeartbeatSegmenter: segment_length={self.segment_length} samples "
            f"({self.segment_length / fs * 1000:.0f} ms) | "
            f"normalize={normalize}"
        )

    def extract_segment(
        self,
        signal: np.ndarray,
        r_peak_idx: int,
    ) -> Optional[np.ndarray]:
        """
        Extract a single fixed-length heartbeat segment centered at r_peak_idx.

        Parameters
        ----------
        signal : np.ndarray of shape (N,)
            Filtered ECG signal.
        r_peak_idx : int
            Sample index of the detected or annotated R-peak.

        Returns
        -------
        segment : np.ndarray of shape (segment_length,), or None if invalid.
            Z-score normalized heartbeat window (if normalize=True).

        Notes
        -----
        - Returns None if the R-peak is too close to signal boundaries
          (within samples_before or samples_after of either edge).
          This prevents zero-padding artifacts from affecting training.
        - For real-time inference, use extract_segment_with_padding() to
          handle boundary cases.
        """
        n_samples = len(signal)

        # Compute start/end indices
        start_idx = r_peak_idx - self.samples_before
        end_idx = r_peak_idx + self.samples_after

        # Reject beats too close to signal boundaries (training/evaluation)
        if start_idx < 0 or end_idx > n_samples:
            return None

        # Extract segment
        segment = signal[start_idx:end_idx].copy()

        # Sanity check: ensure segment has correct length
        if len(segment) != self.segment_length:
            logger.warning(
                f"Segment length mismatch at R-peak {r_peak_idx}: "
                f"expected {self.segment_length}, got {len(segment)}"
            )
            return None

        # Apply Z-score normalization
        if self.normalize:
            segment = self._zscore_normalize(segment)

        return segment.astype(np.float32)

    def extract_segment_with_padding(
        self,
        signal: np.ndarray,
        r_peak_idx: int,
    ) -> np.ndarray:
        """
        Extract a heartbeat segment with zero-padding at boundaries.

        Used during real-time inference where signal may be shorter than
        the required window size.

        Parameters
        ----------
        signal     : np.ndarray — Filtered ECG signal
        r_peak_idx : int        — Sample index of R-peak

        Returns
        -------
        segment : np.ndarray of shape (segment_length,)
        """
        n_samples = len(signal)
        segment = np.full(self.segment_length, self.padding_value, dtype=np.float32)

        start_idx = r_peak_idx - self.samples_before
        end_idx = r_peak_idx + self.samples_after

        # Compute overlap with signal boundaries
        sig_start = max(0, start_idx)
        sig_end = min(n_samples, end_idx)

        # Corresponding positions in the segment array
        seg_start = sig_start - start_idx
        seg_end = seg_start + (sig_end - sig_start)

        segment[seg_start:seg_end] = signal[sig_start:sig_end]

        if self.normalize:
            segment = self._zscore_normalize(segment)

        return segment

    def extract_all_segments(
        self,
        signal: np.ndarray,
        r_peaks: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Extract all heartbeat segments from a signal given R-peak positions.

        Parameters
        ----------
        signal   : np.ndarray of shape (N,)   — Filtered ECG signal
        r_peaks  : np.ndarray of shape (M,)   — R-peak sample indices
        labels   : np.ndarray of shape (M,), optional — Beat labels

        Returns
        -------
        segments : np.ndarray of shape (K, segment_length) — Valid segments
        labels   : np.ndarray of shape (K,), optional      — Aligned labels
            K ≤ M because beats at boundaries are excluded.
        """
        valid_segments: List[np.ndarray] = []
        valid_labels: List[int] = []
        n_rejected = 0

        for i, peak_idx in enumerate(r_peaks):
            segment = self.extract_segment(signal, int(peak_idx))

            if segment is not None:
                valid_segments.append(segment)
                if labels is not None:
                    valid_labels.append(int(labels[i]))
            else:
                n_rejected += 1

        if n_rejected > 0:
            logger.debug(
                f"Rejected {n_rejected}/{len(r_peaks)} beats at signal boundaries"
            )

        segments_array = np.array(valid_segments, dtype=np.float32) if valid_segments else \
                         np.zeros((0, self.segment_length), dtype=np.float32)

        if labels is not None:
            labels_array = np.array(valid_labels, dtype=np.int32)
            return segments_array, labels_array

        return segments_array, None

    def compute_segment_features(self, segment: np.ndarray) -> dict:
        """
        Compute basic morphological features from a heartbeat segment.

        Used for quality control and as additional features if needed.

        Parameters
        ----------
        segment : np.ndarray of shape (segment_length,)

        Returns
        -------
        features : dict with keys:
            - r_peak_amplitude : float — Height of R-peak
            - qrs_duration_ms  : float — Estimated QRS duration
            - baseline_level   : float — Signal baseline level
            - rms_amplitude    : float — Root mean square amplitude
        """
        r_peak_idx = self.samples_before  # R-peak is at the center

        # R-peak amplitude (relative to segment baseline)
        baseline = np.mean(np.concatenate([
            segment[:20], segment[-20:]
        ]))
        r_amplitude = float(segment[r_peak_idx] - baseline)

        # RMS amplitude
        rms = float(np.sqrt(np.mean(segment ** 2)))

        # Approximate QRS duration: samples above 50% of R amplitude
        threshold = baseline + 0.5 * abs(r_amplitude)
        in_qrs = np.abs(segment - baseline) > abs(threshold - baseline)
        qrs_region = in_qrs[
            max(0, r_peak_idx - 50):min(len(segment), r_peak_idx + 50)
        ]
        qrs_duration_samples = float(np.sum(qrs_region))
        qrs_duration_ms = qrs_duration_samples / self.fs * 1000.0

        return {
            "r_peak_amplitude": r_amplitude,
            "qrs_duration_ms": qrs_duration_ms,
            "baseline_level": float(baseline),
            "rms_amplitude": rms,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _zscore_normalize(segment: np.ndarray) -> np.ndarray:
        """
        Z-score normalize a signal segment.

        x_norm = (x - mean(x)) / (std(x) + epsilon)

        The epsilon (1e-8) prevents division by zero for flat-line segments
        (e.g., paced beats with very low amplitude).
        """
        mean = np.mean(segment)
        std = np.std(segment)
        return (segment - mean) / (std + 1e-8)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone testing / demonstration
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    # Generate a synthetic signal with known R-peaks
    fs = 360.0
    duration = 10  # seconds
    n_samples = int(fs * duration)
    signal = np.zeros(n_samples)

    # Place 12 synthetic heartbeats (72 bpm)
    r_peak_interval = int(60.0 / 72 * fs)
    r_peaks = np.arange(r_peak_interval, n_samples - r_peak_interval, r_peak_interval)

    for r in r_peaks:
        # Add Gaussian peak at R location
        t = np.arange(-50, 51)
        peak = np.exp(-0.5 * (t / 8) ** 2)
        signal[r - 50:r + 51] += peak

    # Add noise
    signal += 0.05 * np.random.randn(n_samples)

    # Segment heartbeats
    segmenter = HeartbeatSegmenter(fs=fs, samples_before=180, samples_after=180)
    segments, _ = segmenter.extract_all_segments(signal, r_peaks)

    print(f"Extracted {len(segments)} segments from {len(r_peaks)} R-peaks")
    print(f"Segment shape: {segments.shape}")
    print(f"Segment dtype: {segments.dtype}")
    print(f"Mean amplitude range: [{segments.mean(axis=1).min():.4f}, "
          f"{segments.mean(axis=1).max():.4f}]")

    # Test morphological feature extraction
    if len(segments) > 0:
        features = segmenter.compute_segment_features(segments[0])
        print(f"\nSegment 0 features:")
        for k, v in features.items():
            print(f"  {k}: {v:.4f}")
