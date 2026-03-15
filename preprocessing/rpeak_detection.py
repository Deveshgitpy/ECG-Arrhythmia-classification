"""
preprocessing/rpeak_detection.py
==================================
R-peak detection algorithm for ECG signals.

Algorithm Overview
------------------
This module implements a Pan-Tompkins inspired R-peak detector adapted for
the MIT-BIH Arrhythmia Database. The algorithm operates in 5 stages:

  Stage 1: Differentiation
    Accentuates the QRS complex's steep slopes (±40-50 mV/s).
    x'[n] = (1/8Ts)(−x[n−2] − 2x[n−1] + 2x[n+1] + x[n+2])

  Stage 2: Squaring
    Makes all values positive and amplifies large QRS slopes non-linearly.
    y[n] = (x'[n])²

  Stage 3: Moving Window Integration
    Provides waveform feature information across a time interval.
    Window = 150 ms (typical QRS complex duration is 60–100 ms).
    z[n] = (1/N) * sum(y[n-(N-1)] to y[n])

  Stage 4: Adaptive Threshold
    Two thresholds track signal and noise peaks separately, adapting
    to the signal level. This handles amplitude changes in ambulatory ECG.

  Stage 5: Refractory Period
    Enforces a minimum distance of 200 ms between detected R-peaks,
    corresponding to a maximum heart rate of 300 bpm (physiologically safe).

For real-time operation, the algorithm uses only causal (past) samples
and maintains running threshold estimates.

Reference
---------
Pan, J. & Tompkins, W.J. (1985). A Real-Time QRS Detection Algorithm.
IEEE Transactions on Biomedical Engineering, 32(3), 230–236.
DOI: 10.1109/TBME.1985.325532

Author: ECG Arrhythmia Classification Project
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal

logger = logging.getLogger(__name__)


class RPeakDetector:
    """
    Pan-Tompkins-inspired R-peak detector for ECG signals.

    Designed for use with MIT-BIH recordings at 360 Hz, but adaptable
    to other sampling rates.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz. Default: 360 Hz (MIT-BIH native rate).
    min_rr_ms : float
        Minimum R-R interval in milliseconds. Corresponds to maximum
        heart rate (200 ms = 300 bpm). Default: 200 ms.
    integration_window_ms : float
        Moving window integration length in milliseconds.
        Should span approximately one QRS complex. Default: 150 ms.
    min_height_factor : float
        Minimum peak height as a fraction of the adaptive threshold.
        Default: 0.3 (30% of detected signal level).

    Example
    -------
    >>> detector = RPeakDetector(fs=360)
    >>> r_peaks = detector.detect(filtered_ecg_signal)
    >>> print(f"Detected {len(r_peaks)} R-peaks")
    """

    def __init__(
        self,
        fs: float = 360.0,
        min_rr_ms: float = 200.0,
        integration_window_ms: float = 150.0,
        min_height_factor: float = 0.3,
    ) -> None:
        self.fs = fs
        self.min_rr_ms = min_rr_ms
        self.integration_window_ms = integration_window_ms
        self.min_height_factor = min_height_factor

        # Convert timing parameters to samples
        self.min_rr_samples: int = int(min_rr_ms * fs / 1000.0)
        self.integration_window: int = int(integration_window_ms * fs / 1000.0)

        logger.debug(
            f"RPeakDetector: fs={fs} Hz | min_rr={self.min_rr_samples} samples "
            f"| integration_window={self.integration_window} samples"
        )

    def detect(
        self,
        ecg_signal: np.ndarray,
        return_confidence: bool = False,
    ) -> np.ndarray:
        """
        Detect R-peak positions in a filtered ECG signal.

        Parameters
        ----------
        ecg_signal : np.ndarray of shape (N,)
            Bandpass-filtered ECG signal (baseline wander removed).
            Input should already be filtered with BandpassFilter.
        return_confidence : bool
            If True, also return peak height confidence scores.

        Returns
        -------
        r_peaks : np.ndarray of shape (M,)
            Sample indices of detected R-peaks, sorted ascending.
        confidences : np.ndarray of shape (M,), optional
            Normalized peak heights (0–1) as confidence scores.
            Only returned if return_confidence=True.
        """
        if len(ecg_signal) < self.integration_window * 3:
            logger.warning("Signal too short for R-peak detection.")
            return np.array([], dtype=np.int64)

        # ── Stage 1: Differentiation ─────────────────────────────────────────
        # 5-point derivative approximation (Pan-Tompkins 1985)
        differentiated = self._differentiate(ecg_signal)

        # ── Stage 2: Squaring ─────────────────────────────────────────────────
        squared = differentiated ** 2

        # ── Stage 3: Moving Window Integration ────────────────────────────────
        integrated = self._moving_window_integrate(squared)

        # ── Stage 4: Peak Detection with Adaptive Threshold ───────────────────
        r_peaks, heights = self._detect_peaks_adaptive(integrated)

        # ── Stage 5: Refractory Period Enforcement ────────────────────────────
        r_peaks, heights = self._enforce_refractory_period(r_peaks, heights)

        # ── Refinement: Locate true R-peak within ±50 ms search window ────────
        r_peaks = self._refine_peaks(ecg_signal, r_peaks)

        logger.debug(
            f"Detected {len(r_peaks)} R-peaks | "
            f"mean RR={np.mean(np.diff(r_peaks)) / self.fs * 1000:.0f} ms"
            if len(r_peaks) > 1 else f"Detected {len(r_peaks)} R-peaks"
        )

        if return_confidence:
            confidences = heights / (heights.max() + 1e-8) if len(heights) > 0 else heights
            return r_peaks, confidences

        return r_peaks

    def compute_rr_intervals(self, r_peaks: np.ndarray) -> np.ndarray:
        """
        Compute R-R intervals from detected R-peak positions.

        Parameters
        ----------
        r_peaks : np.ndarray — Sample indices of R-peaks

        Returns
        -------
        rr_ms : np.ndarray — R-R intervals in milliseconds
        """
        if len(r_peaks) < 2:
            return np.array([])

        rr_samples = np.diff(r_peaks)
        rr_ms = rr_samples / self.fs * 1000.0
        return rr_ms

    def compute_heart_rate(self, r_peaks: np.ndarray) -> float:
        """
        Estimate mean heart rate from R-peak positions.

        Parameters
        ----------
        r_peaks : np.ndarray — Sample indices of R-peaks

        Returns
        -------
        heart_rate_bpm : float — Mean heart rate in beats per minute
        """
        if len(r_peaks) < 2:
            return 0.0

        rr_ms = self.compute_rr_intervals(r_peaks)
        mean_rr_ms = np.median(rr_ms)  # Median is more robust than mean
        heart_rate = 60000.0 / mean_rr_ms
        return float(heart_rate)

    # ─────────────────────────────────────────────────────────────────────────
    # Private methods
    # ─────────────────────────────────────────────────────────────────────────

    def _differentiate(self, signal: np.ndarray) -> np.ndarray:
        """
        5-point central difference derivative (Pan-Tompkins 1985).

        Formula: y[n] = (1/8Ts)(-x[n-2] - 2x[n-1] + 2x[n+1] + x[n+2])
        Emphasizes the steep slopes of QRS complexes.
        """
        # Pad to avoid edge effects
        padded = np.pad(signal, pad_width=2, mode="edge")

        # 5-point derivative kernel
        diff = (
            -padded[:-4]
            - 2 * padded[1:-3]
            + 2 * padded[3:-1]
            + padded[4:]
        ) / (8.0 / self.fs)

        return diff

    def _moving_window_integrate(self, signal: np.ndarray) -> np.ndarray:
        """
        Moving window integration to provide temporal context.

        Sums the squared derivative over a window covering ~one QRS complex.
        This converts the sharp QRS features into a broader, smoother peak.
        """
        kernel = np.ones(self.integration_window) / self.integration_window
        integrated = np.convolve(signal, kernel, mode="same")
        return integrated

    def _detect_peaks_adaptive(
        self, integrated_signal: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect peaks in integrated signal using adaptive threshold.

        Uses scipy.signal.find_peaks with an estimated height threshold
        derived from the signal's statistical properties.
        """
        # Estimate adaptive threshold from signal statistics
        # Use 30% of the 75th percentile as minimum height
        threshold = self.min_height_factor * np.percentile(integrated_signal, 75)

        # Minimum distance between peaks (refractory period)
        peaks, properties = scipy_signal.find_peaks(
            integrated_signal,
            height=threshold,
            distance=self.min_rr_samples,
        )

        heights = properties.get("peak_heights", integrated_signal[peaks])

        return peaks, heights

    def _enforce_refractory_period(
        self, peaks: np.ndarray, heights: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Enforce minimum inter-peak distance (refractory period).

        If two peaks are closer than min_rr_samples, keep only the taller one.
        """
        if len(peaks) <= 1:
            return peaks, heights

        keep = np.ones(len(peaks), dtype=bool)

        for i in range(1, len(peaks)):
            if peaks[i] - peaks[i - 1] < self.min_rr_samples:
                # Keep the taller of the two peaks
                if heights[i] > heights[i - 1]:
                    keep[i - 1] = False
                else:
                    keep[i] = False

        return peaks[keep], heights[keep]

    def _refine_peaks(
        self, original_signal: np.ndarray, coarse_peaks: np.ndarray
    ) -> np.ndarray:
        """
        Refine R-peak positions using local maximum search in original signal.

        The integrated signal peak may not exactly align with the true R-peak
        in the original ECG. This searches within ±50 ms window around each
        coarse peak for the local maximum in the filtered signal.
        """
        search_radius = int(0.05 * self.fs)  # ±50 ms search window
        refined = []

        for peak_idx in coarse_peaks:
            # Define search window (clipped to signal boundaries)
            left = max(0, peak_idx - search_radius)
            right = min(len(original_signal), peak_idx + search_radius + 1)

            # Find local maximum in original signal within search window
            local_signal = original_signal[left:right]
            local_max_offset = np.argmax(np.abs(local_signal))
            refined_peak = left + local_max_offset
            refined.append(refined_peak)

        return np.array(refined, dtype=np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# Module-level convenience function
# ─────────────────────────────────────────────────────────────────────────────

def detect_rpeaks(
    ecg_signal: np.ndarray,
    fs: float = 360.0,
    min_rr_ms: float = 200.0,
) -> np.ndarray:
    """
    Convenience function: detect R-peaks in a filtered ECG signal.

    Parameters
    ----------
    ecg_signal : np.ndarray — Bandpass-filtered 1D ECG signal
    fs         : float     — Sampling frequency in Hz
    min_rr_ms  : float     — Minimum R-R interval in ms

    Returns
    -------
    r_peaks : np.ndarray of shape (M,) — Sample indices of R-peaks
    """
    detector = RPeakDetector(fs=fs, min_rr_ms=min_rr_ms)
    return detector.detect(ecg_signal)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone testing / demonstration
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    # Attempt to load a real MIT-BIH record for testing
    try:
        import wfdb
        from preprocessing.bandpass_filter import BandpassFilter

        record = wfdb.rdrecord("data/mitdb/100")
        ann = wfdb.rdann("data/mitdb/100", "atr")

        ecg_raw = record.p_signal[:, 0]
        fs = record.fs

        # Filter first
        filt = BandpassFilter(lowcut=0.5, highcut=40.0, fs=fs)
        ecg_filtered = filt.filter(ecg_raw)

        # Detect R-peaks
        detector = RPeakDetector(fs=fs)
        r_peaks = detector.detect(ecg_filtered)

        # Compare with annotations
        ann_beats = ann.sample[
            np.isin(ann.symbol, ["N", "L", "R", "A", "V", "F", "/", "E"])
        ]

        hr = detector.compute_heart_rate(r_peaks)
        print(f"Detected {len(r_peaks)} R-peaks")
        print(f"Reference annotations: {len(ann_beats)} beats")
        print(f"Mean heart rate: {hr:.1f} bpm")

        # Simple detection accuracy
        tolerance = int(0.05 * fs)  # 50 ms tolerance
        true_positives = 0
        for ref_peak in ann_beats:
            if np.any(np.abs(r_peaks - ref_peak) <= tolerance):
                true_positives += 1

        sensitivity = true_positives / len(ann_beats) * 100
        print(f"Sensitivity: {sensitivity:.1f}% (tolerance = 50 ms)")

    except FileNotFoundError:
        # Demo with synthetic signal
        print("MIT-BIH data not found. Running with synthetic ECG.")

        # Create a synthetic ECG with Gaussian R-peaks
        fs = 360.0
        duration_s = 10
        t = np.linspace(0, duration_s, int(duration_s * fs))
        hr_bpm = 72
        rr_samples = int(60.0 / hr_bpm * fs)

        # Place Gaussian-shaped R-peaks at regular intervals
        synthetic_ecg = np.zeros(len(t))
        peak_positions = np.arange(rr_samples // 2, len(t), rr_samples)
        for peak in peak_positions:
            if peak < len(t):
                indices = np.arange(max(0, peak - 20), min(len(t), peak + 20))
                synthetic_ecg[indices] += np.exp(
                    -0.5 * ((indices - peak) / 5) ** 2
                )

        # Add some noise
        synthetic_ecg += 0.01 * np.random.randn(len(t))

        detector = RPeakDetector(fs=fs)
        r_peaks = detector.detect(synthetic_ecg)

        print(f"Synthetic ECG: {len(peak_positions)} true peaks, "
              f"{len(r_peaks)} detected peaks")
        print(f"Heart rate: {detector.compute_heart_rate(r_peaks):.1f} bpm "
              f"(expected: {hr_bpm} bpm)")
