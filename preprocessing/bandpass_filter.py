"""
preprocessing/bandpass_filter.py
=================================
Butterworth bandpass filter for ECG signal preprocessing.

Clinical Motivation
-------------------
Raw ECG signals recorded from ambulatory patients contain several noise sources:

1. Baseline Wander (0–0.5 Hz)
   Caused by: Breathing motion, electrode movement, patient posture changes.
   Effect: Slow drift in the ECG baseline, distorting ST-segment analysis.
   Solution: High-pass filter at 0.5 Hz removes frequencies below this.

2. High-Frequency Noise (>40 Hz)
   Caused by: EMG (muscle) artifacts, power-line interference (50/60 Hz),
   electronic noise.
   Effect: Spiky, high-frequency contamination on waveforms.
   Solution: Low-pass filter at 40 Hz removes most of this noise.

Filter Design
-------------
- Type: Butterworth (maximally flat passband — no ripple)
- Order: 4 (good roll-off without excessive ringing)
- Method: sosfiltfilt (second-order sections + zero-phase forward-backward)
- Zero-phase filtering preserves exact timing of R-peaks (critical!)

Reference
---------
Pan, J. & Tompkins, W.J. (1985). A Real-Time QRS Detection Algorithm.
IEEE Transactions on Biomedical Engineering, 32(3), 230–236.

Author: ECG Arrhythmia Classification Project
"""

import logging
from typing import Optional

import numpy as np
from scipy import signal as scipy_signal

logger = logging.getLogger(__name__)


class BandpassFilter:
    """
    4th-order Butterworth bandpass filter for ECG signal preprocessing.

    Uses second-order sections (SOS) representation for improved numerical
    stability compared to transfer function (b, a) form — important for
    higher-order filters.

    Parameters
    ----------
    lowcut : float
        High-pass cutoff frequency in Hz (removes baseline wander).
        Typical value: 0.5 Hz.
    highcut : float
        Low-pass cutoff frequency in Hz (removes high-frequency noise).
        Typical value: 40.0 Hz.
    fs : float
        Sampling frequency in Hz. MIT-BIH default: 360 Hz.
    order : int
        Filter order. Higher = steeper roll-off, more ringing. Default: 4.

    Example
    -------
    >>> filt = BandpassFilter(lowcut=0.5, highcut=40.0, fs=360, order=4)
    >>> filtered = filt.filter(raw_ecg_signal)
    """

    def __init__(
        self,
        lowcut: float = 0.5,
        highcut: float = 40.0,
        fs: float = 360.0,
        order: int = 4,
    ) -> None:
        self.lowcut = lowcut
        self.highcut = highcut
        self.fs = fs
        self.order = order

        # Validate cutoff frequencies against Nyquist limit
        nyquist = 0.5 * fs
        if highcut >= nyquist:
            raise ValueError(
                f"highcut ({highcut} Hz) must be less than Nyquist frequency "
                f"({nyquist} Hz) for fs={fs} Hz."
            )
        if lowcut <= 0:
            raise ValueError(f"lowcut ({lowcut} Hz) must be positive.")
        if lowcut >= highcut:
            raise ValueError(
                f"lowcut ({lowcut} Hz) must be less than highcut ({highcut} Hz)."
            )

        # Pre-compute SOS coefficients (design filter once, reuse for all signals)
        self._sos = self._design_filter()

        logger.debug(
            f"BandpassFilter initialized: [{lowcut}, {highcut}] Hz | "
            f"fs={fs} Hz | order={order}"
        )

    def _design_filter(self) -> np.ndarray:
        """
        Design the Butterworth bandpass filter using SOS representation.

        Returns
        -------
        sos : np.ndarray
            Second-order sections coefficients of shape (n_sections, 6).
        """
        nyquist = 0.5 * self.fs

        # Normalize cutoff frequencies to [0, 1] relative to Nyquist
        low = self.lowcut / nyquist
        high = self.highcut / nyquist

        # Design Butterworth bandpass filter in SOS form
        sos = scipy_signal.butter(
            N=self.order,
            Wn=[low, high],
            btype="band",
            analog=False,
            output="sos",
        )

        return sos

    def filter(self, ecg_signal: np.ndarray) -> np.ndarray:
        """
        Apply zero-phase Butterworth bandpass filter to an ECG signal.

        Uses sosfiltfilt (forward-backward filtering) which:
        - Applies the filter twice (forward and backward)
        - Doubles the effective filter order (4 → ~8th order roll-off)
        - Introduces ZERO phase delay — preserves R-peak timing exactly
        - This is critical for accurate R-peak detection

        Parameters
        ----------
        ecg_signal : np.ndarray of shape (N,)
            Raw 1D ECG signal in millivolts or raw ADC units.

        Returns
        -------
        filtered_signal : np.ndarray of shape (N,)
            Bandpass-filtered signal with baseline wander and high-frequency
            noise removed.

        Raises
        ------
        ValueError
            If the input signal is too short for the filter.
        """
        if ecg_signal.ndim != 1:
            raise ValueError(
                f"Expected 1D signal, got shape {ecg_signal.shape}. "
                "Process one lead at a time."
            )

        # sosfiltfilt requires signal length > 3 * filter order
        min_length = 3 * self.order * 2  # padlen estimate
        if len(ecg_signal) < min_length:
            raise ValueError(
                f"Signal too short ({len(ecg_signal)} samples). "
                f"Minimum required: {min_length} samples."
            )

        # Apply zero-phase forward-backward filtering
        filtered = scipy_signal.sosfiltfilt(self._sos, ecg_signal)

        return filtered.astype(ecg_signal.dtype)

    def filter_multichannel(self, ecg_signals: np.ndarray) -> np.ndarray:
        """
        Apply bandpass filter to a multichannel ECG recording.

        Parameters
        ----------
        ecg_signals : np.ndarray of shape (N_samples, N_channels)
            Multichannel ECG signal matrix.

        Returns
        -------
        filtered : np.ndarray of shape (N_samples, N_channels)
        """
        if ecg_signals.ndim != 2:
            raise ValueError(
                f"Expected 2D array (samples, channels), got shape {ecg_signals.shape}."
            )

        filtered = np.zeros_like(ecg_signals)
        for ch in range(ecg_signals.shape[1]):
            filtered[:, ch] = self.filter(ecg_signals[:, ch])

        return filtered

    def get_frequency_response(
        self, n_points: int = 1024
    ) -> tuple:
        """
        Compute the frequency response of the filter for visualization.

        Parameters
        ----------
        n_points : int
            Number of frequency points.

        Returns
        -------
        frequencies : np.ndarray — Frequency axis in Hz
        magnitude_db : np.ndarray — Filter magnitude response in dB
        """
        frequencies, h = scipy_signal.sosfreqz(
            self._sos, worN=n_points, fs=self.fs
        )
        magnitude_db = 20 * np.log10(np.maximum(np.abs(h), 1e-10))
        return frequencies, magnitude_db

    @property
    def passband(self) -> tuple:
        """Return the filter passband as (lowcut_hz, highcut_hz)."""
        return (self.lowcut, self.highcut)

    def __repr__(self) -> str:
        return (
            f"BandpassFilter(lowcut={self.lowcut} Hz, highcut={self.highcut} Hz, "
            f"fs={self.fs} Hz, order={self.order})"
        )


def apply_bandpass_filter(
    ecg_signal: np.ndarray,
    fs: float = 360.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """
    Convenience function: apply bandpass filter to a single ECG signal.

    Parameters
    ----------
    ecg_signal : np.ndarray — 1D raw ECG signal
    fs         : float — Sampling frequency in Hz
    lowcut     : float — High-pass cutoff in Hz
    highcut    : float — Low-pass cutoff in Hz
    order      : int   — Butterworth filter order

    Returns
    -------
    filtered_signal : np.ndarray — Filtered ECG signal
    """
    filt = BandpassFilter(lowcut=lowcut, highcut=highcut, fs=fs, order=order)
    return filt.filter(ecg_signal)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone testing / demonstration
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    logging.basicConfig(level=logging.DEBUG)

    # Generate a synthetic ECG-like signal with noise
    fs = 360.0
    t = np.linspace(0, 10, int(10 * fs))

    # Simulate clean ECG (sum of sinusoids approximating heartbeat)
    clean_ecg = (
        1.0 * np.sin(2 * np.pi * 1.2 * t)      # fundamental ~72 bpm
        + 0.3 * np.sin(2 * np.pi * 2.4 * t)    # second harmonic
        + 0.1 * np.sin(2 * np.pi * 3.6 * t)    # third harmonic
    )

    # Add realistic noise
    baseline_wander = 0.3 * np.sin(2 * np.pi * 0.15 * t)  # breathing artifact
    emg_noise = 0.05 * np.random.randn(len(t))             # EMG noise
    powerline = 0.1 * np.sin(2 * np.pi * 50 * t)           # 50 Hz power line

    noisy_ecg = clean_ecg + baseline_wander + emg_noise + powerline

    # Apply bandpass filter
    filt = BandpassFilter(lowcut=0.5, highcut=40.0, fs=fs, order=4)
    filtered_ecg = filt.filter(noisy_ecg)

    print(f"Filter: {filt}")
    print(f"Signal SNR improvement: "
          f"{10 * np.log10(np.var(filtered_ecg) / np.var(noisy_ecg - filtered_ecg)):.1f} dB")

    # Plot frequency response
    freqs, mag_db = filt.get_frequency_response()
    print(f"\nFrequency response at passband edges:")
    print(f"  0.5 Hz: {np.interp(0.5, freqs, mag_db):.2f} dB")
    print(f" 40.0 Hz: {np.interp(40.0, freqs, mag_db):.2f} dB")
    print(f" 50.0 Hz: {np.interp(50.0, freqs, mag_db):.2f} dB")
