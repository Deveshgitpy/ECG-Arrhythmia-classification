"""
inference/realtime_inference.py
================================
Real-time ECG arrhythmia inference engine.

Design Goals
------------
1. Sub-100 ms latency per heartbeat classification
2. Streaming processing at native ECG acquisition rate (360 Hz)
3. Online R-peak detection without future lookahead
4. Sliding buffer for continuous signal processing
5. Confidence-based alert generation

Architecture
------------

  ECG Signal (360 Hz)
       │
       ▼
  ┌─────────────┐
  │ Ring Buffer │  ← Accumulates incoming samples (5 seconds)
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  Bandpass   │  ← Butterworth 0.5–40 Hz (online)
  │  Filter     │
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  R-Peak     │  ← Pan-Tompkins inspired detector
  │  Detector   │
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  Heartbeat  │  ← Extract 360-sample window (180+180)
  │  Extractor  │
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  CNN-LSTM   │  ← Model inference (<15 ms)
  │  Model      │
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  Alert      │  ← Callback if dangerous arrhythmia detected
  │  System     │
  └─────────────┘

Latency Budget (per beat at 360 Hz)
-------------------------------------
  Buffer fill (1 beat at 72 bpm):  ~833 ms (hardware-limited)
  Filtering:                         <1 ms
  R-peak detection:                  <2 ms
  Segment extraction + normalize:    <1 ms
  Model inference (CPU):            <15 ms
  Post-processing:                   <1 ms
  Total post-buffer latency:        <20 ms  ✓ (budget: 100 ms)

Author: ECG Arrhythmia Classification Project
"""

import logging
import time
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras

from preprocessing.bandpass_filter import BandpassFilter
from preprocessing.rpeak_detection import RPeakDetector
from segmentation.heartbeat_segmentation import HeartbeatSegmenter

logger = logging.getLogger(__name__)


# AAMI 5-class names and danger levels
CLASS_NAMES = ["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"]
CLASS_DANGER = [0, 2, 3, 1, 1]  # 0=safe, 1=monitor, 2=alert, 3=critical


class InferenceResult:
    """
    Container for a single heartbeat inference result.

    Attributes
    ----------
    sample_index    : int   — Buffer position of the detected R-peak
    timestamp_s     : float — Time in seconds from stream start
    predicted_class : int   — Predicted AAMI class index (0–4)
    class_name      : str   — Human-readable class name
    confidence      : float — Model confidence (max softmax probability)
    probabilities   : list  — Full 5-class probability vector
    latency_ms      : float — Time from R-peak detection to result (ms)
    is_alert        : bool  — True if confidence exceeds threshold for
                              a non-Normal class
    """

    def __init__(
        self,
        sample_index: int,
        timestamp_s: float,
        predicted_class: int,
        probabilities: np.ndarray,
        latency_ms: float,
        confidence_threshold: float = 0.70,
    ) -> None:
        self.sample_index = sample_index
        self.timestamp_s = timestamp_s
        self.predicted_class = predicted_class
        self.class_name = CLASS_NAMES[predicted_class]
        self.confidence = float(probabilities[predicted_class])
        self.probabilities = probabilities.tolist()
        self.latency_ms = latency_ms
        self.danger_level = CLASS_DANGER[predicted_class]

        # Alert if: (1) non-normal class, (2) above confidence threshold
        self.is_alert = (
            predicted_class != 0
            and self.confidence >= confidence_threshold
        )

    def __repr__(self) -> str:
        alert_flag = " ⚠️ ALERT" if self.is_alert else ""
        return (
            f"[t={self.timestamp_s:.2f}s] "
            f"{self.class_name} (conf={self.confidence:.2%})"
            f"{alert_flag}"
        )

    def to_dict(self) -> Dict:
        return {
            "sample_index": self.sample_index,
            "timestamp_s": round(self.timestamp_s, 4),
            "predicted_class": self.predicted_class,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "probabilities": [round(p, 4) for p in self.probabilities],
            "latency_ms": round(self.latency_ms, 2),
            "is_alert": self.is_alert,
            "danger_level": self.danger_level,
        }


class RealTimeECGInference:
    """
    Real-time ECG arrhythmia classification engine.

    Processes a continuous ECG stream sample-by-sample or in small chunks,
    detecting R-peaks and classifying each heartbeat as it is completed.

    Parameters
    ----------
    model_path           : str   — Path to saved .h5 model file
    fs                   : float — Sampling frequency in Hz (default: 360)
    buffer_duration_s    : float — Ring buffer duration in seconds (default: 5)
    confidence_threshold : float — Min confidence to trigger alert (default: 0.7)
    alert_callback       : callable, optional — Called when an alert is triggered.
                           Signature: callback(InferenceResult)
    """

    def __init__(
        self,
        model_path: str,
        fs: float = 360.0,
        buffer_duration_s: float = 5.0,
        confidence_threshold: float = 0.70,
        alert_callback: Optional[Callable[[InferenceResult], None]] = None,
    ) -> None:
        self.fs = fs
        self.buffer_duration_s = buffer_duration_s
        self.confidence_threshold = confidence_threshold
        self.alert_callback = alert_callback

        # Buffer capacity in samples
        self.buffer_size = int(buffer_duration_s * fs)

        # ── Load model ────────────────────────────────────────────────────────
        logger.info(f"Loading model from: {model_path}")
        self.model = self._load_model(model_path)
        logger.info("Model loaded successfully.")

        # ── Initialize preprocessing components ────────────────────────────────
        self.bandpass = BandpassFilter(lowcut=0.5, highcut=40.0, fs=fs, order=4)
        self.r_peak_detector = RPeakDetector(fs=fs, min_rr_ms=200.0)
        self.segmenter = HeartbeatSegmenter(
            fs=fs,
            samples_before=180,
            samples_after=180,
            normalize=True,
        )

        # ── Ring buffers ──────────────────────────────────────────────────────
        # Raw signal buffer for filtering
        self._raw_buffer: deque = deque(maxlen=self.buffer_size)
        # Track which R-peak sample indices have already been processed
        self._processed_peaks: set = set()

        # Global sample counter (used for timestamps)
        self._total_samples: int = 0

        # Inference history
        self._results: List[InferenceResult] = []
        self._latencies_ms: List[float] = []

        logger.info(
            f"RealTimeECGInference ready | fs={fs} Hz | "
            f"buffer={buffer_duration_s}s ({self.buffer_size} samples)"
        )

    def process_sample(self, sample: float) -> Optional[InferenceResult]:
        """
        Process a single ECG sample in real time.

        Call this function at the signal acquisition rate (360 Hz) for each
        new ECG sample. Returns an InferenceResult if a heartbeat has been
        classified, None otherwise.

        Parameters
        ----------
        sample : float — Single ECG sample value (mV)

        Returns
        -------
        result : InferenceResult or None
        """
        self._raw_buffer.append(float(sample))
        self._total_samples += 1

        # Need enough samples to filter and detect peaks
        if len(self._raw_buffer) < self.segmenter.segment_length:
            return None

        # Check for new R-peaks every 50 samples (140 ms at 360 Hz)
        # This reduces computation while maintaining responsiveness
        if self._total_samples % 50 != 0:
            return None

        return self._run_detection_and_inference()

    def process_chunk(
        self, chunk: np.ndarray
    ) -> List[InferenceResult]:
        """
        Process a chunk of ECG samples (more efficient than sample-by-sample).

        Parameters
        ----------
        chunk : np.ndarray of shape (N,) — Block of consecutive ECG samples

        Returns
        -------
        results : list of InferenceResult — Classified heartbeats in this chunk
        """
        chunk_results = []

        for sample in chunk:
            self._raw_buffer.append(float(sample))
            self._total_samples += 1

        # Run detection on the full updated buffer
        result = self._run_detection_and_inference()
        if result is not None:
            chunk_results.append(result)

        return chunk_results

    def process_full_record(
        self,
        ecg_signal: np.ndarray,
        chunk_size: int = 360,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> List[InferenceResult]:
        """
        Process a complete ECG recording as if in real-time.

        Simulates streaming by feeding the signal in chunks.
        Useful for evaluating latency and accuracy on existing recordings.

        Parameters
        ----------
        ecg_signal        : np.ndarray — Full ECG signal
        chunk_size        : int        — Samples per processing chunk (1 second)
        progress_callback : callable  — Called with (samples_processed, total)

        Returns
        -------
        results : list of all InferenceResult objects
        """
        total_samples = len(ecg_signal)
        all_results: List[InferenceResult] = []

        logger.info(
            f"Processing {total_samples} samples "
            f"({total_samples / self.fs:.1f}s at {self.fs} Hz)..."
        )

        for start in range(0, total_samples, chunk_size):
            end = min(start + chunk_size, total_samples)
            chunk = ecg_signal[start:end]

            chunk_results = self.process_chunk(chunk)
            all_results.extend(chunk_results)

            if progress_callback:
                progress_callback(end, total_samples)

        # Flush remaining buffer
        final_results = self._flush_buffer()
        all_results.extend(final_results)

        # Log latency statistics
        if self._latencies_ms:
            logger.info(
                f"Processed {len(all_results)} heartbeats | "
                f"Mean latency: {np.mean(self._latencies_ms):.1f} ms | "
                f"Max latency: {np.max(self._latencies_ms):.1f} ms"
            )

        return all_results

    def get_latency_stats(self) -> Dict:
        """Return inference latency statistics (ms)."""
        if not self._latencies_ms:
            return {}

        return {
            "mean_ms": float(np.mean(self._latencies_ms)),
            "std_ms": float(np.std(self._latencies_ms)),
            "min_ms": float(np.min(self._latencies_ms)),
            "max_ms": float(np.max(self._latencies_ms)),
            "p95_ms": float(np.percentile(self._latencies_ms, 95)),
            "p99_ms": float(np.percentile(self._latencies_ms, 99)),
            "n_beats": len(self._latencies_ms),
            "budget_met_pct": float(
                np.mean(np.array(self._latencies_ms) < 100.0) * 100
            ),
        }

    def reset(self) -> None:
        """Reset all buffers and state for a new recording."""
        self._raw_buffer.clear()
        self._processed_peaks.clear()
        self._total_samples = 0
        self._results.clear()
        self._latencies_ms.clear()
        logger.debug("Inference engine reset.")

    # ─────────────────────────────────────────────────────────────────────────
    # Private methods
    # ─────────────────────────────────────────────────────────────────────────

    def _load_model(self, model_path: str) -> keras.Model:
        """Load model from .h5 file with custom objects."""
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

        from training.trainer import MacroF1Score

        model = keras.models.load_model(
            model_path,
            custom_objects={"MacroF1Score": MacroF1Score},
        )
        return model

    def _run_detection_and_inference(self) -> Optional[InferenceResult]:
        """
        Run the full pipeline on the current buffer contents.

        Steps:
          1. Convert ring buffer to numpy array
          2. Apply bandpass filter
          3. Detect R-peaks
          4. Find newly detected peaks (not yet processed)
          5. Extract segment and run model inference

        Returns the most recent InferenceResult if a new beat was classified.
        """
        # Convert ring buffer to numpy
        buffer = np.array(self._raw_buffer, dtype=np.float64)

        # Bandpass filter
        try:
            filtered = self.bandpass.filter(buffer)
        except ValueError:
            return None

        # Detect R-peaks
        r_peaks = self.r_peak_detector.detect(filtered)

        # Offset: peaks are relative to buffer start
        # Map to global sample space
        buffer_start = self._total_samples - len(buffer)

        # Find new (unprocessed) peaks
        new_result = None
        for peak_local in r_peaks:
            peak_global = buffer_start + peak_local

            if peak_global in self._processed_peaks:
                continue

            # Mark as processed
            self._processed_peaks.add(peak_global)

            # Keep processed set from growing unboundedly
            if len(self._processed_peaks) > 10000:
                # Remove old entries
                min_peak = peak_global - int(self.fs * 60)  # Keep 60s window
                self._processed_peaks = {
                    p for p in self._processed_peaks if p >= min_peak
                }

            # Time this inference step
            inference_start = time.perf_counter()

            # Extract segment from local buffer
            segment = self.segmenter.extract_segment_with_padding(
                signal=filtered,
                r_peak_idx=int(peak_local),
            )

            # Reshape for model input: (1, 360, 1)
            segment_tensor = segment.reshape(1, -1, 1).astype(np.float32)

            # Model inference
            probabilities = self.model(
                segment_tensor, training=False
            ).numpy()[0]

            predicted_class = int(np.argmax(probabilities))

            # Compute latency
            inference_end = time.perf_counter()
            latency_ms = (inference_end - inference_start) * 1000.0
            self._latencies_ms.append(latency_ms)

            # Compute timestamp
            timestamp_s = peak_global / self.fs

            # Build result
            result = InferenceResult(
                sample_index=int(peak_global),
                timestamp_s=timestamp_s,
                predicted_class=predicted_class,
                probabilities=probabilities,
                latency_ms=latency_ms,
                confidence_threshold=self.confidence_threshold,
            )

            self._results.append(result)
            new_result = result

            # Log result
            logger.debug(str(result))

            # Trigger alert callback if needed
            if result.is_alert and self.alert_callback:
                try:
                    self.alert_callback(result)
                except Exception as e:
                    logger.error(f"Alert callback error: {e}")

        return new_result

    def _flush_buffer(self) -> List[InferenceResult]:
        """Process any remaining undetected peaks in the final buffer."""
        # Run one final detection pass
        result = self._run_detection_and_inference()
        return [result] if result is not None else []


# ─────────────────────────────────────────────────────────────────────────────
# Streaming simulator for testing
# ─────────────────────────────────────────────────────────────────────────────

class ECGStreamSimulator:
    """
    Simulates a real-time ECG stream from a stored recording.

    Feeds samples to the inference engine at the native acquisition rate,
    measuring end-to-end latency including any processing overhead.

    Parameters
    ----------
    ecg_signal    : np.ndarray — Pre-loaded ECG signal
    inference_engine : RealTimeECGInference
    fs            : float  — Sampling rate (default: 360 Hz)
    """

    def __init__(
        self,
        ecg_signal: np.ndarray,
        inference_engine: RealTimeECGInference,
        fs: float = 360.0,
    ) -> None:
        self.ecg_signal = ecg_signal
        self.engine = inference_engine
        self.fs = fs
        self.results: List[InferenceResult] = []

    def run(
        self,
        realtime: bool = False,
        verbose: bool = True,
    ) -> List[InferenceResult]:
        """
        Run the full simulation.

        Parameters
        ----------
        realtime : bool — If True, add artificial delays to simulate real-time
        verbose  : bool — Print progress updates

        Returns
        -------
        results : list of InferenceResult
        """
        n_samples = len(self.ecg_signal)

        if verbose:
            print(f"\nStreaming {n_samples} samples ({n_samples/self.fs:.1f}s)...")
            print(f"{'Time':>8} | {'Class':>20} | {'Conf':>7} | {'Latency':>9}")
            print("-" * 55)

        for i, sample in enumerate(self.ecg_signal):
            if realtime:
                # Simulate 360 Hz acquisition rate
                time.sleep(1.0 / self.fs)

            result = self.engine.process_sample(float(sample))

            if result is not None:
                self.results.append(result)
                if verbose:
                    alert_flag = " ⚠️" if result.is_alert else "   "
                    print(
                        f"{result.timestamp_s:>7.2f}s | "
                        f"{result.class_name:>20} | "
                        f"{result.confidence:>6.1%} | "
                        f"{result.latency_ms:>7.1f} ms"
                        f"{alert_flag}"
                    )

        if verbose:
            print("-" * 55)
            stats = self.engine.get_latency_stats()
            if stats:
                print(f"\nLatency Statistics:")
                print(f"  Mean: {stats['mean_ms']:.1f} ms")
                print(f"  Max:  {stats['max_ms']:.1f} ms")
                print(f"  P99:  {stats['p99_ms']:.1f} ms")
                print(f"  Budget met (<100ms): {stats['budget_met_pct']:.1f}%")
            print(f"\nTotal beats classified: {len(self.results)}")

        return self.results


# ─────────────────────────────────────────────────────────────────────────────
# Command-line entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    parser = argparse.ArgumentParser(
        description="Real-time ECG Arrhythmia Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--record",
        type=str,
        default="data/mitdb/119",
        help="Path to MIT-BIH record (without extension)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="outputs/checkpoints/best_model.h5",
        help="Path to trained model .h5 file",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Duration of ECG to process (seconds)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.70,
        help="Confidence threshold for alerts",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualization of predictions",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    # ── Alert callback ────────────────────────────────────────────────────────
    alert_count = [0]

    def on_alert(result: InferenceResult) -> None:
        alert_count[0] += 1
        print(
            f"\n🚨 ARRHYTHMIA ALERT #{alert_count[0]}: "
            f"{result.class_name} at t={result.timestamp_s:.2f}s "
            f"(confidence: {result.confidence:.1%})"
        )

    # ── Load ECG signal ───────────────────────────────────────────────────────
    try:
        import wfdb
        record = wfdb.rdrecord(args.record)
        ann = wfdb.rdann(args.record, "atr")
        fs = float(record.fs)
        ecg_signal = record.p_signal[:, 0]  # Lead 0 (MLII)

        # Truncate to requested duration
        n_samples = int(args.duration * fs)
        ecg_signal = ecg_signal[:n_samples]

        print(f"Record: {args.record}")
        print(f"Signal: {len(ecg_signal)} samples ({len(ecg_signal)/fs:.1f}s at {fs} Hz)")

    except FileNotFoundError:
        print(f"Record '{args.record}' not found. Generating synthetic ECG...")
        fs = 360.0
        n_samples = int(args.duration * fs)
        t = np.linspace(0, args.duration, n_samples)

        # Synthetic ECG with 72 bpm normal sinus rhythm
        ecg_signal = np.sin(2 * np.pi * 1.2 * t) * np.exp(-0.1 * (t % 0.83))
        ecg_signal += 0.05 * np.random.randn(n_samples)

    # ── Run inference ─────────────────────────────────────────────────────────
    try:
        engine = RealTimeECGInference(
            model_path=args.model,
            fs=fs,
            confidence_threshold=args.threshold,
            alert_callback=on_alert,
        )

        simulator = ECGStreamSimulator(
            ecg_signal=ecg_signal,
            inference_engine=engine,
            fs=fs,
        )

        results = simulator.run(realtime=False, verbose=True)

        # Print summary
        class_counts = {}
        for r in results:
            class_counts[r.class_name] = class_counts.get(r.class_name, 0) + 1

        print("\nBeat Classification Summary:")
        for class_name, count in sorted(class_counts.items()):
            print(f"  {class_name}: {count}")

        print(f"\nTotal alerts triggered: {alert_count[0]}")

    except FileNotFoundError:
        print(f"\nModel not found at '{args.model}'.")
        print("Please train the model first: bash scripts/train_model.sh")
        sys.exit(1)
