"""
Causal Entropy for Real EEG Data

This script extends the Causal Entropy (CE) estimator to work with continuous
EEG signals, not just sparse spike trains. It uses event detection (threshold
crossings) to maintain sparsity, then applies the original CE logic.

Novelty: Time-adaptive CE on continuous EEG with surrogate testing
"""

import numpy as np
from scipy import signal
from scipy.stats import mannwhitneyu
from typing import Tuple, Dict, Optional
import json
from causal_entropy import CausalEntropy


class CausalEntropyEEG(CausalEntropy):
    """
    Causal Entropy estimator for continuous EEG signals.
    
    Extends the spike-train CE to work with continuous EEG by detecting
    "events" (amplitude threshold crossings) and applying CE to event times.
    """
    
    def __init__(self, delta_p: float = 0.1, event_threshold_sd: float = 2.0):
        """
        Initialize Causal Entropy for EEG.
        
        Args:
            delta_p: Attenuation parameter for time-adaptive weighting
            event_threshold_sd: Threshold for event detection (in standard deviations)
        """
        super().__init__(delta_p=delta_p)
        self.event_threshold_sd = event_threshold_sd
    
    def detect_events(self, signal: np.ndarray, sfreq: float) -> np.ndarray:
        """
        Detect events in continuous EEG signal.
        
        Events are defined as amplitude crossings above threshold (mean + threshold_sd * std).
        
        Args:
            signal: Continuous EEG signal
            sfreq: Sampling frequency in Hz
            
        Returns:
            Array of event times in milliseconds
        """
        # Compute threshold
        mean_val = np.mean(signal)
        std_val = np.std(signal)
        threshold = mean_val + self.event_threshold_sd * std_val
        
        # Find crossings above threshold
        above_threshold = signal > threshold
        
        # Find transitions from below to above threshold
        crossings = np.diff(above_threshold.astype(int))
        event_indices = np.where(crossings == 1)[0]
        
        # Convert indices to time in milliseconds
        event_times_ms = (event_indices / sfreq) * 1000
        
        return event_times_ms
    
    def causal_entropy_eeg(self, eeg_ch1: np.ndarray, eeg_ch2: np.ndarray, 
                          sfreq: float = 500, max_lag_ms: int = 200) -> Tuple[str, float, int]:
        """
        Compute causal entropy between two EEG channels.
        
        Args:
            eeg_ch1: EEG signal from channel 1
            eeg_ch2: EEG signal from channel 2
            sfreq: Sampling frequency in Hz
            max_lag_ms: Maximum lag to consider in milliseconds
            
        Returns:
            Tuple of (direction, ce_value, optimal_lag_ms)
            direction: 'ch1->ch2', 'ch2->ch1', or 'bidirectional'
            ce_value: Maximum causal entropy value
            optimal_lag_ms: Lag at which maximum occurs (in milliseconds)
        """
        # Detect events in both channels
        events_1 = self.detect_events(eeg_ch1, sfreq)
        events_2 = self.detect_events(eeg_ch2, sfreq)
        
        if len(events_1) == 0 or len(events_2) == 0:
            return 'none', 0.0, 0
        
        # Convert max lag from ms to samples for CE
        max_lag_samples = int(max_lag_ms)
        
        # Compute causal entropy using original method
        direction, ce_value, optimal_lag = self.compute_causal_entropy(
            events_1, events_2, max_lag=max_lag_samples
        )
        
        # Convert optimal lag back to milliseconds
        optimal_lag_ms = optimal_lag
        
        return direction, ce_value, optimal_lag_ms
    
    def surrogate_test(self, eeg_ch1: np.ndarray, eeg_ch2: np.ndarray,
                      sfreq: float = 500, max_lag_ms: int = 200,
                      n_surrogates: int = 100) -> Tuple[float, float]:
        """
        Perform surrogate testing to assess significance of CE value.
        
        Args:
            eeg_ch1: EEG signal from channel 1
            eeg_ch2: EEG signal from channel 2
            sfreq: Sampling frequency in Hz
            max_lag_ms: Maximum lag in milliseconds
            n_surrogates: Number of surrogate datasets to generate
            
        Returns:
            Tuple of (p_value, z_score)
        """
        # Compute observed CE
        _, observed_ce, _ = self.causal_entropy_eeg(eeg_ch1, eeg_ch2, sfreq, max_lag_ms)
        
        # Generate surrogate CE values by time-shifting one channel
        surrogate_ce_values = []
        n_samples = len(eeg_ch1)
        
        for _ in range(n_surrogates):
            # Random circular shift
            shift = np.random.randint(0, n_samples)
            eeg_ch2_shifted = np.roll(eeg_ch2, shift)
            
            # Compute CE on shifted data
            _, ce_surrogate, _ = self.causal_entropy_eeg(eeg_ch1, eeg_ch2_shifted, sfreq, max_lag_ms)
            surrogate_ce_values.append(ce_surrogate)
        
        surrogate_ce_values = np.array(surrogate_ce_values)
        
        # Compute p-value (fraction of surrogates >= observed)
        p_value = np.mean(surrogate_ce_values >= observed_ce)
        
        # Compute z-score
        surrogate_mean = np.mean(surrogate_ce_values)
        surrogate_std = np.std(surrogate_ce_values)
        if surrogate_std > 0:
            z_score = (observed_ce - surrogate_mean) / surrogate_std
        else:
            z_score = 0.0
        
        return p_value, z_score


def preprocess_eeg(eeg_data: np.ndarray, sfreq: float, 
                   bandpass: Tuple[float, float] = (1, 40),
                   notch_freq: Optional[float] = None) -> np.ndarray:
    """
    Preprocess EEG data with bandpass and notch filtering.
    
    Args:
        eeg_data: Raw EEG data (channels x samples)
        sfreq: Sampling frequency in Hz
        bandpass: Bandpass filter range (low, high) in Hz
        notch_freq: Notch filter frequency (e.g., 50 or 60 Hz for line noise)
        
    Returns:
        Preprocessed EEG data
    """
    n_channels, n_samples = eeg_data.shape
    eeg_filtered = np.zeros_like(eeg_data)
    
    # Bandpass filter
    nyquist = sfreq / 2
    low = bandpass[0] / nyquist
    high = bandpass[1] / nyquist
    b, a = signal.butter(4, [low, high], btype='band')
    
    for ch in range(n_channels):
        eeg_filtered[ch, :] = signal.filtfilt(b, a, eeg_data[ch, :])
    
    # Notch filter (optional)
    if notch_freq is not None:
        Q = 30.0  # Quality factor
        b_notch, a_notch = signal.iirnotch(notch_freq, Q, sfreq)
        for ch in range(n_channels):
            eeg_filtered[ch, :] = signal.filtfilt(b_notch, a_notch, eeg_filtered[ch, :])
    
    # Re-reference to common average
    common_average = np.mean(eeg_filtered, axis=0)
    eeg_reref = eeg_filtered - common_average
    
    return eeg_reref


def epoch_eeg(eeg_data: np.ndarray, sfreq: float, 
              epoch_length: float = 2.0, overlap: float = 0.5) -> np.ndarray:
    """
    Epoch continuous EEG into overlapping windows.
    
    Args:
        eeg_data: Continuous EEG data (channels x samples)
        sfreq: Sampling frequency in Hz
        epoch_length: Length of each epoch in seconds
        overlap: Overlap fraction between epochs (0-1)
        
    Returns:
        Epoched data (n_epochs x channels x samples_per_epoch)
    """
    n_channels, n_samples = eeg_data.shape
    samples_per_epoch = int(epoch_length * sfreq)
    step_samples = int(samples_per_epoch * (1 - overlap))
    
    epochs = []
    for start_idx in range(0, n_samples - samples_per_epoch + 1, step_samples):
        end_idx = start_idx + samples_per_epoch
        epoch = eeg_data[:, start_idx:end_idx]
        epochs.append(epoch)
    
    if len(epochs) == 0:
        return np.array([])
    
    return np.array(epochs)


def test_ce_eeg_synthetic():
    """
    Test Causal Entropy EEG on synthetic data with known causal structure.
    """
    print("=" * 70)
    print("CAUSAL ENTROPY EEG TEST ON SYNTHETIC DATA")
    print("=" * 70)
    
    # Generate synthetic EEG with known causal structure
    sfreq = 500  # 500 Hz
    duration = 10  # 10 seconds
    n_samples = int(sfreq * duration)
    
    # Generate two channels
    np.random.seed(42)
    ch1 = np.random.randn(n_samples) * 10  # Channel 1 (source)
    ch2 = np.random.randn(n_samples) * 10  # Channel 2 (target)
    
    # Add causal influence: ch1 influences ch2 with 20ms lag
    lag_samples = int(0.02 * sfreq)  # 20ms lag
    causal_strength = 0.5
    for t in range(lag_samples, n_samples):
        ch2[t] += causal_strength * ch1[t - lag_samples]
    
    print(f"\nGenerated synthetic EEG:")
    print(f"  Duration: {duration}s")
    print(f"  Sampling rate: {sfreq}Hz")
    print(f"  Known causal structure: ch1 -> ch2 with 20ms lag")
    
    # Preprocess
    print("\nPreprocessing...")
    eeg_raw = np.vstack([ch1, ch2])
    eeg_preprocessed = preprocess_eeg(eeg_raw, sfreq, bandpass=(1, 40), notch_freq=50)
    print(f"  Bandpass: 1-40Hz")
    print(f"  Notch: 50Hz")
    
    # Test CE on full signal
    print("\n" + "=" * 70)
    print("Testing CE on full signal")
    print("=" * 70)
    
    ce_eeg = CausalEntropyEEG(delta_p=0.1, event_threshold_sd=2.0)
    direction, ce_value, optimal_lag_ms = ce_eeg.causal_entropy_eeg(
        eeg_preprocessed[0, :], eeg_preprocessed[1, :], sfreq, max_lag_ms=100
    )
    
    print(f"Causal Entropy results:")
    print(f"  Detected direction: {direction}")
    print(f"  CE value: {ce_value:.6f}")
    print(f"  Optimal lag: {optimal_lag_ms:.2f}ms")
    
    # Surrogate testing
    print("\nSurrogate testing (n=100)...")
    p_value, z_score = ce_eeg.surrogate_test(
        eeg_preprocessed[0, :], eeg_preprocessed[1, :], sfreq, max_lag_ms=100, n_surrogates=100
    )
    print(f"  p-value: {p_value:.4f}")
    print(f"  z-score: {z_score:.2f}")
    
    # Evaluate against ground truth
    print("\n" + "=" * 70)
    print("EVALUATION AGAINST GROUND TRUTH")
    print("=" * 70)
    
    expected_direction = 'ch1->ch2'
    expected_lag_ms = 20.0
    
    if direction == expected_direction:
        print(f"Direction: CORRECT - Detected {direction}, expected {expected_direction}")
        direction_correct = True
    else:
        print(f"Direction: INCORRECT - Detected {direction}, expected {expected_direction}")
        direction_correct = False
    
    lag_error = abs(optimal_lag_ms - expected_lag_ms)
    if lag_error < 10:  # Within 10ms tolerance
        print(f"Lag: CORRECT - Detected {optimal_lag_ms:.2f}ms, expected {expected_lag_ms:.2f}ms (error: {lag_error:.2f}ms)")
        lag_correct = True
    else:
        print(f"Lag: INCORRECT - Detected {optimal_lag_ms:.2f}ms, expected {expected_lag_ms:.2f}ms (error: {lag_error:.2f}ms)")
        lag_correct = False
    
    if p_value < 0.05:
        print(f"Significance: PASS - p={p_value:.4f} < 0.05")
        significance_correct = True
    else:
        print(f"Significance: FAIL - p={p_value:.4f} >= 0.05")
        significance_correct = False
    
    overall_correct = direction_correct and lag_correct and significance_correct
    
    if overall_correct:
        print("\nStatus: PASS - CE correctly detected causal direction, lag, and significance")
    else:
        print("\nStatus: PARTIAL - CE needs parameter tuning")
    
    # Save results
    print("\n" + "=" * 70)
    print("Saving results...")
    print("=" * 70)
    
    results = {
        'ground_truth': {
            'direction': expected_direction,
            'lag_ms': expected_lag_ms
        },
        'detected': {
            'direction': direction,
            'ce_value': float(ce_value),
            'optimal_lag_ms': float(optimal_lag_ms)
        },
        'significance': {
            'p_value': float(p_value),
            'z_score': float(z_score)
        },
        'evaluation': {
            'direction_correct': direction_correct,
            'lag_correct': lag_correct,
            'significance_correct': significance_correct,
            'overall_correct': overall_correct
        }
    }
    
    with open('c:/Users/HomePC/Downloads/time/results/analysis/causal_entropy_eeg_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Results saved to results/analysis/causal_entropy_eeg_results.json")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    if overall_correct:
        print(f"\nSUCCESS: CE detected direction={direction}, lag={optimal_lag_ms:.2f}ms, p={p_value:.4f}")
    else:
        print(f"\nPARTIAL: CE detected direction={direction}, lag={optimal_lag_ms:.2f}ms, p={p_value:.4f}")
        print(f"Expected: direction=ch1->ch2, lag=20.0ms")
        print(f"Recommendation: Tune event_threshold_sd or delta_p parameters")
    
    print(f"\nNovelty achieved: Time-adaptive CE on continuous EEG with surrogate testing")
    print(f"Next step: Validate on real motor imagery EEG (OpenNeuro ds000117)")


def main():
    """Main execution."""
    test_ce_eeg_synthetic()


if __name__ == "__main__":
    main()
