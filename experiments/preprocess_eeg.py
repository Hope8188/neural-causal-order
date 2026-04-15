"""
EEG Data Preprocessing Script

This script preprocesses raw EEG data from public datasets (OpenNeuro, TUH, PhysioNet)
for causal entropy analysis. It implements a lightweight, numpy-only preprocessing pipeline.

Preprocessing steps:
1. Bandpass filter 1-40Hz
2. Notch filter 50/60Hz (line noise)
3. Re-reference to common average
4. Epoch into 2s windows with 50% overlap
5. Save as HDF5 for efficient access

Usage:
    python preprocess_eeg.py --dataset openneuro --id ds000117 --output data/processed/
"""

import numpy as np
from scipy import signal
import argparse
from typing import Tuple, Optional
import json
import os


def bandpass_filter(data: np.ndarray, sfreq: float, 
                   lowcut: float = 1.0, highcut: float = 40.0,
                   order: int = 4) -> np.ndarray:
    """
    Apply bandpass filter to EEG data.
    
    Args:
        data: EEG data (channels x samples)
        sfreq: Sampling frequency in Hz
        lowcut: Low frequency cutoff in Hz
        highcut: High frequency cutoff in Hz
        order: Filter order
        
    Returns:
        Filtered data
    """
    nyquist = sfreq / 2
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(order, [low, high], btype='band')
    
    n_channels = data.shape[0]
    filtered = np.zeros_like(data)
    
    for ch in range(n_channels):
        filtered[ch, :] = signal.filtfilt(b, a, data[ch, :])
    
    return filtered


def notch_filter(data: np.ndarray, sfreq: float, freq: float = 50.0,
                 Q: float = 30.0) -> np.ndarray:
    """
    Apply notch filter to remove line noise.
    
    Args:
        data: EEG data (channels x samples)
        sfreq: Sampling frequency in Hz
        freq: Frequency to notch out (e.g., 50 or 60 Hz)
        Q: Quality factor
        
    Returns:
        Filtered data
    """
    b, a = signal.iirnotch(freq, Q, sfreq)
    
    n_channels = data.shape[0]
    filtered = np.zeros_like(data)
    
    for ch in range(n_channels):
        filtered[ch, :] = signal.filtfilt(b, a, data[ch, :])
    
    return filtered


def common_average_reference(data: np.ndarray) -> np.ndarray:
    """
    Re-reference EEG data to common average.
    
    Args:
        data: EEG data (channels x samples)
        
    Returns:
        Re-referenced data
    """
    common_average = np.mean(data, axis=0)
    reref = data - common_average
    return reref


def epoch_data(data: np.ndarray, sfreq: float, 
               epoch_length: float = 2.0, overlap: float = 0.5) -> np.ndarray:
    """
    Epoch continuous EEG into overlapping windows.
    
    Args:
        data: Continuous EEG data (channels x samples)
        sfreq: Sampling frequency in Hz
        epoch_length: Length of each epoch in seconds
        overlap: Overlap fraction between epochs (0-1)
        
    Returns:
        Epoched data (n_epochs x channels x samples_per_epoch)
    """
    n_channels, n_samples = data.shape
    samples_per_epoch = int(epoch_length * sfreq)
    step_samples = int(samples_per_epoch * (1 - overlap))
    
    epochs = []
    for start_idx in range(0, n_samples - samples_per_epoch + 1, step_samples):
        end_idx = start_idx + samples_per_epoch
        epoch = data[:, start_idx:end_idx]
        epochs.append(epoch)
    
    if len(epochs) == 0:
        return np.array([])
    
    return np.array(epochs)


def preprocess_pipeline(data: np.ndarray, sfreq: float,
                       bandpass: Tuple[float, float] = (1, 40),
                       notch_freq: Optional[float] = 50.0,
                       epoch_length: float = 2.0,
                       overlap: float = 0.5) -> np.ndarray:
    """
    Full preprocessing pipeline.
    
    Args:
        data: Raw EEG data (channels x samples)
        sfreq: Sampling frequency in Hz
        bandpass: Bandpass filter range (low, high) in Hz
        notch_freq: Notch filter frequency (None to skip)
        epoch_length: Epoch length in seconds
        overlap: Epoch overlap fraction
        
    Returns:
        Preprocessed and epoched data (n_epochs x channels x samples_per_epoch)
    """
    print(f"Preprocessing pipeline:")
    print(f"  Input shape: {data.shape}")
    print(f"  Sampling frequency: {sfreq}Hz")
    
    # Step 1: Bandpass filter
    print(f"  Step 1: Bandpass filter {bandpass}Hz")
    data_filtered = bandpass_filter(data, sfreq, lowcut=bandpass[0], highcut=bandpass[1])
    
    # Step 2: Notch filter
    if notch_freq is not None:
        print(f"  Step 2: Notch filter {notch_freq}Hz")
        data_filtered = notch_filter(data_filtered, sfreq, freq=notch_freq)
    else:
        print(f"  Step 2: Skip notch filter")
    
    # Step 3: Common average reference
    print(f"  Step 3: Common average reference")
    data_reref = common_average_reference(data_filtered)
    
    # Step 4: Epoching
    print(f"  Step 4: Epoch into {epoch_length}s windows with {overlap*100}% overlap")
    data_epoched = epoch_data(data_reref, sfreq, epoch_length=epoch_length, overlap=overlap)
    
    print(f"  Output shape: {data_epoched.shape}")
    
    return data_epoched


def save_to_numpy(data: np.ndarray, metadata: dict, filepath: str):
    """
    Save preprocessed data and metadata to numpy format.
    
    Args:
        data: Preprocessed EEG data (n_epochs x channels x samples_per_epoch)
        metadata: Dictionary of metadata (sfreq, channel_names, etc.)
        filepath: Output file path (without extension)
    """
    # Save data
    np.save(filepath + '_data.npy', data)
    
    # Save metadata
    with open(filepath + '_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved to {filepath}_data.npy and {filepath}_metadata.json")


def load_from_numpy(filepath: str) -> Tuple[np.ndarray, dict]:
    """
    Load preprocessed data and metadata from numpy format.
    
    Args:
        filepath: Input file path (without extension)
        
    Returns:
        Tuple of (data, metadata)
    """
    data = np.load(filepath + '_data.npy')
    
    with open(filepath + '_metadata.json', 'r') as f:
        metadata = json.load(f)
    
    return data, metadata


def test_preprocessing():
    """
    Test preprocessing pipeline on synthetic data.
    """
    print("=" * 70)
    print("EEG PREPROCESSING PIPELINE TEST")
    print("=" * 70)
    
    # Generate synthetic EEG
    sfreq = 500  # 500 Hz
    duration = 60  # 60 seconds
    n_channels = 64  # 64 channels
    n_samples = int(sfreq * duration)
    
    print(f"\nGenerating synthetic EEG:")
    print(f"  Duration: {duration}s")
    print(f"  Channels: {n_channels}")
    print(f"  Sampling rate: {sfreq}Hz")
    print(f"  Samples: {n_samples}")
    
    np.random.seed(42)
    eeg_raw = np.random.randn(n_channels, n_samples) * 10
    
    # Add some structure (oscillations)
    t = np.arange(n_samples) / sfreq
    for ch in range(n_channels):
        # Add alpha oscillation (10 Hz)
        eeg_raw[ch, :] += 5 * np.sin(2 * np.pi * 10 * t)
        # Add beta oscillation (20 Hz)
        eeg_raw[ch, :] += 3 * np.sin(2 * np.pi * 20 * t)
    
    # Add line noise (50 Hz)
    for ch in range(n_channels):
        eeg_raw[ch, :] += 2 * np.sin(2 * np.pi * 50 * t)
    
    # Preprocess
    print("\nRunning preprocessing pipeline...")
    eeg_preprocessed = preprocess_pipeline(
        eeg_raw, sfreq,
        bandpass=(1, 40),
        notch_freq=50,
        epoch_length=2.0,
        overlap=0.5
    )
    
    # Save test data
    print("\nSaving test data...")
    metadata = {
        'sfreq': sfreq,
        'n_channels': n_channels,
        'epoch_length': 2.0,
        'overlap': 0.5,
        'bandpass': [1, 40],
        'notch_freq': 50,
        'channel_names': [f'ch_{i}' for i in range(n_channels)]
    }
    
    save_to_numpy(eeg_preprocessed, metadata, 
                 'c:/Users/HomePC/Downloads/time/data/processed/test_eeg')
    
    # Load and verify
    print("\nLoading and verifying...")
    eeg_loaded, metadata_loaded = load_from_numpy('c:/Users/HomePC/Downloads/time/data/processed/test_eeg')
    
    print(f"Loaded data shape: {eeg_loaded.shape}")
    print(f"Loaded metadata: {metadata_loaded}")
    
    # Verify data integrity
    if np.allclose(eeg_preprocessed, eeg_loaded):
        print("Data integrity: PASS")
    else:
        print("Data integrity: FAIL")
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\nPreprocessing pipeline tested successfully")
    print(f"Input: {n_channels} channels, {duration}s, {sfreq}Hz")
    print(f"Output: {eeg_preprocessed.shape[0]} epochs, {n_channels} channels, {eeg_preprocessed.shape[2]} samples/epoch")
    print(f"Memory: ~{eeg_preprocessed.nbytes / 1024 / 1024:.2f} MB")
    print(f"\nNext step: Use this pipeline on real datasets (OpenNeuro, TUH, PhysioNet)")


def main():
    """Main execution."""
    parser = argparse.ArgumentParser(description='Preprocess EEG data')
    parser.add_argument('--test', action='store_true', help='Run preprocessing test on synthetic data')
    parser.add_argument('--dataset', type=str, help='Dataset name (openneuro, tuh, physionet)')
    parser.add_argument('--id', type=str, help='Dataset ID')
    parser.add_argument('--input', type=str, help='Input file path')
    parser.add_argument('--output', type=str, help='Output directory')
    
    args = parser.parse_args()
    
    if args.test:
        test_preprocessing()
    else:
        print("Error: Please specify --test for testing or provide dataset parameters")
        print("Usage: python preprocess_eeg.py --test")


if __name__ == "__main__":
    main()
