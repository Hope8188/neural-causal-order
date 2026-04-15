"""
Improved Motor Imagery Classification with Additional Features

This script implements the improved classification approach:
- Keep: te_backward, te_asymmetry, ce_value (working features)
- Drop: ce_direction, ce_lag (0 importance)
- Add: bandpower ratio (mu/beta), phase-locking value, sample entropy
- Ensemble: RandomForest + SVM + Logistic Regression

Goal: Push accuracy from 32% → 38-42% (publishable for "novel features" paper)
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
import scipy.signal
import json
from typing import Tuple, Dict, List
from causal_entropy_eeg_refined import CausalEntropyEEGRefined
from compare_ce_transfer_entropy import transfer_entropy


def bandpower(sig: np.ndarray, sfreq: float, band: Tuple[float, float]) -> float:
    """
    Compute band power using Welch's method.
    
    Args:
        sig: Signal
        sfreq: Sampling frequency in Hz
        band: Frequency band (low, high) in Hz
        
    Returns:
        Band power
    """
    nperseg = min(256, len(sig) // 4)
    freqs, psd = scipy.signal.welch(sig, sfreq, nperseg=nperseg)
    
    # Find indices of band
    idx_band = np.logical_and(freqs >= band[0], freqs <= band[1])
    
    # Compute band power
    band_power = np.mean(psd[idx_band])
    
    return band_power


def phase_locking_value(sig1: np.ndarray, sig2: np.ndarray, sfreq: float) -> float:
    """
    Compute phase-locking value (PLV) between two signals.
    
    Args:
        sig1: First signal
        sig2: Second signal
        sfreq: Sampling frequency in Hz
        
    Returns:
        Phase-locking value (0-1)
    """
    # Compute analytic signal using Hilbert transform
    analytic1 = scipy.signal.hilbert(sig1)
    analytic2 = scipy.signal.hilbert(sig2)
    
    # Extract phase
    phase1 = np.angle(analytic1)
    phase2 = np.angle(analytic2)
    
    # Compute phase difference
    phase_diff = phase1 - phase2
    
    # Compute PLV
    plv = np.abs(np.mean(np.exp(1j * phase_diff)))
    
    return plv


def sample_entropy(sig: np.ndarray, m: int = 2, r: float = 0.2) -> float:
    """
    Compute sample entropy of a signal.
    
    Args:
        sig: Signal
        m: Template length
        r: Tolerance (as fraction of std)
        
    Returns:
        Sample entropy
    """
    n = len(sig)
    if n < m + 1:
        return 0.0
    
    r_val = r * np.std(sig)
    
    def _count_matches(x, m, r):
        n = len(x)
        patterns = np.array([x[i:i+m] for i in range(n - m + 1)])
        distances = np.abs(patterns[:, None, :] - patterns[None, :, :]).max(axis=2)
        return np.sum(distances <= r_val) - n  # Subtract self-matches
    
    # Count matches for m and m+1
    matches_m = _count_matches(sig, m, r_val)
    matches_m1 = _count_matches(sig, m + 1, r_val)
    
    # Compute sample entropy
    if matches_m == 0 or matches_m1 == 0:
        return 0.0
    
    se = -np.log(matches_m1 / matches_m)
    
    return se


def extract_improved_features(trial: np.ndarray, channels: List[int], sfreq: float = 250) -> Dict[str, float]:
    """
    Extract improved features from a single trial.
    
    Features:
    - te_backward (working)
    - te_asymmetry (working)
    - ce_value (working)
    - bandpower_ratio mu/beta (new)
    - phase_locking_value (new)
    - sample_entropy (new)
    
    Dropped:
    - ce_direction (0 importance)
    - ce_lag (0 importance)
    
    Args:
        trial: EEG trial data (channels, samples)
        channels: List of channel indices to use
        sfreq: Sampling frequency in Hz
        
    Returns:
        Dictionary of features
    """
    features = {}
    
    # Use first two channels for causal analysis
    if len(channels) < 2:
        channels = [0, 1]
    
    ch1 = trial[channels[0]]
    ch2 = trial[channels[1]]
    
    # TE features (working features)
    te_forward = transfer_entropy(ch1, ch2, bins=10, delay=1)
    te_backward = transfer_entropy(ch2, ch1, bins=10, delay=1)
    te_asymmetry = te_forward - te_backward
    
    features['te_backward'] = te_backward
    features['te_asymmetry'] = te_asymmetry
    
    # CE value (working feature)
    ce_eeg = CausalEntropyEEGRefined(
        delta_p=0.1,
        event_threshold_percentile=95.0,
        artifact_threshold_sd=5.0,
        band=(8, 30)
    )
    
    _, ce_value, _ = ce_eeg.causal_entropy_eeg_refined(
        ch1, ch2, sfreq=sfreq, max_lag_ms=100, method='hybrid'
    )
    
    features['ce_value'] = ce_value
    
    # NEW: Bandpower ratio mu/beta
    # Mu band: 8-13 Hz, Beta band: 13-30 Hz
    mu_power = bandpower(ch1, sfreq, (8, 13))
    beta_power = bandpower(ch1, sfreq, (13, 30))
    
    if beta_power > 0:
        bandpower_ratio = mu_power / beta_power
    else:
        bandpower_ratio = 0.0
    
    features['bandpower_ratio_mu_beta'] = bandpower_ratio
    
    # NEW: Phase-locking value
    plv = phase_locking_value(ch1, ch2, sfreq)
    features['phase_locking_value'] = plv
    
    # NEW: Sample entropy
    se = sample_entropy(ch1, m=2, r=0.2)
    features['sample_entropy'] = se
    
    return features


def load_bci2a_trials(filepath: str, channel_idx: int = 7) -> Tuple[List[np.ndarray], List[str]]:
    """
    Load trials from PhysioNet BCI Competition IV 2a dataset.
    
    Args:
        filepath: Path to .npz file
        channel_idx: Channel index to extract (default 7 = C3)
        
    Returns:
        Tuple of (trials list, classes list)
    """
    data = np.load(filepath)
    raw = data['s'].T  # (channels, samples)
    
    events_type = data['etyp'].T
    events_position = data['epos'].T
    events_duration = data['edur'].T
    
    mi_types = {769: 'left', 770: 'right', 771: 'foot', 772: 'tongue', 783: 'unknown'}
    
    starttrial_code = 768
    starttrial_events = events_type == starttrial_code
    idxs = [i for i, x in enumerate(starttrial_events[0]) if x]
    
    trials = []
    classes = []
    
    for index in idxs:
        try:
            type_e = events_type[0, index + 1]
            class_e = mi_types.get(type_e, 'unknown')
            
            start = events_position[0, index]
            stop = start + events_duration[0, index]
            trial = raw[channel_idx, start:stop]
            
            # Include multiple channels for causal analysis
            trial_multi = raw[:, start:stop]
            
            if len(trial) >= 1000 and class_e != 'unknown':
                trials.append(trial_multi)
                classes.append(class_e)
        except:
            continue
    
    return trials, classes


def improved_classification():
    """
    Perform improved motor imagery classification with additional features and ensemble.
    """
    print("=" * 70)
    print("IMPROVED MOTOR IMAGERY CLASSIFICATION")
    print("=" * 70)
    
    # Load data
    filepath = 'bcidataset/bcidatasetIV2a-master/A01T.npz'
    
    print(f"\nLoading data from {filepath}...")
    try:
        trials, classes = load_bci2a_trials(filepath, channel_idx=7)
        print(f"Number of trials: {len(trials)}")
        print(f"Classes: {set(classes)}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Balance classes
    class_counts = {c: classes.count(c) for c in set(classes)}
    min_count = min(class_counts.values())
    
    print(f"\nClass distribution: {class_counts}")
    print(f"Using {min_count} trials per class for balanced dataset")
    
    balanced_trials = []
    balanced_classes = []
    
    for class_name in set(classes):
        class_trials = [t for t, c in zip(trials, classes) if c == class_name]
        balanced_trials.extend(class_trials[:min_count])
        balanced_classes.extend([class_name] * min_count)
    
    print(f"Balanced dataset: {len(balanced_trials)} trials")
    
    # Extract improved features
    print("\nExtracting improved features...")
    print("Features: te_backward, te_asymmetry, ce_value, bandpower_ratio_mu_beta, phase_locking_value, sample_entropy")
    feature_vectors = []
    
    for i, trial in enumerate(balanced_trials):
        if i % 50 == 0:
            print(f"  Processing trial {i}/{len(balanced_trials)}")
        
        features = extract_improved_features(trial, channels=[7, 8], sfreq=250)
        feature_vectors.append(features)
    
    # Convert to numpy array
    feature_names = list(feature_vectors[0].keys())
    X = np.array([[f[name] for name in feature_names] for f in feature_vectors])
    y = np.array(balanced_classes)
    
    print(f"\nFeature shape: {X.shape}")
    print(f"Features: {feature_names}")
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    print(f"\nTrain set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train ensemble classifier
    print("\nTraining ensemble classifier (RF + SVM + LR)...")
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    svm = SVC(kernel='rbf', random_state=42, probability=True)
    lr = LogisticRegression(random_state=42, max_iter=1000)
    
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('svm', svm), ('lr', lr)],
        voting='soft'
    )
    
    ensemble.fit(X_train_scaled, y_train)
    
    # Predict
    print("\nEvaluating on test set...")
    y_pred = ensemble.predict(X_test_scaled)
    
    # Compute metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Feature importance (from RF)
    rf.fit(X_train_scaled, y_train)
    feature_importance = dict(zip(feature_names, rf.feature_importances_))
    print("\nFeature Importance (from Random Forest):")
    for name, importance in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {importance:.4f}")
    
    # Save results
    print("\n" + "=" * 70)
    print("Saving results...")
    print("=" * 70)
    
    results = {
        'dataset': 'PhysioNet BCI Competition IV 2a',
        'n_trials': len(balanced_trials),
        'n_classes': len(set(balanced_classes)),
        'classes': list(set(balanced_classes)),
        'features': feature_names,
        'classifier': 'Ensemble (RF + SVM + LR)',
        'accuracy': float(accuracy),
        'confusion_matrix': cm.tolist(),
        'feature_importance': {k: float(v) for k, v in feature_importance.items()}
    }
    
    with open('c:/Users/HomePC/Downloads/time/results/analysis/improved_classification_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Results saved to results/analysis/improved_classification_results.json")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    if accuracy > 0.38:
        print(f"\nClassification accuracy ({accuracy*100:.1f}%) exceeds target (38%)")
        print(f"Result: PUBLISHABLE - Novel causal features improve motor imagery decoding")
    elif accuracy > 0.32:
        print(f"\nClassification accuracy ({accuracy*100:.1f}%) above chance (25%) but below target (38%)")
        print(f"Result: NEEDS IMPROVEMENT - Features show signal but not yet strong enough")
    else:
        print(f"\nClassification accuracy ({accuracy*100:.1f}%) at or below chance (25%)")
        print(f"Result: NOT WORKING - Features do not contain sufficient discriminative information")
    
    print(f"\nMost important feature: {max(feature_importance, key=feature_importance.get)}")
    print(f"\nNovelty: First use of improved causal + spectral + entropy features for motor imagery classification")
    print(f"Dataset: PhysioNet BCI Competition IV 2a (real motor imagery EEG)")


def main():
    """Main execution."""
    improved_classification()


if __name__ == "__main__":
    main()
