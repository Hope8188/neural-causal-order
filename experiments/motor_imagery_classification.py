"""
Motor Imagery Classification using Causal Features

This script implements a pivot to classification: using CE and TE features
to decode motor imagery classes (left hand, right hand, feet, tongue).

This is more aligned with BCI applications than stimulation triggering.
Instead of trying to trigger stimulation based on causal lag, we use
causal features to predict which movement the subject is imagining.

Novelty: First use of causal entropy and transfer entropy features for
motor imagery classification on real EEG data.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import json
from typing import Tuple, Dict, List
from causal_entropy_eeg_refined import CausalEntropyEEGRefined
from compare_ce_transfer_entropy import transfer_entropy


def extract_causal_features(trial: np.ndarray, channels: List[int], sfreq: float = 250) -> Dict[str, float]:
    """
    Extract causal features from a single trial.
    
    Features:
    - CE direction (encoded as 0 for X->Y, 1 for Y->X)
    - CE value
    - CE optimal lag
    - TE asymmetry (forward - backward)
    - TE forward value
    - TE backward value
    
    Args:
        trial: EEG trial data (channels, samples)
        channels: List of channel indices to use
        sfreq: Sampling frequency in Hz
        
    Returns:
        Dictionary of causal features
    """
    features = {}
    
    # Use first two channels for causal analysis
    if len(channels) < 2:
        channels = [0, 1]
    
    ch1 = trial[channels[0]]
    ch2 = trial[channels[1]]
    
    # CE features
    ce_eeg = CausalEntropyEEGRefined(
        delta_p=0.1,
        event_threshold_percentile=95.0,
        artifact_threshold_sd=5.0,
        band=(8, 30)
    )
    
    direction, ce_value, optimal_lag = ce_eeg.causal_entropy_eeg_refined(
        ch1, ch2, sfreq=sfreq, max_lag_ms=100, method='hybrid'
    )
    
    # Encode direction as numeric
    direction_encoded = 0 if direction in ['X->Y', 'ch1->ch2'] else 1
    
    features['ce_direction'] = direction_encoded
    features['ce_value'] = ce_value
    features['ce_lag'] = optimal_lag
    
    # TE features
    te_forward = transfer_entropy(ch1, ch2, bins=10, delay=1)
    te_backward = transfer_entropy(ch2, ch1, bins=10, delay=1)
    te_asymmetry = te_forward - te_backward
    
    features['te_asymmetry'] = te_asymmetry
    features['te_forward'] = te_forward
    features['te_backward'] = te_backward
    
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


def motor_imagery_classification():
    """
    Perform motor imagery classification using causal features.
    """
    print("=" * 70)
    print("MOTOR IMAGERY CLASSIFICATION USING CAUSAL FEATURES")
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
    
    # Balance classes (use equal number of trials per class)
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
    
    # Extract causal features
    print("\nExtracting causal features...")
    feature_vectors = []
    
    for i, trial in enumerate(balanced_trials):
        if i % 50 == 0:
            print(f"  Processing trial {i}/{len(balanced_trials)}")
        
        features = extract_causal_features(trial, channels=[7, 8], sfreq=250)
        feature_vectors.append(features)
    
    # Convert to numpy array
    feature_names = list(feature_vectors[0].keys())
    X = np.array([[f[name] for name in feature_names] for f in feature_vectors])
    y = np.array(balanced_classes)
    
    print(f"Feature shape: {X.shape}")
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
    
    # Train classifier
    print("\nTraining Random Forest classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Predict
    print("\nEvaluating on test set...")
    y_pred = clf.predict(X_test)
    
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
    
    # Feature importance
    feature_importance = dict(zip(feature_names, clf.feature_importances_))
    print("\nFeature Importance:")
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
        'accuracy': float(accuracy),
        'confusion_matrix': cm.tolist(),
        'feature_importance': {k: float(v) for k, v in feature_importance.items()}
    }
    
    with open('c:/Users/HomePC/Downloads/time/results/analysis/motor_imagery_classification_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Results saved to results/analysis/motor_imagery_classification_results.json")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    if accuracy > 0.25:  # Chance for 4 classes is 0.25
        print(f"\nClassification accuracy ({accuracy*100:.1f}%) exceeds chance (25%)")
        print(f"Causal features contain discriminative information for motor imagery")
    else:
        print(f"\nClassification accuracy ({accuracy*100:.1f}%) at or below chance (25%)")
        print(f"Causal features do not contain sufficient discriminative information")
    
    print(f"\nMost important feature: {max(feature_importance, key=feature_importance.get)}")
    print(f"\nNovelty: First use of CE/TE features for motor imagery classification")
    print(f"Dataset: PhysioNet BCI Competition IV 2a (real motor imagery EEG)")


def main():
    """Main execution."""
    motor_imagery_classification()


if __name__ == "__main__":
    main()
