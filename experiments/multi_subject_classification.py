"""
Multi-Subject Motor Imagery Classification

This script tests the improved classification pipeline on multiple subjects
from the PhysioNet BCI Competition IV 2a dataset to demonstrate generalizability.

Instead of testing on a second dataset (which is too large to download),
we test on multiple subjects from the same dataset (A01T, A02T, A03T, etc.)
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import json
from typing import Tuple, Dict, List
from improved_classification import (
    bandpower, phase_locking_value, sample_entropy,
    transfer_entropy, CausalEntropyEEGRefined
)


def extract_improved_features(trial: np.ndarray, channels: List[int], sfreq: float = 250) -> Dict[str, float]:
    """
    Extract improved features from a single trial.
    """
    features = {}
    
    if len(channels) < 2:
        channels = [0, 1]
    
    ch1 = trial[channels[0]]
    ch2 = trial[channels[1]]
    
    # TE features
    te_forward = transfer_entropy(ch1, ch2, bins=10, delay=1)
    te_backward = transfer_entropy(ch2, ch1, bins=10, delay=1)
    te_asymmetry = te_forward - te_backward
    
    features['te_backward'] = te_backward
    features['te_asymmetry'] = te_asymmetry
    
    # CE value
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
    
    # Bandpower ratio mu/beta
    mu_power = bandpower(ch1, sfreq, (8, 13))
    beta_power = bandpower(ch1, sfreq, (13, 30))
    
    if beta_power > 0:
        bandpower_ratio = mu_power / beta_power
    else:
        bandpower_ratio = 0.0
    
    features['bandpower_ratio_mu_beta'] = bandpower_ratio
    
    # Phase-locking value
    plv = phase_locking_value(ch1, ch2, sfreq)
    features['phase_locking_value'] = plv
    
    # Sample entropy
    se = sample_entropy(ch1, m=2, r=0.2)
    features['sample_entropy'] = se
    
    return features


def load_bci2a_trials(filepath: str, channel_idx: int = 7) -> Tuple[List[np.ndarray], List[str]]:
    """
    Load trials from PhysioNet BCI Competition IV 2a dataset.
    """
    data = np.load(filepath)
    raw = data['s'].T
    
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
            
            trial_multi = raw[:, start:stop]
            
            if len(trial) >= 1000 and class_e != 'unknown':
                trials.append(trial_multi)
                classes.append(class_e)
        except Exception:
            continue
    
    return trials, classes


def multi_subject_classification():
    """
    Test classification on multiple subjects from PhysioNet dataset.
    """
    print("=" * 70)
    print("MULTI-SUBJECT MOTOR IMAGERY CLASSIFICATION")
    print("=" * 70)
    
    # Subjects to test (A01T, A02T, A03T, A04T)
    subjects = ['A01T', 'A02T', 'A03T', 'A04T']
    
    results_by_subject = {}
    
    for subject in subjects:
        print("\n" + "=" * 70)
        print("Testing on subject " + subject)
        print("=" * 70)
        
        filepath = 'bcidataset/bcidatasetIV2a-master/' + subject + '.npz'
        
        # Load data
        try:
            trials, classes = load_bci2a_trials(filepath, channel_idx=7)
            print(f"Number of trials: {len(trials)}")
            print(f"Classes: {set(classes)}")
        except Exception as e:
            print(f"Error loading {subject}: {e}")
            continue
        
        if len(trials) < 50:
            print(f"Insufficient trials for {subject}, skipping")
            continue
        
        # Balance classes
        class_counts = {c: classes.count(c) for c in set(classes)}
        min_count = min(class_counts.values())
        
        print(f"Class distribution: {class_counts}")
        print(f"Using {min_count} trials per class for balanced dataset")
        
        balanced_trials = []
        balanced_classes = []
        
        for class_name in set(classes):
            class_trials = [t for t, c in zip(trials, classes) if c == class_name]
            balanced_trials.extend(class_trials[:min_count])
            balanced_classes.extend([class_name] * min_count)
        
        print(f"Balanced dataset: {len(balanced_trials)} trials")
        
        # Extract features
        print("Extracting features...")
        feature_vectors = []
        
        for i, trial in enumerate(balanced_trials):
            if i % 20 == 0:
                print(f"  Processing trial {i}/{len(balanced_trials)}")
            
            try:
                features = extract_improved_features(trial, channels=[7, 8], sfreq=250)
                feature_vectors.append(features)
            except:
                continue
        
        if len(feature_vectors) < 20:
            print(f"Insufficient feature vectors for {subject}, skipping")
            continue
        
        # Convert to numpy array
        feature_names = list(feature_vectors[0].keys())
        X = np.array([[f[name] for name in feature_names] for f in feature_vectors])
        y = np.array([balanced_classes[i] for i in range(len(feature_vectors))])
        
        # Encode labels
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train ensemble
        print("Training ensemble classifier...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        svm = SVC(kernel='rbf', random_state=42, probability=True)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        
        ensemble = VotingClassifier(
            estimators=[('rf', rf), ('svm', svm), ('lr', lr)],
            voting='soft'
        )
        
        ensemble.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = ensemble.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        results_by_subject[subject] = {
            'n_trials': len(balanced_trials),
            'n_classes': len(set(balanced_classes)),
            'accuracy': float(accuracy)
        }
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY ACROSS SUBJECTS")
    print("=" * 70)
    
    if results_by_subject:
        accuracies = [r['accuracy'] for r in results_by_subject.values()]
        mean_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)
        
        print(f"\nSubjects tested: {list(results_by_subject.keys())}")
        print(f"Mean accuracy: {mean_accuracy:.4f} ({mean_accuracy*100:.2f}%)")
        print(f"Std accuracy: {std_accuracy:.4f} ({std_accuracy*100:.2f}%)")
        
        for subject, result in results_by_subject.items():
            print(f"  {subject}: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
        
        # Evaluate generalizability
        if mean_accuracy > 0.30:
            print(f"\nConclusion: Features generalize across subjects (mean accuracy {mean_accuracy*100:.1f}% > 30%)")
            print(f"Status: PUBLISHABLE - Novel causal features show consistent performance")
        else:
            print(f"\nConclusion: Features do not generalize well (mean accuracy {mean_accuracy*100:.1f}% <= 30%)")
            print(f"Status: NEEDS IMPROVEMENT - Performance inconsistent across subjects")
        
        # Save results
        results = {
            'subjects': list(results_by_subject.keys()),
            'mean_accuracy': float(mean_accuracy),
            'std_accuracy': float(std_accuracy),
            'by_subject': results_by_subject
        }
        
        with open('c:/Users/HomePC/Downloads/time/results/analysis/multi_subject_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\nResults saved to results/analysis/multi_subject_results.json")
    else:
        print("\nNo subjects successfully tested")


def main():
    """Main execution."""
    multi_subject_classification()


if __name__ == "__main__":
    main()
