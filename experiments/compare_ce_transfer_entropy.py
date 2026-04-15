"""
Compare Causal Entropy to Transfer Entropy Baseline

This script compares the Causal Entropy (CE) estimator to Transfer Entropy (TE)
as a baseline for causal inference on neural data.

Transfer Entropy is a well-established method for detecting directed information
transfer between time series. This comparison will document the tradeoffs between
CE and TE in terms of accuracy, computation, and robustness.

Note: This uses a simple TE implementation. For production use, consider idtxl package.
"""

import numpy as np
from scipy.stats import entropy
from typing import Tuple
import json


def transfer_entropy(source: np.ndarray, target: np.ndarray, 
                     bins: int = 10, delay: int = 1) -> float:
    """
    Compute transfer entropy from source to target.
    
    TE(target -> source) = H(target_future | target_past) - H(target_future | target_past, source_past)
    
    Args:
        source: Source time series
        target: Target time series
        bins: Number of bins for discretization
        delay: Time delay for TE calculation
        
    Returns:
        Transfer entropy value
    """
    n = len(source)
    
    if n < delay + 2:
        return 0.0
    
    # Discretize signals (ensure indices are in range [0, bins-1])
    source_discrete = np.digitize(source, np.linspace(np.min(source), np.max(source), bins)) - 1
    target_discrete = np.digitize(target, np.linspace(np.min(target), np.max(target), bins)) - 1
    source_discrete = np.clip(source_discrete, 0, bins - 1)
    target_discrete = np.clip(target_discrete, 0, bins - 1)
    
    # Compute conditional entropies
    # H(target_future | target_past)
    target_future = target_discrete[delay+1:]
    target_past = target_discrete[:-delay-1]
    
    # Joint distribution of (target_future, target_past)
    joint_future_past = np.histogram2d(target_future, target_past, bins=bins)[0]
    joint_future_past = joint_future_past / np.sum(joint_future_past)
    
    # Marginal distribution of target_past
    marginal_past = np.sum(joint_future_past, axis=0)
    
    # Conditional entropy H(target_future | target_past)
    cond_entropy_past = 0.0
    for i in range(bins):
        for j in range(bins):
            if joint_future_past[i, j] > 0 and marginal_past[j] > 0:
                cond_entropy_past -= joint_future_past[i, j] * np.log(joint_future_past[i, j] / marginal_past[j])
    
    # H(target_future | target_past, source_past)
    source_past = source_discrete[:-delay-1]
    
    # Joint distribution of (target_future, target_past, source_past)
    joint_three = np.zeros((bins, bins, bins))
    for i in range(len(target_future)):
        joint_three[target_future[i], target_past[i], source_past[i]] += 1
    joint_three = joint_three / np.sum(joint_three)
    
    # Marginal distribution of (target_past, source_past)
    marginal_two = np.sum(joint_three, axis=0)
    
    # Conditional entropy H(target_future | target_past, source_past)
    cond_entropy_both = 0.0
    for i in range(bins):
        for j in range(bins):
            for k in range(bins):
                if joint_three[i, j, k] > 0 and marginal_two[j, k] > 0:
                    cond_entropy_both -= joint_three[i, j, k] * np.log(joint_three[i, j, k] / marginal_two[j, k])
    
    # Transfer entropy
    te = cond_entropy_past - cond_entropy_both
    
    return te


def compare_ce_te_on_bci2a():
    """
    Compare CE and TE on PhysioNet BCI Competition IV 2a data.
    """
    print("=" * 70)
    print("COMPARING CAUSAL ENTROPY vs TRANSFER ENTROPY")
    print("=" * 70)
    
    # Load data
    filepath = 'bcidataset/bcidatasetIV2a-master/A01T.npz'
    
    print(f"\nLoading data from {filepath}...")
    try:
        data = np.load(filepath)
        raw = data['s'].T  # (channels, samples)
        print(f"Raw data shape: {raw.shape}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Extract trials from C3 channel (index 7)
    print("\nExtracting trials from C3 channel...")
    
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
            trial = raw[7, start:stop]  # Channel 7 = C3
            
            if len(trial) >= 1000:
                trials.append(trial)
                classes.append(class_e)
        except:
            continue
    
    print(f"Number of trials extracted: {len(trials)}")
    
    if len(trials) == 0:
        print("No trials extracted. Exiting.")
        return
    
    # Use first 10 trials for comparison
    n_trials = min(10, len(trials))
    
    print(f"\nComparing CE and TE on {n_trials} trials")
    
    # Import CE estimator
    from causal_entropy_eeg_refined import CausalEntropyEEGRefined
    
    ce_eeg = CausalEntropyEEGRefined(
        delta_p=0.1,
        event_threshold_percentile=95.0,
        artifact_threshold_sd=5.0,
        band=(8, 30)
    )
    
    ce_directions = []
    ce_lags = []
    ce_values = []
    
    te_values = []
    
    for i in range(n_trials):
        trial = trials[i]
        trial_class = classes[i]
        
        # Create synthetic second channel with known causal structure
        np.random.seed(42 + i)
        trial_ch2 = np.random.randn(len(trial)) * 5
        
        # Add causal influence from trial to trial_ch2 with 20ms lag
        lag_samples = int(0.02 * 250)  # 20ms at 250Hz
        causal_strength = 0.3
        for t in range(lag_samples, len(trial)):
            trial_ch2[t] += causal_strength * trial[t - lag_samples]
        
        # Compute CE
        direction, ce_value, optimal_lag_ms = ce_eeg.causal_entropy_eeg_refined(
            trial, trial_ch2, sfreq=250, max_lag_ms=100, method='hybrid'
        )
        
        ce_directions.append(direction)
        ce_lags.append(optimal_lag_ms)
        ce_values.append(ce_value)
        
        # Compute TE (both directions)
        te_forward = transfer_entropy(trial, trial_ch2, bins=10, delay=1)
        te_backward = transfer_entropy(trial_ch2, trial, bins=10, delay=1)
        
        # TE asymmetry
        te_asymmetry = te_forward - te_backward
        te_values.append(te_asymmetry)
    
    # Evaluate results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    # CE evaluation
    direction_correct = sum(1 for d in ce_directions if d in ['X->Y', 'ch1->ch2']) / len(ce_directions)
    mean_lag_error = np.mean([abs(l - 20) for l in ce_lags])
    mean_ce_value = np.mean(ce_values)
    
    print(f"\nCausal Entropy:")
    print(f"  Direction accuracy: {direction_correct:.2%}")
    print(f"  Mean lag error: {mean_lag_error:.2f}ms (target: 20ms)")
    print(f"  Mean CE value: {mean_ce_value:.6f}")
    
    # TE evaluation
    mean_te = np.mean(te_values)
    te_positive = sum(1 for te in te_values if te > 0) / len(te_values)
    
    print(f"\nTransfer Entropy:")
    print(f"  Mean TE asymmetry: {mean_te:.6f}")
    print(f"  Fraction positive: {te_positive:.2%}")
    
    # Comparison
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    
    print(f"\nMethod Comparison:")
    print(f"  CE direction accuracy: {direction_correct:.2%}")
    print(f"  CE lag error: {mean_lag_error:.2f}ms")
    print(f"  TE positive rate: {te_positive:.2%}")
    
    # Tradeoffs
    print(f"\nTradeoffs:")
    print(f"  CE: Provides explicit lag estimation, but requires event detection")
    print(f"  TE: Provides asymmetry measure, but no explicit lag information")
    print(f"  CE: Computationally heavier due to event detection")
    print(f"  TE: Computationally simpler (histogram-based)")
    
    # Save results
    print("\n" + "=" * 70)
    print("Saving results...")
    print("=" * 70)
    
    results = {
        'dataset': 'PhysioNet BCI Competition IV 2a',
        'n_trials': n_trials,
        'causal_entropy': {
            'direction_accuracy': float(direction_correct),
            'mean_lag_error': float(mean_lag_error),
            'mean_ce_value': float(mean_ce_value)
        },
        'transfer_entropy': {
            'mean_asymmetry': float(mean_te),
            'positive_rate': float(te_positive)
        },
        'comparison': {
            'ce_provides_lag': True,
            'te_provides_lag': False,
            'ce_requires_event_detection': True,
            'te_requires_event_detection': False
        }
    }
    
    with open('c:/Users/HomePC/Downloads/time/results/analysis/ce_te_comparison.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Results saved to results/analysis/ce_te_comparison.json")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    if direction_correct > 0.5:
        print(f"\nCE: Correctly detected direction in {direction_correct:.0%} of trials")
    else:
        print(f"\nCE: Direction detection at chance level")
    
    if te_positive > 0.5:
        print(f"TE: Detected causal asymmetry in {te_positive:.0%} of trials")
    else:
        print(f"TE: Asymmetry detection at chance level")
    
    print(f"\nKey tradeoff: CE provides lag estimation (useful for stimulation timing)")
    print(f"TE provides asymmetry (useful for direction detection only)")
    print(f"\nBoth methods require refinement for robust real EEG analysis")


def main():
    """Main execution."""
    compare_ce_te_on_bci2a()


if __name__ == "__main__":
    main()
