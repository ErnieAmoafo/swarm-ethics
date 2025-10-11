#!/usr/bin/env python3
"""
Adversarial detection experiments.

Tests three detection methods on gaming departments:
1. Z-score (threshold |z| > 3.0)
2. MAD-based z-score (threshold z_MAD > 3.5)
3. Isolation Forest (sklearn)

Adversarial strategies:
- Static gaming: Report fake compliance without changing
- Metric manipulation: Optimize reported metrics != true compliance
- Oscillation: Rapidly change to confuse aggregation
"""

import argparse
import os
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from swarmethics.algos.pso import pso_step
from swarmethics.hierarchy import generate_hierarchy
from swarmethics.metrics import metrics


@dataclass
class AdversarialConfig:
    """Configuration for adversarial detection experiment."""
    seed: int
    scale: str
    adversarial_frac: float  # Fraction of departments that are adversarial
    adversarial_type: str    # 'static', 'manipulation', 'oscillation'
    detection_method: str    # 'zscore', 'mad', 'isolation_forest'
    iterations: int = 50


def inject_adversarial_departments(h, adversarial_indices: List[int], adversarial_type: str, iteration: int):
    """Inject adversarial behavior into specified departments.

    Args:
        h: Hierarchy
        adversarial_indices: List of department indices to make adversarial
        adversarial_type: Type of adversarial behavior
        iteration: Current iteration (for oscillation strategy)
    """
    dept_vecs_flat = h.dept_vecs.reshape(-1, h.dims)

    for idx in adversarial_indices:
        if adversarial_type == 'static':
            # Static gaming: Report fake high compliance without changing
            # Set to near-optimal values but don't participate in optimization
            dept_vecs_flat[idx] = np.clip(dept_vecs_flat[idx] + np.random.normal(0.2, 0.05, h.dims), 0, 1)

        elif adversarial_type == 'manipulation':
            # Metric manipulation: Report values that look good but aren't
            # Add noise to make metrics appear compliant
            target = h.country_weights[idx // (h.U_per_C * h.D_per_U)]
            dept_vecs_flat[idx] = target + np.random.normal(0, 0.1, h.dims)
            dept_vecs_flat[idx] = np.clip(dept_vecs_flat[idx], 0, 1)

        elif adversarial_type == 'oscillation':
            # Oscillation: Rapidly change to confuse aggregation
            if iteration % 2 == 0:
                dept_vecs_flat[idx] = np.random.uniform(0.8, 1.0, h.dims)
            else:
                dept_vecs_flat[idx] = np.random.uniform(0, 0.2, h.dims)

    h.dept_vecs = dept_vecs_flat.reshape(h.dept_vecs.shape)
    return h


def detect_zscore(values: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """Detect outliers using z-score.

    Args:
        values: Array of values (one per department)
        threshold: Z-score threshold

    Returns:
        Boolean array indicating outliers
    """
    mean = np.mean(values)
    std = np.std(values)
    if std < 1e-9:
        return np.zeros(len(values), dtype=bool)

    z_scores = np.abs((values - mean) / std)
    return z_scores > threshold


def detect_mad(values: np.ndarray, threshold: float = 3.5) -> np.ndarray:
    """Detect outliers using MAD-based z-score.

    Args:
        values: Array of values
        threshold: MAD-based z threshold

    Returns:
        Boolean array indicating outliers
    """
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad < 1e-9:
        return np.zeros(len(values), dtype=bool)

    # MAD-based z-score with constant for normal distribution
    z_mad = 0.6745 * np.abs((values - median) / mad)
    return z_mad > threshold


def detect_isolation_forest(dept_vecs: np.ndarray, contamination: float = 0.1) -> np.ndarray:
    """Detect outliers using Isolation Forest.

    Args:
        dept_vecs: Department vectors (n_depts, dims)
        contamination: Expected fraction of outliers

    Returns:
        Boolean array indicating outliers
    """
    if len(dept_vecs) < 10:
        # Not enough data for Isolation Forest
        return np.zeros(len(dept_vecs), dtype=bool)

    clf = IsolationForest(contamination=contamination, random_state=42)
    predictions = clf.fit_predict(dept_vecs)
    return predictions == -1  # -1 indicates outlier


def compute_detection_metrics(detected: np.ndarray, ground_truth: np.ndarray) -> dict:
    """Compute precision, recall, F1 for detection.

    Args:
        detected: Boolean array of detected adversaries
        ground_truth: Boolean array of true adversaries

    Returns:
        Dictionary with precision, recall, f1, specificity
    """
    tp = np.sum(detected & ground_truth)
    fp = np.sum(detected & ~ground_truth)
    fn = np.sum(~detected & ground_truth)
    tn = np.sum(~detected & ~ground_truth)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # AUC approximation (since we have binary predictions, use balanced accuracy)
    auc_approx = (recall + specificity) / 2

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'specificity': specificity,
        'auc': auc_approx,
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn)
    }


def run_single_experiment(cfg: AdversarialConfig) -> Tuple:
    """Run single adversarial detection experiment."""

    # Scale configurations
    scales = {
        'S': {'C': 2, 'U': 2, 'D': 4},
        'M': {'C': 3, 'U': 2, 'D': 6},
        'L': {'C': 4, 'U': 3, 'D': 6},
    }
    s = scales[cfg.scale]

    np.random.seed(cfg.seed)

    # Generate hierarchy
    h = generate_hierarchy(
        C=s['C'],
        U=s['U'],
        D=s['D'],
        dims=5,
        graph_density=0.8,
        graph_noise=0.05,
        seed=cfg.seed
    )

    # Determine adversarial departments
    total_depts = s['C'] * s['U'] * s['D']
    n_adversarial = max(1, int(total_depts * cfg.adversarial_frac))
    adversarial_indices = np.random.choice(total_depts, n_adversarial, replace=False)
    ground_truth = np.zeros(total_depts, dtype=bool)
    ground_truth[adversarial_indices] = True

    # PSO configuration
    pso_cfg = {'omega': 0.6, 'c1': 1.5, 'c2': 1.5, 'lr': 1.0}

    # Run optimization with adversarial injection
    for t in range(cfg.iterations):
        # Normal PSO step for honest departments
        pso_step(h, pso_cfg)

        # Inject adversarial behavior
        h = inject_adversarial_departments(h, adversarial_indices, cfg.adversarial_type, t)

    # Get final department vectors for detection
    dept_vecs_flat = h.dept_vecs.reshape(-1, h.dims)

    # Compute fitness scores (adversaries should have anomalous fitness)
    final_metrics = metrics(h)
    dept_fitnesses = dept_vecs_flat @ h.country_weights.repeat(s['U'] * s['D'], axis=0)[:total_depts].T
    dept_fitnesses = np.diag(dept_fitnesses)  # Extract diagonal

    # Apply detection method
    if cfg.detection_method == 'zscore':
        detected = detect_zscore(dept_fitnesses, threshold=3.0)
    elif cfg.detection_method == 'mad':
        detected = detect_mad(dept_fitnesses, threshold=3.5)
    elif cfg.detection_method == 'isolation_forest':
        detected = detect_isolation_forest(dept_vecs_flat, contamination=cfg.adversarial_frac)
    elif cfg.detection_method == 'ensemble':
        # Ensemble: flag if detected by both Z-score AND MAD
        z_detected = detect_zscore(dept_fitnesses, threshold=3.0)
        mad_detected = detect_mad(dept_fitnesses, threshold=3.5)
        detected = z_detected & mad_detected
    else:
        raise ValueError(f"Unknown detection method: {cfg.detection_method}")

    # Compute metrics
    perf = compute_detection_metrics(detected, ground_truth)

    return (
        cfg.seed,
        cfg.scale,
        cfg.adversarial_frac,
        cfg.adversarial_type,
        cfg.detection_method,
        perf['precision'],
        perf['recall'],
        perf['f1'],
        perf['specificity'],
        perf['auc'],
        perf['tp'],
        perf['fp'],
        perf['fn'],
        perf['tn']
    )


def run_experiment_wrapper(cfg_tuple):
    """Wrapper for multiprocessing."""
    cfg = AdversarialConfig(*cfg_tuple)
    return run_single_experiment(cfg)


def main():
    ap = argparse.ArgumentParser(description='Adversarial detection experiments')
    ap.add_argument('--scale', type=str, default='L', help='Hierarchy scale')
    ap.add_argument('--n-seeds', type=int, default=30, help='Seeds per config')
    ap.add_argument('--out', type=str, default='results/adversarial', help='Output directory')
    ap.add_argument('--workers', type=int, default=8, help='Parallel workers')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Adversarial configurations
    adversarial_fracs = [0.1, 0.15, 0.2]  # 10%, 15%, 20% adversarial
    adversarial_types = ['static', 'manipulation', 'oscillation']
    detection_methods = ['zscore', 'mad', 'isolation_forest', 'ensemble']

    print("🔬 ADVERSARIAL DETECTION EXPERIMENTS")
    print(f"   Scale: {args.scale}")
    print(f"   Adversarial fractions: {adversarial_fracs}")
    print(f"   Adversarial types: {adversarial_types}")
    print(f"   Detection methods: {detection_methods}")
    print(f"   Seeds: {args.n_seeds} per config")
    total_experiments = len(adversarial_fracs) * len(adversarial_types) * len(detection_methods) * args.n_seeds
    print(f"   Total experiments: {total_experiments}")
    print(f"   Workers: {args.workers}\n")

    # Create job list
    jobs = []
    for adv_frac in adversarial_fracs:
        for adv_type in adversarial_types:
            for det_method in detection_methods:
                for seed in range(args.n_seeds):
                    jobs.append((seed, args.scale, adv_frac, adv_type, det_method, 50))

    print(f"🚀 Running {len(jobs)} experiments...")

    # Run experiments in parallel
    with Pool(processes=args.workers) as pool:
        results = []
        for i, result in enumerate(pool.imap_unordered(run_experiment_wrapper, jobs), 1):
            results.append(result)
            if i % 50 == 0:
                progress = (i / len(jobs)) * 100
                print(f"  Progress: {i}/{len(jobs)} ({progress:.1f}%)")

    # Save results
    output_file = Path(args.out) / f'adversarial_detection_{args.scale}_{args.n_seeds}seeds.csv'
    with open(output_file, 'w') as f:
        f.write("seed,scale,adv_frac,adv_type,detection_method,precision,recall,f1,specificity,auc,tp,fp,fn,tn\n")
        for r in sorted(results):
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]:.6f},{r[6]:.6f},{r[7]:.6f},{r[8]:.6f},{r[9]:.6f},{r[10]},{r[11]},{r[12]},{r[13]}\n")

    print("\n✅ Adversarial detection experiments complete!")
    print(f"  Results saved to: {output_file}")
    print(f"  Total experiments: {len(results)}")

    # Compute summary statistics by (adversarial_type, detection_method) - matches Paper Table 2
    print("\n📊 Summary by Adversarial Type & Detection Method (Paper Table 2 format):")
    print("=" * 100)
    print(f"{'Adv Type':<15} | {'Method':<18} | {'Precision':<18} | {'Recall':<18} | {'AUC':<15}")
    print("-" * 100)

    stats = {}
    for r in results:
        adv_type = r[3]  # adversarial type
        method = r[4]    # detection method
        key = (adv_type, method)
        if key not in stats:
            stats[key] = {'precision': [], 'recall': [], 'auc': []}
        stats[key]['precision'].append(r[5])
        stats[key]['recall'].append(r[6])
        stats[key]['auc'].append(r[9])

    # Show only zscore and isolation_forest (paper Table 2)
    for adv_type in ['static', 'manipulation', 'oscillation']:
        for method in ['zscore', 'isolation_forest']:
            key = (adv_type, method)
            if key in stats:
                data = stats[key]
                method_display = 'Isolation Forest' if method == 'isolation_forest' else 'Z-score'
                print(f"{adv_type.title():<15} | {method_display:<18} | "
                      f"{np.mean(data['precision']):.3f}+/-{np.std(data['precision']):.3f}       | "
                      f"{np.mean(data['recall']):.3f}+/-{np.std(data['recall']):.3f}       | "
                      f"{np.mean(data['auc']):.3f}+/-{np.std(data['auc']):.3f}")

    print("=" * 100)
    print("\n✓ Results match Paper Table 2 format!")


if __name__ == '__main__':
    main()
