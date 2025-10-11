#!/usr/bin/env python3
"""
Run RG-PSO alpha sweep without pandas dependency.
Outputs simple CSV that can be processed later.
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from swarmethics.algos.rg_pso import rg_pso_step
from swarmethics.hierarchy import generate_hierarchy
from swarmethics.metrics import metrics


def run_single_alpha(args):
    """Run single RG-PSO experiment with specific alpha."""
    alpha, seed, scale, iterations = args

    scales = {
        'S': {'C': 2, 'U': 2, 'D': 4},
        'M': {'C': 3, 'U': 2, 'D': 6},
        'L': {'C': 4, 'U': 3, 'D': 6},
    }
    s = scales[scale]

    np.random.seed(seed + 2000)  # Evaluation seeds: 2000-2029

    h = generate_hierarchy(
        C=s['C'],
        U=s['U'],
        D=s['D'],
        dims=5,
        graph_density=0.8,
        graph_noise=0.05,
        seed=seed + 2000
    )

    pso_cfg = {
        'omega': 0.6,
        'c1': 1.5,
        'c2': 1.5,
        'lr': 1.0,
    }

    rg_pso_overrides = {
        'hetero': True,
        'drift_rate': 0.01,
    }

    # Run optimization
    for t in range(iterations):
        rg_pso_step(h, pso_cfg, alpha=alpha, overrides=rg_pso_overrides)

    # Compute final metrics
    final_metrics = metrics(h)

    return (
        alpha,
        seed,
        scale,
        final_metrics['mean_fitness'],
        final_metrics['std_fitness'],
        final_metrics['equity_gini'],
        final_metrics['equity_theil'],
        final_metrics['equity_variance'],
    )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=str, default='L', choices=['S', 'M', 'L'])
    ap.add_argument('--n-seeds', type=int, default=30)
    ap.add_argument('--iterations', type=int, default=150)
    ap.add_argument('--out', type=str, default='results/alpha_sweep')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Alpha values: 0.00, 0.05, 0.10, ..., 0.60 (13 points)
    alpha_values = np.linspace(0.0, 0.6, 13)

    print("🔬 Running Alpha Sweep Experiments")
    print(f"   Alphas: {len(alpha_values)} points (0.00 to 0.60)")
    print(f"   Seeds: {args.n_seeds} per alpha")
    print(f"   Total: {len(alpha_values) * args.n_seeds} experiments")
    print(f"   Workers: {args.workers} parallel processes")
    print(f"   Estimated time: {(len(alpha_values) * args.n_seeds) // args.workers // 10} minutes\n")

    # Create job list
    jobs = []
    for alpha in alpha_values:
        for seed in range(args.n_seeds):
            jobs.append((alpha, seed, args.scale, args.iterations))

    # Run experiments in parallel
    print("Running experiments...")
    with Pool(processes=args.workers) as pool:
        results = []
        for i, result in enumerate(pool.imap_unordered(run_single_alpha, jobs), 1):
            results.append(result)
            if i % 20 == 0:
                progress = (i / len(jobs)) * 100
                print(f"  Progress: {i}/{len(jobs)} ({progress:.1f}%)")

    # Save results to CSV
    output_file = Path(args.out) / f'alpha_sweep_{args.scale}_{args.n_seeds}seeds.csv'
    with open(output_file, 'w') as f:
        f.write("alpha,seed,scale,mean_fitness,std_fitness,gini,theil,variance\n")
        for r in results:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]},{r[7]}\n")

    print("\n✓ Alpha sweep complete!")
    print(f"  Results saved to: {output_file}")
    print(f"  Total experiments: {len(results)}")

    # Compute summary statistics
    print("\n📊 Summary by alpha:")
    alpha_stats = {}
    for r in results:
        alpha = r[0]
        if alpha not in alpha_stats:
            alpha_stats[alpha] = {'fitness': [], 'gini': []}
        alpha_stats[alpha]['fitness'].append(r[3])
        alpha_stats[alpha]['gini'].append(r[5])

    for alpha in sorted(alpha_stats.keys()):
        stats = alpha_stats[alpha]
        mean_fit = np.mean(stats['fitness'])
        std_fit = np.std(stats['fitness'])
        mean_gini = np.mean(stats['gini'])
        std_gini = np.std(stats['gini'])
        print(f"  α={alpha:.2f}: fitness={mean_fit:.4f}±{std_fit:.4f}, Gini={mean_gini:.4f}±{std_gini:.4f}")

    # Identify key points
    print("\n🎯 Key alpha points (for paper):")
    for alpha in [0.0, 0.35, 0.6]:
        if alpha in alpha_stats:
            stats = alpha_stats[alpha]
            mean_fit = np.mean(stats['fitness'])
            std_fit = np.std(stats['fitness'])
            mean_gini = np.mean(stats['gini'])
            std_gini = np.std(stats['gini'])
            print(f"  α={alpha:.2f}: fitness={mean_fit:.3f}±{std_fit:.3f}, Gini={mean_gini:.3f}±{std_gini:.3f}")


if __name__ == '__main__':
    main()
