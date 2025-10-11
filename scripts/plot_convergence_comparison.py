#!/usr/bin/env python3
"""
Generate convergence comparison plot from L-scale experimental data.
Shows PSO and NSGA-II convergence trajectories averaged across 30 seeds.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def load_convergence_histories(histories_dir, algo, scale='L', seeds=None):
    """Load all history files for a given algorithm and compute mean trajectory."""
    if seeds is None:
        seeds = range(100, 130)  # Default 30 seeds

    all_trajectories = []
    for seed in seeds:
        # Find matching history file
        pattern = f"history_{algo}_{scale}_seed{seed}_*.csv"
        matches = list(Path(histories_dir).glob(pattern))
        if not matches:
            print(f"Warning: No history file found for {algo} seed {seed}")
            continue

        # Read CSV manually (no pandas)
        with open(matches[0], 'r') as f:
            header = f.readline().strip().split(',')
            iter_idx = header.index('iter')
            fitness_idx = header.index('mean_fitness')

            trajectory = []
            for line in f:
                parts = line.strip().split(',')
                iter_num = int(parts[iter_idx])
                fitness = float(parts[fitness_idx])
                trajectory.append((iter_num, fitness))

        all_trajectories.append(trajectory)

    if not all_trajectories:
        return None, None

    # Convert to arrays with NaN for variable-length trajectories
    max_len = max(len(t) for t in all_trajectories)
    iterations = np.arange(max_len)
    # Initialize with NaN instead of zeros to handle variable-length histories
    fitness_array = np.full((len(all_trajectories), max_len), np.nan)

    for i, traj in enumerate(all_trajectories):
        for iter_num, fitness in traj:
            if iter_num < max_len:
                fitness_array[i, iter_num] = fitness

    # Compute mean and bootstrap 95% CI (using nanmean to ignore NaN values)
    mean_fitness = np.nanmean(fitness_array, axis=0)

    # Bootstrap CI (using nanmean to handle NaN values)
    n_boot = 1000
    boot_means = []
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        boot_indices = rng.choice(len(all_trajectories), size=len(all_trajectories), replace=True)
        boot_sample = fitness_array[boot_indices, :]
        boot_means.append(np.nanmean(boot_sample, axis=0))

    boot_means = np.array(boot_means)
    ci_lower = np.percentile(boot_means, 2.5, axis=0)
    ci_upper = np.percentile(boot_means, 97.5, axis=0)

    return iterations, {
        'mean': mean_fitness,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'n_runs': len(all_trajectories)
    }


def plot_convergence_comparison(histories_dir, output_path, scale='L'):
    """Generate convergence comparison plot for PSO and NSGA-II."""

    # Load data for both algorithms
    print("Loading PSO convergence data...")
    pso_iters, pso_data = load_convergence_histories(histories_dir, 'pso', scale=scale)

    print("Loading NSGA-II convergence data...")
    nsga2_iters, nsga2_data = load_convergence_histories(histories_dir, 'nsga2', scale=scale)

    if pso_data is None and nsga2_data is None:
        print("ERROR: No data found for PSO or NSGA-II")
        sys.exit(1)

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot PSO
    if pso_data:
        ax.plot(pso_iters, pso_data['mean'], 'o-', color='#2E86AB',
                linewidth=2, markersize=4, label=f'PSO (n={pso_data["n_runs"]})')
        ax.fill_between(pso_iters, pso_data['ci_lower'], pso_data['ci_upper'],
                        color='#2E86AB', alpha=0.2, label='PSO 95% CI')

    # Plot NSGA-II
    if nsga2_data:
        ax.plot(nsga2_iters, nsga2_data['mean'], 's-', color='#F18F01',
                linewidth=2, markersize=4, label=f'NSGA-II (n={nsga2_data["n_runs"]})')
        ax.fill_between(nsga2_iters, nsga2_data['ci_lower'], nsga2_data['ci_upper'],
                        color='#F18F01', alpha=0.2, label='NSGA-II 95% CI')

    # Formatting
    ax.set_xlabel('Iteration', fontsize=13)
    ax.set_ylabel('Mean Fitness', fontsize=13)
    # Infer scale from histories_dir path
    scale = str(histories_dir).split('_')[0].split('/')[-1]
    ax.set_title(f'Convergence Comparison: PSO vs NSGA-II (Synthetic {scale}-scale, 30 seeds)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)

    # Add info box with convergence stats (computed from actual data)
    if pso_data and nsga2_data:
        # Calculate convergence iteration (when fitness reaches 95% of final value)
        def find_convergence_iter(mean_fitness, threshold_pct=0.95):
            final_val = mean_fitness[-1]
            threshold = threshold_pct * final_val
            for i, val in enumerate(mean_fitness):
                if val >= threshold:
                    return i
            return len(mean_fitness)

        pso_conv = find_convergence_iter(pso_data['mean'])
        nsga2_conv = find_convergence_iter(nsga2_data['mean'])
        info_text = f"PSO: converges in ~{pso_conv} iterations\nNSGA-II: converges in ~{nsga2_conv} iterations"
        ax.text(0.98, 0.02, info_text,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment='bottom',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Convergence comparison plot saved to: {output_path}")

    # Print statistics
    if pso_data:
        print("\nPSO convergence (30 seeds):")
        print(f"  Final fitness: {pso_data['mean'][-1]:.6f}")
        print(f"  95% CI at final: [{pso_data['ci_lower'][-1]:.6f}, {pso_data['ci_upper'][-1]:.6f}]")

    if nsga2_data:
        print("\nNSGA-II convergence (30 seeds):")
        print(f"  Final fitness: {nsga2_data['mean'][-1]:.6f}")
        print(f"  95% CI at final: [{nsga2_data['ci_lower'][-1]:.6f}, {nsga2_data['ci_upper'][-1]:.6f}]")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--scale', type=str, default='S', help='Scale to use (S, M, or L)')
    args = parser.parse_args()

    histories_dir = Path(f'results/{args.scale}_30seeds_full/histories')
    if not histories_dir.exists():
        print(f"ERROR: {histories_dir} not found!")
        print("Run experimental sweep first")
        sys.exit(1)

    output_path = Path(f'docs/figures/convergence_comparison_{args.scale}.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_convergence_comparison(histories_dir, output_path, scale=args.scale)

    print(f"\n✓ Convergence comparison plot ({args.scale}-scale) generated successfully!")


if __name__ == '__main__':
    main()
