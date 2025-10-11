#!/usr/bin/env python3
"""
Generate REAL Pareto frontier plot from alpha sweep experimental data.
Reads from results/alpha_sweep/alpha_sweep_L_30seeds.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def load_alpha_sweep_data(csv_path):
    """Load alpha sweep results from CSV."""
    data = {}
    with open(csv_path, 'r') as f:
        header = f.readline().strip().split(',')
        for line in f:
            parts = line.strip().split(',')
            alpha = float(parts[0])
            seed = int(parts[1])
            mean_fitness = float(parts[3])
            gini = float(parts[5])

            if alpha not in data:
                data[alpha] = {'fitness': [], 'gini': []}
            data[alpha]['fitness'].append(mean_fitness)
            data[alpha]['gini'].append(gini)

    return data


def compute_statistics(data):
    """Compute mean and std for each alpha."""
    alphas = sorted(data.keys())
    fitness_mean = []
    fitness_std = []
    gini_mean = []
    gini_std = []

    for alpha in alphas:
        fitness_mean.append(np.mean(data[alpha]['fitness']))
        fitness_std.append(np.std(data[alpha]['fitness']))
        gini_mean.append(np.mean(data[alpha]['gini']))
        gini_std.append(np.std(data[alpha]['gini']))

    return {
        'alphas': alphas,
        'fitness_mean': np.array(fitness_mean),
        'fitness_std': np.array(fitness_std),
        'gini_mean': np.array(gini_mean),
        'gini_std': np.array(gini_std),
    }


def plot_pareto_frontier(stats, output_path):
    """Generate Pareto frontier plot."""
    fig, ax = plt.subplots(figsize=(10, 6))

    alphas = stats['alphas']
    fitness_mean = stats['fitness_mean']
    fitness_std = stats['fitness_std']
    gini_mean = stats['gini_mean']
    gini_std = stats['gini_std']

    # Plot Pareto frontier with error bars
    ax.errorbar(
        gini_mean,
        fitness_mean,
        xerr=gini_std,
        yerr=fitness_std,
        fmt='o-',
        color='#2E86AB',
        linewidth=2,
        markersize=8,
        capsize=5,
        label='RG-PSO (α-sweep)',
        alpha=0.8
    )

    # Highlight key points
    key_alphas = [0.0, 0.35, 0.6]
    for target_alpha in key_alphas:
        idx = alphas.index(target_alpha)
        ax.plot(
            gini_mean[idx],
            fitness_mean[idx],
            'o',
            color='#A23B72',
            markersize=12,
            zorder=5
        )
        ax.annotate(
            f'α={target_alpha:.2f}',
            xy=(gini_mean[idx], fitness_mean[idx]),
            xytext=(10, 10 if target_alpha == 0.0 else -15),
            textcoords='offset points',
            fontsize=13,
            color='#A23B72',
            fontweight='bold'
        )

    # Labels and formatting
    ax.set_xlabel('Gini Coefficient (Lower = More Fair)', fontsize=15)
    ax.set_ylabel('Mean Fitness (Higher = Better)', fontsize=15)
    ax.set_title('Pareto Frontier: Performance vs Fairness (Synthetic Hierarchies, n=30 seeds)',
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=13, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', which='major', labelsize=12)

    # Add info box
    info_text = f"Total experiments: {len(alphas) * 30}\nα range: [{min(alphas):.2f}, {max(alphas):.2f}]\nSeeds per α: 30"
    ax.text(
        0.98, 0.02, info_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment='bottom',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Pareto frontier plot saved to: {output_path}")

    # Print key statistics
    print("\n📊 Key alpha points (real experimental data):")
    for target_alpha in key_alphas:
        idx = alphas.index(target_alpha)
        print(f"  α={target_alpha:.2f}: fitness={fitness_mean[idx]:.4f}±{fitness_std[idx]:.4f}, "
              f"Gini={gini_mean[idx]:.4f}±{gini_std[idx]:.4f}")


def main():
    # Load data
    csv_path = Path('results/alpha_sweep/alpha_sweep_L_30seeds.csv')
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found!")
        print("Run: python3 scripts/run_alpha_sweep_simple.py first")
        sys.exit(1)

    print(f"Loading alpha sweep data from: {csv_path}")
    data = load_alpha_sweep_data(csv_path)
    print(f"  Loaded {len(data)} alpha values")

    # Compute statistics
    stats = compute_statistics(data)

    # Generate plot
    output_path = Path('docs/figures/pareto_front.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_pareto_frontier(stats, output_path)

    print("\n✓ Pareto frontier plot generated successfully!")


if __name__ == '__main__':
    main()
