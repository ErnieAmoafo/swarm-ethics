"""
Fairness-fitness frontier analysis for RG-PSO with alpha sweep.
"""
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class FairnessFitnessFrontier:
    """
    Analyze trade-off between fitness and fairness by sweeping RG-PSO alpha parameter.
    """

    def __init__(self, eval_function: callable):
        """
        Args:
            eval_function: Function that takes (alpha, seed) and returns metrics dict
        """
        self.eval_function = eval_function
        self.results = []

    def sweep_alpha(
        self,
        alpha_values: List[float] = None,
        n_seeds: int = 10,
        algos_to_compare: List[str] = None
    ) -> pd.DataFrame:
        """
        Sweep alpha parameter and compare with baseline algorithms.

        Args:
            alpha_values: List of alpha values ∈ [0, 0.6]
            n_seeds: Number of seeds per alpha
            algos_to_compare: List of baseline algos to plot (e.g., ['pso', 'nsga2'])

        Returns:
            DataFrame with frontier points
        """
        if alpha_values is None:
            alpha_values = np.linspace(0.0, 0.6, 13)  # 13 points from 0 to 0.6

        results = []

        # RG-PSO with varying alpha
        for alpha in alpha_values:
            for seed in range(n_seeds):
                metrics = self.eval_function(algo='rg_pso', alpha=alpha, seed=seed)
                results.append({
                    'algo': 'rg_pso',
                    'alpha': alpha,
                    'seed': seed,
                    **metrics
                })

        # Baseline algorithms (alpha not applicable)
        if algos_to_compare:
            for algo in algos_to_compare:
                for seed in range(n_seeds):
                    metrics = self.eval_function(algo=algo, alpha=None, seed=seed)
                    results.append({
                        'algo': algo,
                        'alpha': np.nan,
                        'seed': seed,
                        **metrics
                    })

        self.results = pd.DataFrame(results)
        return self.results

    def plot_frontier(
        self,
        fairness_metric: str = 'equity_gini',
        fitness_metric: str = 'mean_fitness',
        output_path: Path = None,
        figsize: Tuple[int, int] = (10, 7)
    ):
        """
        Plot fairness-fitness frontier.

        Args:
            fairness_metric: Column name for fairness metric (lower is better for Gini)
            fitness_metric: Column name for fitness metric (higher is better)
            output_path: Where to save figure
            figsize: Figure size
        """
        if self.results is None or len(self.results) == 0:
            print("No results to plot. Run sweep_alpha first.")
            return

        fig, ax = plt.subplots(figsize=figsize)

        # Initialize fairness label based on metric type
        if 'gini' in fairness_metric.lower():
            fairness_label = '1 - Gini (Fairness ↑)'
        elif 'theil' in fairness_metric.lower():
            fairness_label = 'Normalized Fairness (Theil-based) ↑'
        else:
            fairness_label = fairness_metric

        # Plot RG-PSO frontier
        rg_data = self.results[self.results['algo'] == 'rg_pso']
        if len(rg_data) > 0:
            grouped = rg_data.groupby('alpha').agg({
                fairness_metric: ['mean', 'std'],
                fitness_metric: ['mean', 'std']
            })

            # Transform Gini to (1 - Gini) for "higher is better" interpretation
            if 'gini' in fairness_metric.lower():
                fairness_vals = 1 - grouped[fairness_metric]['mean']
                fairness_std = grouped[fairness_metric]['std']
            elif 'theil' in fairness_metric.lower():
                fairness_vals = 1 / (1 + grouped[fairness_metric]['mean'])
                fairness_std = grouped[fairness_metric]['std'] / (1 + grouped[fairness_metric]['mean'])**2
            else:
                fairness_vals = grouped[fairness_metric]['mean']
                fairness_std = grouped[fairness_metric]['std']

            fitness_vals = grouped[fitness_metric]['mean']
            fitness_std = grouped[fitness_metric]['std']

            # Plot with error bars
            ax.errorbar(
                fairness_vals,
                fitness_vals,
                xerr=fairness_std,
                yerr=fitness_std,
                marker='o',
                linestyle='-',
                linewidth=2,
                markersize=6,
                capsize=5,
                label='RG-PSO (α sweep)',
                zorder=3
            )

            # Annotate alpha values
            for idx, alpha in enumerate(grouped.index):
                if idx % 2 == 0:  # Annotate every other point to avoid clutter
                    ax.annotate(
                        f'α={alpha:.2f}',
                        (fairness_vals.iloc[idx], fitness_vals.iloc[idx]),
                        textcoords="offset points",
                        xytext=(5, 5),
                        fontsize=8,
                        alpha=0.7
                    )

        # Plot baseline algorithms as single points
        baselines = self.results[self.results['algo'] != 'rg_pso']
        if len(baselines) > 0:
            for algo in baselines['algo'].unique():
                algo_data = baselines[baselines['algo'] == algo]

                fairness_mean = algo_data[fairness_metric].mean()
                fairness_std = algo_data[fairness_metric].std()

                if 'gini' in fairness_metric.lower():
                    # Transform: f(x) = 1 - x, derivative: f'(x) = -1
                    fairness_val = 1 - fairness_mean
                    fairness_err = fairness_std  # |f'(x)| * σ = 1 * σ
                elif 'theil' in fairness_metric.lower():
                    # Transform: f(x) = 1/(1+x), derivative: f'(x) = -1/(1+x)^2
                    fairness_val = 1 / (1 + fairness_mean)
                    fairness_err = fairness_std / ((1 + fairness_mean) ** 2)  # |f'(μ)| * σ
                else:
                    fairness_val = fairness_mean
                    fairness_err = fairness_std

                fitness_val = algo_data[fitness_metric].mean()
                fitness_err = algo_data[fitness_metric].std()

                ax.errorbar(
                    fairness_val,
                    fitness_val,
                    xerr=fairness_err,
                    yerr=fitness_err,
                    marker='s',
                    markersize=10,
                    capsize=5,
                    label=algo.upper(),
                    zorder=2
                )

        ax.set_xlabel(fairness_label, fontsize=12)
        ax.set_ylabel(f'{fitness_metric.replace("_", " ").title()} ↑', fontsize=12)
        ax.set_title('Fairness-Fitness Frontier', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        plt.close()

    def compute_pareto_frontier(self) -> pd.DataFrame:
        """
        Compute Pareto frontier points (non-dominated solutions).

        Returns:
            DataFrame of Pareto-optimal points
        """
        if self.results is None or len(self.results) == 0:
            return pd.DataFrame()

        # Aggregate by algo and alpha
        # dropna=False ensures baseline algorithms (with NaN alpha) are included
        grouped = self.results.groupby(['algo', 'alpha'], dropna=False).agg({
            'mean_fitness': 'mean',
            'equity_gini': 'mean'
        }).reset_index()

        # For fairness, lower Gini is better; flip sign for maximization
        grouped['fairness_score'] = 1 - grouped['equity_gini']

        # Find Pareto frontier
        pareto_points = []
        for idx, row in grouped.iterrows():
            is_dominated = False
            for _, other in grouped.iterrows():
                # Check if 'other' dominates 'row'
                if (other['mean_fitness'] >= row['mean_fitness'] and
                    other['fairness_score'] >= row['fairness_score'] and
                    (other['mean_fitness'] > row['mean_fitness'] or
                     other['fairness_score'] > row['fairness_score'])):
                    is_dominated = True
                    break

            if not is_dominated:
                pareto_points.append(row)

        return pd.DataFrame(pareto_points)

    def save_results(self, output_path: Path):
        """Save frontier results to CSV."""
        if self.results is not None and len(self.results) > 0:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self.results.to_csv(output_path, index=False)

            # Also save Pareto frontier
            pareto = self.compute_pareto_frontier()
            if len(pareto) > 0:
                pareto_path = output_path.parent / f"{output_path.stem}_pareto.csv"
                pareto.to_csv(pareto_path, index=False)


class MultiShockStressTest:
    """
    Test system resilience with multiple sequential shocks.
    """

    def __init__(self, eval_function: callable, max_dims: int = 5):
        """
        Args:
            eval_function: Function that runs simulation with shock specifications
            max_dims: Maximum number of dimensions in hierarchy (for validation)
        """
        self.eval_function = eval_function
        self.max_dims = max_dims
        self.results = []

    def run_shock_sequence(
        self,
        shock_specs: List[Dict] = None,
        n_seeds: int = 10
    ) -> pd.DataFrame:
        """
        Run simulation with multiple shocks.

        Args:
            shock_specs: List of shock dicts with keys: iter, dim, magnitude
            n_seeds: Number of seeds

        Returns:
            DataFrame with recovery metrics

        Raises:
            ValueError: If any shock dimension >= max_dims
        """
        if shock_specs is None:
            # Default: 3 shocks (adjusted to available dimensions)
            default_labels = ['fairness↑', 'privacy↑', 'explainability↑', 'security↑', 'accountability↑']
            shock_specs = [
                {'iter': 80, 'dim': 1, 'magnitude': 0.5, 'label': default_labels[1]},
                {'iter': 120, 'dim': 0, 'magnitude': 0.5, 'label': default_labels[0]},
            ]
            # Only add third shock if we have >= 5 dimensions
            if self.max_dims >= 5:
                shock_specs.append(
                    {'iter': 150, 'dim': 4, 'magnitude': 0.5, 'label': default_labels[4]}
                )

        # Validate all shock dimensions
        for shock in shock_specs:
            if shock['dim'] >= self.max_dims:
                raise ValueError(
                    f"Shock dimension {shock['dim']} >= max_dims ({self.max_dims}). "
                    f"Please ensure all shock['dim'] < {self.max_dims} or adjust max_dims."
                )

        results = []
        for seed in range(n_seeds):
            metrics = self.eval_function(shocks=shock_specs, seed=seed)

            # Extract recovery times for each shock
            for shock_idx, shock in enumerate(shock_specs):
                recovery_key = f"recovery_shock{shock_idx}"
                results.append({
                    'seed': seed,
                    'shock_idx': shock_idx,
                    'shock_iter': shock['iter'],
                    'shock_dim': shock['dim'],
                    'shock_magnitude': shock['magnitude'],
                    'shock_label': shock['label'],
                    'recovery_iters': metrics.get(recovery_key, np.nan),
                    'final_fitness': metrics.get('final_fitness', np.nan),
                    'final_gini': metrics.get('final_gini', np.nan)
                })

        self.results = pd.DataFrame(results)
        return self.results

    def plot_recovery_distribution(
        self,
        output_path: Path = None,
        figsize: Tuple[int, int] = (12, 6)
    ):
        """
        Plot distribution of recovery times for each shock.

        Args:
            output_path: Where to save figure
            figsize: Figure size
        """
        if self.results is None or len(self.results) == 0:
            print("No results to plot.")
            return

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Recovery time distribution
        ax1 = axes[0]
        shock_labels = self.results['shock_label'].unique()
        for label in shock_labels:
            data = self.results[self.results['shock_label'] == label]['recovery_iters']
            data = data.dropna()
            if len(data) > 0:
                ax1.hist(data, alpha=0.6, label=label, bins=10)

        ax1.set_xlabel('Recovery Iterations', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Recovery Time Distribution', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Box plot
        ax2 = axes[1]
        recovery_data = []
        labels = []
        for label in shock_labels:
            data = self.results[self.results['shock_label'] == label]['recovery_iters']
            data = data.dropna()
            if len(data) > 0:
                recovery_data.append(data)
                labels.append(label)

        if recovery_data:
            ax2.boxplot(recovery_data, labels=labels)
            ax2.set_ylabel('Recovery Iterations', fontsize=12)
            ax2.set_title('Recovery Time by Shock Type', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        plt.close()

    def summary_statistics(self) -> pd.DataFrame:
        """
        Compute summary statistics for recovery times.

        Returns:
            DataFrame with mean, std, median, etc.
        """
        if self.results is None or len(self.results) == 0:
            return pd.DataFrame()

        summary = self.results.groupby('shock_label')['recovery_iters'].agg([
            'mean', 'std', 'median', 'min', 'max', 'count'
        ]).reset_index()

        return summary
