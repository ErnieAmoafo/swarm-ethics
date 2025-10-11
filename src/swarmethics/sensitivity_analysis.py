"""
Sensitivity & robustness analysis for PSO parameters and environmental factors.
"""
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class SensitivityAnalyzer:
    """
    One-at-a-time parameter sweep for sensitivity analysis.
    """

    def __init__(self, base_config: Dict, eval_function: Callable):
        """
        Args:
            base_config: Baseline configuration dict
            eval_function: Function that takes config dict, returns performance metrics
        """
        self.base_config = base_config.copy()
        self.eval_function = eval_function
        self.results = []

    def sweep_parameter(
        self,
        param_name: str,
        param_values: List[float],
        n_seeds: int = 5
    ) -> pd.DataFrame:
        """
        Sweep a single parameter through a range of values.

        Args:
            param_name: Name of parameter to sweep
            param_values: List of values to try
            n_seeds: Number of seeds for each value

        Returns:
            DataFrame with results
        """
        sweep_results = []

        for value in param_values:
            # Create config with modified parameter
            config = self.base_config.copy()
            # Handle nested parameters (e.g., 'pso.omega')
            if '.' in param_name:
                parts = param_name.split('.')
                temp = config
                for part in parts[:-1]:
                    if part not in temp:
                        temp[part] = {}
                    temp = temp[part]
                temp[parts[-1]] = value
            else:
                config[param_name] = value

            # Run multiple seeds
            for seed in range(n_seeds):
                metrics = self.eval_function(config, seed)
                sweep_results.append({
                    'param': param_name,
                    'value': value,
                    'seed': seed,
                    **metrics
                })

        df = pd.DataFrame(sweep_results)
        self.results.append(df)
        return df

    def sweep_multiple_parameters(
        self,
        param_specs: Dict[str, List[float]],
        n_seeds: int = 5
    ) -> Dict[str, pd.DataFrame]:
        """
        Sweep multiple parameters one-at-a-time.

        Args:
            param_specs: Dict mapping param names to lists of values
            n_seeds: Number of seeds per configuration

        Returns:
            Dict mapping param names to result DataFrames
        """
        results = {}
        for param_name, values in param_specs.items():
            print(f"Sweeping {param_name}...")
            df = self.sweep_parameter(param_name, values, n_seeds)
            results[param_name] = df

        return results

    def plot_sensitivity_heatmap(
        self,
        param_specs: Dict[str, List[float]],
        metrics: List[str],
        output_path: Path = None,
        figsize: Tuple[int, int] = (15, 10)
    ):
        """
        Create heatmap showing parameter sensitivity.

        Args:
            param_specs: Parameter specifications
            metrics: List of metrics to plot
            output_path: Where to save the figure
            figsize: Figure size
        """
        n_params = len(param_specs)
        n_metrics = len(metrics)

        fig, axes = plt.subplots(n_metrics, n_params, figsize=figsize)
        if n_metrics == 1:
            axes = axes.reshape(1, -1)
        if n_params == 1:
            axes = axes.reshape(-1, 1)

        for metric_idx, metric in enumerate(metrics):
            for param_idx, param_df in enumerate(self.results):
                ax = axes[metric_idx, param_idx]

                # Extract parameter name from DataFrame
                param_name = param_df['param'].iloc[0]

                # Group by parameter value and compute mean/std
                grouped = param_df.groupby('value')[metric].agg(['mean', 'std'])

                # Plot line with confidence interval
                ax.plot(grouped.index, grouped['mean'], marker='o')
                ax.fill_between(
                    grouped.index,
                    grouped['mean'] - grouped['std'],
                    grouped['mean'] + grouped['std'],
                    alpha=0.3
                )
                ax.set_xlabel(param_name)
                if param_idx == 0:
                    ax.set_ylabel(metric)
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if output_path:
            plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()

    def plot_sensitivity_lines(
        self,
        output_path: Path = None,
        figsize: Tuple[int, int] = (15, 5)
    ):
        """
        Create line plots for all parameter sweeps.

        Args:
            output_path: Where to save figure
            figsize: Figure size
        """
        if not self.results:
            print("No results to plot")
            return

        # Concatenate all results
        all_results = pd.concat(self.results, ignore_index=True)

        # Get unique parameters and metrics
        params = all_results['param'].unique()
        metric_cols = [c for c in all_results.columns if c not in ['param', 'value', 'seed']]

        # Create subplots
        n_params = len(params)
        fig, axes = plt.subplots(1, n_params, figsize=figsize)
        if n_params == 1:
            axes = [axes]

        for idx, param in enumerate(params):
            ax = axes[idx]
            param_data = all_results[all_results['param'] == param]

            # Plot mean fitness with error bars
            for metric in ['mean_fitness', 'equity_gini']:
                if metric in metric_cols:
                    grouped = param_data.groupby('value')[metric].agg(['mean', 'std'])
                    ax.errorbar(
                        grouped.index,
                        grouped['mean'],
                        yerr=grouped['std'],
                        marker='o',
                        label=metric,
                        capsize=5
                    )

            ax.set_xlabel(param)
            ax.set_ylabel('Value')
            ax.set_title(f'Sensitivity: {param}')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if output_path:
            plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()

    def compute_sensitivity_indices(self) -> pd.DataFrame:
        """
        Compute sensitivity indices (variance-based).

        Returns:
            DataFrame with sensitivity indices for each parameter
        """
        if not self.results:
            return pd.DataFrame()

        all_results = pd.concat(self.results, ignore_index=True)
        params = all_results['param'].unique()
        metric_cols = [c for c in all_results.columns if c not in ['param', 'value', 'seed']]

        indices = []
        for param in params:
            param_data = all_results[all_results['param'] == param]
            for metric in metric_cols:
                # Variance of means across parameter values
                grouped_means = param_data.groupby('value')[metric].mean()
                var_between = np.var(grouped_means)

                # Total variance
                var_total = np.var(param_data[metric])

                # Sensitivity index
                si = var_between / (var_total + 1e-9)

                indices.append({
                    'parameter': param,
                    'metric': metric,
                    'sensitivity_index': si,
                    'var_between': var_between,
                    'var_total': var_total
                })

        return pd.DataFrame(indices)


class RobustnessAnalyzer:
    """
    Analyze robustness to environmental perturbations.
    """

    def __init__(self, base_config: Dict, eval_function: Callable):
        self.base_config = base_config
        self.eval_function = eval_function

    def test_noise_robustness(
        self,
        noise_levels: List[float] = None,
        n_seeds: int = 10
    ) -> pd.DataFrame:
        """
        Test robustness to observation noise.

        Args:
            noise_levels: List of noise sigma values
            n_seeds: Number of seeds

        Returns:
            DataFrame with results
        """
        if noise_levels is None:
            noise_levels = [0.0, 0.02, 0.04, 0.06, 0.08]

        results = []
        for sigma in noise_levels:
            config = self.base_config.copy()
            config['noise_sigma'] = sigma

            for seed in range(n_seeds):
                metrics = self.eval_function(config, seed)
                results.append({
                    'noise_sigma': sigma,
                    'seed': seed,
                    **metrics
                })

        return pd.DataFrame(results)

    def test_missing_data_robustness(
        self,
        missing_rates: List[float] = None,
        n_seeds: int = 10
    ) -> pd.DataFrame:
        """
        Test robustness to missing/asynchronous data.

        Args:
            missing_rates: List of missing data fractions
            n_seeds: Number of seeds

        Returns:
            DataFrame with results
        """
        if missing_rates is None:
            missing_rates = [0.0, 0.1, 0.15, 0.2, 0.25]

        results = []
        for rate in missing_rates:
            config = self.base_config.copy()
            config['missing_rate'] = rate

            for seed in range(n_seeds):
                metrics = self.eval_function(config, seed)
                results.append({
                    'missing_rate': rate,
                    'seed': seed,
                    **metrics
                })

        return pd.DataFrame(results)

    def test_adversarial_departments(
        self,
        adversarial_fractions: List[float] = None,
        n_seeds: int = 10
    ) -> pd.DataFrame:
        """
        Test robustness to adversarial departments trying to reduce fairness.

        Args:
            adversarial_fractions: Fraction of departments that are adversarial
            n_seeds: Number of seeds

        Returns:
            DataFrame with results
        """
        if adversarial_fractions is None:
            adversarial_fractions = [0.0, 0.05, 0.10, 0.15]

        results = []
        for frac in adversarial_fractions:
            config = self.base_config.copy()
            config['adversarial_fraction'] = frac

            for seed in range(n_seeds):
                metrics = self.eval_function(config, seed)
                results.append({
                    'adversarial_fraction': frac,
                    'seed': seed,
                    **metrics
                })

        return pd.DataFrame(results)
