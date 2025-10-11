"""
Fair-baseline protocol with hyperparameter tuning and budget control.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


class HyperparameterTuner:
    """
    Two-stage tuning:
    (i) Tuning seeds (disjoint) - random/Bayesian search for hyperparams
    (ii) Frozen hyperparams on evaluation seeds
    """

    def __init__(
        self,
        algo_name: str,
        search_space: Dict[str, Tuple[float, float]],
        budget_evals: int = 30000,
        tuning_seeds: List[int] = None,
        eval_seeds: List[int] = None
    ):
        """
        Args:
            algo_name: Algorithm name (pso, ga, sa, nsga2)
            search_space: Dict mapping param names to (min, max) tuples
            budget_evals: Fixed function evaluation budget per run
            tuning_seeds: Seeds for hyperparameter tuning (disjoint from eval)
            eval_seeds: Seeds for final evaluation with frozen params
        """
        self.algo_name = algo_name
        self.search_space = search_space
        self.budget_evals = budget_evals
        self.tuning_seeds = tuning_seeds or list(range(1000, 1010))  # 10 tuning seeds
        self.eval_seeds = eval_seeds or list(range(2000, 2030))  # 30 eval seeds
        self.best_params = None
        self.tuning_history = []

    def random_search(
        self,
        n_trials: int = 50,
        eval_func: callable = None
    ) -> Dict[str, float]:
        """
        Random search over hyperparameter space.

        Args:
            n_trials: Number of random configurations to try
            eval_func: Function that takes params dict and seed, returns performance metric

        Returns:
            Best hyperparameters found

        Raises:
            ValueError: If eval_func is None
        """
        if eval_func is None:
            raise ValueError("eval_func must be provided (cannot be None)")

        # Enforce budget: max trials = budget / tuning_seeds
        max_trials = self.budget_evals // len(self.tuning_seeds)
        if max_trials < 1:
            raise ValueError(
                f"Budget ({self.budget_evals}) insufficient for {len(self.tuning_seeds)} tuning seeds. "
                f"Need at least {len(self.tuning_seeds)} evaluations for 1 trial."
            )
        n_trials = min(n_trials, max_trials)

        best_score = -np.inf
        best_params = None

        for trial in range(n_trials):
            # Sample random params from search space
            params = {}
            for key, (lo, hi) in self.search_space.items():
                if key in ['pop', 'gen', 'tournament_k']:  # Integer params
                    # Use randint for inclusive, unbiased integer sampling
                    params[key] = np.random.randint(int(lo), int(hi) + 1)
                else:
                    params[key] = np.random.uniform(lo, hi)

            # Evaluate on tuning seeds
            scores = []
            for seed in self.tuning_seeds:
                score = eval_func(params, seed)
                scores.append(score)

            mean_score = np.mean(scores)
            self.tuning_history.append({
                'trial': trial,
                'params': params.copy(),
                'mean_score': mean_score,
                'std_score': np.std(scores)
            })

            if mean_score > best_score:
                best_score = mean_score
                best_params = params.copy()

        self.best_params = best_params
        return best_params

    def bayesian_search(
        self,
        n_trials: int = 50,
        eval_func: callable = None
    ) -> Dict[str, float]:
        """
        Bayesian optimization over hyperparameter space (simplified version).

        Args:
            n_trials: Number of trials
            eval_func: Function that takes params dict and seed, returns metric

        Returns:
            Best hyperparameters found

        Raises:
            ValueError: If n_trials < 2 or eval_func is None
        """
        if n_trials < 2:
            raise ValueError("bayesian_search requires n_trials >= 2 (need at least 1 trial for warm-start)")
        if eval_func is None:
            raise ValueError("eval_func must be provided (cannot be None)")

        # Enforce budget: max trials = budget / tuning_seeds
        max_trials = self.budget_evals // len(self.tuning_seeds)
        if max_trials < 2:
            raise ValueError(
                f"Budget ({self.budget_evals}) insufficient for bayesian_search with {len(self.tuning_seeds)} tuning seeds. "
                f"Need at least {2 * len(self.tuning_seeds)} evaluations for 2 trials (bayesian_search minimum)."
            )
        n_trials = min(n_trials, max_trials)

        # Simplified Bayesian optimization using random search + local refinement
        # In production, use sklearn.gaussian_process or similar

        # Start with random search
        best_params = self.random_search(n_trials // 2, eval_func)
        if best_params is None:
            raise RuntimeError("random_search failed to find any parameters (should not happen with budget check)")

        # Refine around best point
        for trial in range(n_trials // 2, n_trials):
            # Add Gaussian noise to best params
            params = {}
            for key, value in best_params.items():
                lo, hi = self.search_space[key]
                noise = np.random.normal(0, (hi - lo) * 0.1)
                if key in ['pop', 'gen', 'tournament_k']:
                    # Clip and round for integer parameters
                    params[key] = int(np.clip(np.round(value + noise), lo, hi))
                else:
                    params[key] = np.clip(value + noise, lo, hi)

            # Evaluate
            scores = []
            for seed in self.tuning_seeds:
                score = eval_func(params, seed)
                scores.append(score)

            mean_score = np.mean(scores)
            self.tuning_history.append({
                'trial': trial,
                'params': params.copy(),
                'mean_score': mean_score,
                'std_score': np.std(scores)
            })

            if mean_score > np.mean([eval_func(best_params, s) for s in self.tuning_seeds]):
                best_params = params.copy()

        self.best_params = best_params
        return best_params

    def save_tuning_results(self, output_path: Path):
        """
        Save tuning history and best params to files.

        Args:
            output_path: Directory to save results

        Raises:
            ValueError: If save is called before running any search
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save history
        hist_df = pd.DataFrame(self.tuning_history)
        hist_df.to_csv(output_path / f"{self.algo_name}_tuning_history.csv", index=False)

        # Save best params (handle case where no search was run)
        # Convert numpy types to native Python for JSON serialization
        if self.best_params is not None:
            serializable_params = {
                k: float(v) if isinstance(v, np.floating) else
                   int(v) if isinstance(v, np.integer) else v
                for k, v in self.best_params.items()
            }
        else:
            serializable_params = None

        with open(output_path / f"{self.algo_name}_best_params.json", 'w') as f:
            json.dump(serializable_params, f, indent=2)

        # Create hyperparameter table
        table_lines = [
            "| Param | Search Range | Best (tuning) |",
            "|-------|--------------|---------------|"
        ]
        for key, (lo, hi) in self.search_space.items():
            if self.best_params is None:
                best_val = 'N/A (no search run)'
            else:
                best_val = self.best_params.get(key, 'N/A')
            if isinstance(best_val, float):
                best_str = f"{best_val:.4f}"
            else:
                best_str = str(best_val)
            table_lines.append(f"| {key} | [{lo}, {hi}] | {best_str} |")

        with open(output_path / f"{self.algo_name}_hyperparam_table.md", 'w') as f:
            f.write('\n'.join(table_lines))


def create_search_spaces() -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Define search spaces for all algorithms as specified in requirements.

    Returns:
        Dict mapping algo name to search space
    """
    return {
        'pso': {
            'omega': (0.3, 0.95),
            'c1': (0.5, 2.5),
            'c2': (0.5, 2.5),
            'lr': (0.3, 1.5)
        },
        'ga': {
            'pop': (32, 256),
            'mut_sigma': (0.02, 0.3),
            'cx_prob': (0.4, 0.9),
            'mut_prob': (0.1, 0.5),
            'tournament_k': (2, 5)
        },
        'sa': {
            'T0': (0.1, 1.0),
            'cooling': (0.90, 0.99),
            'step': (0.05, 0.2)
        },
        'nsga2': {
            'pop': (32, 256),
            'gen': (50, 200),
            'mut_sigma': (0.02, 0.3),
            'cx_prob': (0.5, 0.95),
            'mut_prob': (0.05, 0.4)
        }
    }


def early_stopping_rule(
    history: List[float],
    window: int = 10,
    threshold: float = 0.01
) -> bool:
    """
    Early stopping: stop if no 1% improvement in last `window` iterations.

    Args:
        history: List of fitness values over iterations
        window: Window size to check for improvement
        threshold: Minimum relative improvement required

    Returns:
        True if should stop, False otherwise
    """
    if len(history) < window + 1:
        return False

    recent = history[-window:]
    prev = history[-window - 1]

    # Check if best in recent window improved by threshold
    best_recent = max(recent)
    if (best_recent - prev) / max(abs(prev), 1e-9) < threshold:
        return True

    return False
