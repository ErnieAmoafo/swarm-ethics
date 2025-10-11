import numpy as np

from .fairness_metrics import (demographic_parity, equalized_odds,
                               evaluate_fairness_metrics, fairness_summary)
from .fitness import country_bests, fitness_dept, global_best
from .fitness_nonlinear import (fitness_combined_metrics, fitness_min_operator,
                                fitness_tanh_nonlinear)
from .hierarchy import (Hierarchy, agg_country, agg_university, clamp01,
                        generate_hierarchy, shock_weights)
from .metrics import (compute_convergence_time, metrics, recovery_time,
                      theil_index)


def seed_all(seed: int) -> np.random.Generator:
    """
    Seed both legacy (np.random global state) and modern (Generator) RNGs.

    This ensures reproducibility across the codebase which currently uses
    mixed RNG styles:
    - Hierarchy generation uses np.random.Generator (modern)
    - Optimization algorithms use np.random global state (legacy)

    Args:
        seed: Random seed

    Returns:
        A numpy Generator seeded with the same seed, for new code

    Example:
        >>> rng = seed_all(42)
        >>> h = generate_hierarchy('S', seed=42)  # Uses Generator internally
        >>> # Algorithm steps use global state (seeded above)
        >>> pso_step(h, cfg)  # Uses np.random.rand() internally

    Note:
        Future refactoring should thread the returned Generator through
        all algorithm functions to fully eliminate global state dependency.
    """
    np.random.seed(seed)  # Legacy global state for algorithms
    return np.random.default_rng(seed)  # Modern Generator for new code
