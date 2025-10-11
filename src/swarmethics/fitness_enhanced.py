"""
Enhanced fitness functions with cost regularization, noise, and robustness features.
"""
import numpy as np

from .hierarchy import Hierarchy


def fitness_dept_with_cost(
    h: Hierarchy,
    no_country_weights: bool = False,
    lambda_cost: float = 0.0,
    prev_vecs: np.ndarray = None
) -> np.ndarray:
    """
    Cost-regularized fitness:
    f(x_t) = w·x_t - λ ||x_t - x_{t-1}||_1

    Args:
        h: Hierarchy object
        no_country_weights: If True, use mean instead of weighted sum
        lambda_cost: Regularization strength λ ∈ [0.05, 0.3]
        prev_vecs: Previous department vectors (for computing change cost)

    Returns:
        Fitness array of shape (C, U, D)
    """
    # Base fitness
    if no_country_weights:
        base_fitness = h.dept_vecs.mean(axis=3)
    else:
        W = h.country_weights[:, None, None, :]
        base_fitness = (h.dept_vecs * W).sum(axis=3)

    # Add cost regularization if enabled
    if lambda_cost > 0 and prev_vecs is not None:
        # L1 norm of change
        change_cost = np.abs(h.dept_vecs - prev_vecs).sum(axis=3)
        base_fitness = base_fitness - lambda_cost * change_cost

    return base_fitness


def fitness_dept_noisy(
    h: Hierarchy,
    no_country_weights: bool = False,
    noise_sigma: float = 0.0,
    seed: int = None
) -> np.ndarray:
    """
    Noisy/biased observation:
    x_tilde = clip(x_t + ε, 0, 1), ε ~ N(0, σ²I), σ ∈ [0.02, 0.08]

    Args:
        h: Hierarchy object
        no_country_weights: If True, use mean instead of weighted sum
        noise_sigma: Standard deviation of Gaussian noise σ
        seed: Random seed for reproducibility

    Returns:
        Fitness array evaluated on noisy observations
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random

    # Add Gaussian noise to observations
    if noise_sigma > 0:
        epsilon = rng.normal(0, noise_sigma, size=h.dept_vecs.shape)
        x_noisy = np.clip(h.dept_vecs + epsilon, 0.0, 1.0)
    else:
        x_noisy = h.dept_vecs

    # Compute fitness on noisy observations
    if no_country_weights:
        return x_noisy.mean(axis=3)
    else:
        W = h.country_weights[:, None, None, :]
        return (x_noisy * W).sum(axis=3)


def fitness_with_missingness(
    h: Hierarchy,
    no_country_weights: bool = False,
    missing_rate: float = 0.0,
    seed: int = None,
    impute_strategy: str = 'nan'
) -> np.ndarray:
    """
    Asynchronous & missingness: only 60-80% of departments update per iteration.

    Args:
        h: Hierarchy object
        no_country_weights: If True, use mean instead of weighted sum
        missing_rate: Fraction of departments with missing/late data
        seed: Random seed
        impute_strategy: How to handle missing values:
            - 'nan': Return NaN (requires nanmean downstream)
            - 'zero': Impute with 0
            - 'mean': Impute with mean of available departments

    Returns:
        Fitness array with missing departments imputed
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random

    # Create mask for available departments
    if missing_rate > 0:
        available_mask = rng.random(h.dept_vecs.shape[:3]) > missing_rate
    else:
        available_mask = np.ones(h.dept_vecs.shape[:3], dtype=bool)

    # Compute fitness
    if no_country_weights:
        fitness = h.dept_vecs.mean(axis=3)
    else:
        W = h.country_weights[:, None, None, :]
        fitness = (h.dept_vecs * W).sum(axis=3)

    # Handle missing departments based on imputation strategy
    if impute_strategy == 'nan':
        fitness = np.where(available_mask, fitness, np.nan)
    elif impute_strategy == 'zero':
        fitness = np.where(available_mask, fitness, 0.0)
    elif impute_strategy == 'mean':
        # Impute with mean of available departments
        available_fitness = np.where(available_mask, fitness, np.nan)
        impute_value = np.nanmean(available_fitness)
        # Guard against all-missing case where nanmean returns NaN
        if np.isnan(impute_value):
            impute_value = 0.5  # Fallback to mid-range for [0,1] fitness
        fitness = np.where(available_mask, fitness, impute_value)
    else:
        raise ValueError(f"Unknown impute_strategy: {impute_strategy}. Choose 'nan', 'zero', or 'mean'.")

    return fitness


def robust_social_target(
    country_bests: np.ndarray,
    beta: float = 0.5,
    trim_percent: int = 10
) -> np.ndarray:
    """
    Robust social target using trimmed mean:
    target_i = (1-β) cbest_c + β TrimmedMean_k%({cbest_j}_j)

    Args:
        country_bests: Array of country best vectors, shape (C, dims)
        beta: Weight for trimmed mean component
        trim_percent: Percentage to trim from each end

    Returns:
        Robust target for each country, shape (C, dims)
    """
    from scipy import stats

    C, dims = country_bests.shape
    robust_targets = np.zeros_like(country_bests)

    for c in range(C):
        local_best = country_bests[c]
        # Compute trimmed mean across all countries for each dimension
        trimmed_mean = np.zeros(dims)
        for d in range(dims):
            trimmed_mean[d] = stats.trim_mean(country_bests[:, d], trim_percent / 100.0)

        robust_targets[c] = (1 - beta) * local_best + beta * trimmed_mean

    return robust_targets


def fitness_fairness_product(
    h: Hierarchy,
    no_country_weights: bool = False,
    fairness_weight: float = 0.5
) -> np.ndarray:
    """
    Non-linear trade-off: fairness × privacy product or other combinations.

    Computes per-department fitness using product of fairness and privacy
    dimensions, combined with mean of other dimensions.

    Args:
        h: Hierarchy object with dept_vecs shape (C, U, D, dims)
        no_country_weights: If True, use equal weights across dimensions
        fairness_weight: Weight for fairness×privacy product vs other dims

    Returns:
        Fitness array of shape (C, U, D) with per-department scores
    """
    # Assuming dims are: [fairness, privacy, explainability, security, accountability]
    # Compute fairness × privacy product as example

    fairness_dim = h.dept_vecs[..., 0]  # shape: (C, U, D)
    privacy_dim = h.dept_vecs[..., 1]   # shape: (C, U, D)

    # Product-based non-linear combination
    fairness_privacy_product = fairness_dim * privacy_dim  # (C, U, D)

    # Compute weighted mean of other dimensions per department
    other_dims = h.dept_vecs[..., 2:]  # shape: (C, U, D, remaining_dims)

    if no_country_weights or other_dims.shape[3] == 0:
        # Simple mean across other dimensions (or zero if no other dims)
        other_score = other_dims.mean(axis=3) if other_dims.shape[3] > 0 else np.zeros((h.C, h.U_per_C, h.D_per_U))
    else:
        # Weight dimensions according to country preferences
        # country_weights has shape (C, dims), we need weights for dims 2+
        other_weights = h.country_weights[:, 2:]  # (C, remaining_dims)
        # Broadcast: (C, U, D, remaining_dims) * (C, 1, 1, remaining_dims)
        W_expanded = other_weights[:, np.newaxis, np.newaxis, :]
        weighted_other = (other_dims * W_expanded).sum(axis=3)  # (C, U, D)
        # Normalize by sum of weights
        weight_sum = other_weights.sum(axis=1, keepdims=True)  # (C, 1)
        # Guard against divide-by-zero when weight_sum ≈ 0
        # (e.g., dims < 3 or heavily shocked weights)
        epsilon = 1e-9
        if np.any(weight_sum < epsilon):
            # Fall back to simple mean for countries with near-zero weight sums
            other_score = np.where(
                weight_sum[:, :, np.newaxis] < epsilon,
                other_dims.mean(axis=3),
                weighted_other / weight_sum[:, :, np.newaxis]
            )
        else:
            other_score = weighted_other / weight_sum[:, :, np.newaxis]  # (C, U, D)

    # Combined fitness per department
    combined = fairness_weight * fairness_privacy_product + (1 - fairness_weight) * other_score

    return combined  # shape: (C, U, D)
