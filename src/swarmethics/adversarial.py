"""
Adversarial departments and robust aggregation mechanisms.
"""
import numpy as np

from .fitness import country_bests
from .hierarchy import Hierarchy, clamp01


def inject_adversarial_departments(
    h: Hierarchy,
    adversarial_fraction: float = 0.10,
    strategy: str = "reduce_fairness",
    seed: int = None
):
    """
    Inject adversarial departments that try to game the system.

    Args:
        h: Hierarchy object
        adversarial_fraction: Fraction of departments that are adversarial (e.g., 0.10 = 10%)
        strategy: Adversarial strategy ("reduce_fairness", "increase_privacy_only", "random")
        seed: Random seed

    Returns:
        Mask array indicating which departments are adversarial
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random

    C, U, D = h.C, h.U_per_C, h.D_per_U
    total_depts = C * U * D
    n_adversarial = int(total_depts * adversarial_fraction)

    # Randomly select adversarial departments
    all_indices = [(c, u, d) for c in range(C) for u in range(U) for d in range(D)]
    adversarial_indices = rng.choice(len(all_indices), size=n_adversarial, replace=False)

    adversarial_mask = np.zeros((C, U, D), dtype=bool)
    for idx in adversarial_indices:
        c, u, d = all_indices[idx]
        adversarial_mask[c, u, d] = True

        # Apply adversarial strategy
        if strategy == "reduce_fairness":
            # Reduce fairness dimension while boosting others
            h.dept_vecs[c, u, d, 0] *= 0.5  # fairness dimension
            h.dept_vecs[c, u, d, 1:] = np.minimum(h.dept_vecs[c, u, d, 1:] * 1.2, 1.0)

        elif strategy == "increase_privacy_only":
            # Max out privacy, ignore others
            h.dept_vecs[c, u, d, 1] = 1.0  # privacy dimension
            h.dept_vecs[c, u, d, [0, 2, 3, 4]] *= 0.8

        elif strategy == "random":
            # Random noise to confuse the system
            noise = rng.random(h.dims) * 0.4 - 0.2
            h.dept_vecs[c, u, d] = clamp01(h.dept_vecs[c, u, d] + noise)

        h.dept_vecs[c, u, d] = clamp01(h.dept_vecs[c, u, d])

    return adversarial_mask


def robust_country_bests_trimmed_mean(
    h: Hierarchy,
    fit: np.ndarray,
    trim_percent: float = 10.0
) -> np.ndarray:
    """
    Compute robust country bests using trimmed mean instead of best department.

    Args:
        h: Hierarchy object
        fit: Fitness array of shape (C, U, D)
        trim_percent: Percentage to trim from each end

    Returns:
        Robust country bests, shape (C, dims)
    """
    from scipy import stats

    C = h.C
    robust_bests = np.zeros((C, h.dims))

    for c in range(C):
        # Get all departments in this country
        country_depts = h.dept_vecs[c].reshape(-1, h.dims)

        # Compute trimmed mean for each dimension
        for d in range(h.dims):
            robust_bests[c, d] = stats.trim_mean(country_depts[:, d], trim_percent / 100.0)

    return robust_bests


def robust_country_bests_huber(
    h: Hierarchy,
    fit: np.ndarray,
    delta: float = 1.0
) -> np.ndarray:
    """
    Compute robust country bests using Huber M-estimator.

    Args:
        h: Hierarchy object
        fit: Fitness array
        delta: Huber delta parameter

    Returns:
        Robust country bests, shape (C, dims)
    """
    C = h.C
    robust_bests = np.zeros((C, h.dims))

    for c in range(C):
        country_depts = h.dept_vecs[c].reshape(-1, h.dims)

        # Huber M-estimator for each dimension
        for d in range(h.dims):
            values = country_depts[:, d]
            # Iterative Huber estimation
            mu = np.median(values)
            for _ in range(10):  # Iterate to convergence
                residuals = values - mu
                weights = np.where(np.abs(residuals) <= delta, 1.0, delta / np.abs(residuals))
                mu = np.sum(weights * values) / np.sum(weights)

            robust_bests[c, d] = mu

    return robust_bests


def detect_adversarial_outliers(
    h: Hierarchy,
    fit: np.ndarray,
    threshold: float = 3.0,
    method: str = "z_score"
) -> np.ndarray:
    """
    Detect potential adversarial departments using statistical outlier detection.

    Args:
        h: Hierarchy object
        fit: Fitness array
        threshold: Z-score or MAD threshold for outlier detection
        method: Detection method ("z_score", "mad_based", "percentile", or
                "isolation_forest" (legacy alias for percentile))

    Returns:
        Boolean mask of shape (C, U, D) indicating suspected adversarial departments
    """
    C, U, D = h.C, h.U_per_C, h.D_per_U
    outlier_mask = np.zeros((C, U, D), dtype=bool)

    if method == "z_score":
        # Standard Z-score detection
        for c in range(C):
            country_fit = fit[c].flatten()
            mean_fit = np.mean(country_fit)
            std_fit = np.std(country_fit)

            if std_fit > 0:
                for u in range(U):
                    for d in range(D):
                        z_score = abs(fit[c, u, d] - mean_fit) / std_fit
                        if z_score > threshold:
                            outlier_mask[c, u, d] = True

    elif method == "mad_based":
        # MAD-based robust Z-score detection
        for c in range(C):
            country_fit = fit[c].flatten()
            median_fit = np.median(country_fit)
            mad = np.median(np.abs(country_fit - median_fit))

            if mad > 0:
                # Using standard MAD scale factor for normal distribution
                mad_scaled = 1.4826 * mad

                for u in range(U):
                    for d in range(D):
                        # Modified Z-score using MAD
                        modified_z = 0.6745 * abs(fit[c, u, d] - median_fit) / mad_scaled
                        if modified_z > threshold:
                            outlier_mask[c, u, d] = True

    elif method == "percentile":
        # Percentile-based outlier detection
        # Marks departments in extreme percentiles (default: bottom 5%, top 5%)
        for c in range(C):
            country_fit = fit[c].flatten()
            # Consider bottom 5% and top 5% as potential outliers
            lower_thresh = np.percentile(country_fit, 5)
            upper_thresh = np.percentile(country_fit, 95)

            for u in range(U):
                for d in range(D):
                    if fit[c, u, d] < lower_thresh or fit[c, u, d] > upper_thresh:
                        outlier_mask[c, u, d] = True

    elif method == "isolation_forest":
        # Legacy alias for percentile method (for backward compatibility)
        # Note: Real Isolation Forest is in scripts/run_adversarial_detection.py
        # This is a simple percentile-based approximation
        for c in range(C):
            country_fit = fit[c].flatten()
            lower_thresh = np.percentile(country_fit, 5)
            upper_thresh = np.percentile(country_fit, 95)

            for u in range(U):
                for d in range(D):
                    if fit[c, u, d] < lower_thresh or fit[c, u, d] > upper_thresh:
                        outlier_mask[c, u, d] = True

    return outlier_mask


def simulate_missing_observations(
    h: Hierarchy,
    missing_rate: float = 0.15,
    seed: int = None
) -> np.ndarray:
    """
    Simulate asynchronous updates where some departments have missing/late data.

    Args:
        h: Hierarchy object
        missing_rate: Fraction of departments with missing data (0.15 = 15%)
        seed: Random seed

    Returns:
        Boolean mask of shape (C, U, D) indicating which departments have observations
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random

    C, U, D = h.C, h.U_per_C, h.D_per_U
    available_mask = rng.random((C, U, D)) > missing_rate

    return available_mask


def robust_pso_step_with_adversarial(
    h: Hierarchy,
    pso_cfg: dict,
    adversarial_mask: np.ndarray = None,
    robust_aggregation: str = "trimmed_mean",
    trim_percent: float = 10.0,
    no_country_weights: bool = False,
    overrides: dict = None
):
    """
    PSO step with robust aggregation to handle adversarial departments.

    Args:
        h: Hierarchy object
        pso_cfg: PSO configuration
        adversarial_mask: Boolean mask of adversarial departments
        robust_aggregation: Type of robust aggregation ("trimmed_mean", "huber", "best")
        trim_percent: Trim percentage for trimmed mean
        no_country_weights: Whether to ignore country weights
        overrides: Optional PSO parameter overrides (e.g., for HD-PSO)
    """
    from .algos.pso import sample_hetero_params
    from .fitness import fitness_dept, global_best

    fit = fitness_dept(h, no_country_weights=no_country_weights)

    # Update personal bests (but not for adversarial departments)
    if adversarial_mask is not None:
        improved = (fit > h.pbest_fit) & (~adversarial_mask)
    else:
        improved = fit > h.pbest_fit

    h.pbest[improved] = h.dept_vecs[improved]
    h.pbest_fit[improved] = fit[improved]

    gvec, _, _ = global_best(h, fit)

    # Use robust country bests
    if robust_aggregation == "trimmed_mean":
        cbest = robust_country_bests_trimmed_mean(h, fit, trim_percent)
    elif robust_aggregation == "huber":
        cbest = robust_country_bests_huber(h, fit, delta=1.0)
    else:  # "best"
        cbest, _ = country_bests(h, fit)

    omega, c1, c2, lr, drift = sample_hetero_params(h, pso_cfg, overrides=overrides)
    C, U, D, d = h.C, h.U_per_C, h.D_per_U, h.dims
    r1 = np.random.rand(C, U, D, d)
    r2 = np.random.rand(C, U, D, d)

    social = np.zeros((C, U, D, d))
    for c in range(C):
        target = 0.7 * cbest[c] + 0.3 * gvec
        social[c] = target - h.dept_vecs[c]

    cognitive = h.pbest - h.dept_vecs

    h.dept_vels = (
        omega[..., None] * h.dept_vels
        + c1[..., None] * r1 * cognitive
        + c2[..., None] * r2 * social
    )
    h.dept_vecs = clamp01(h.dept_vecs + lr[..., None] * h.dept_vels)

    if drift > 0:
        noise = np.random.rand(C, U, D, d)
        h.dept_vecs = clamp01((1.0 - drift) * h.dept_vecs + drift * noise)
