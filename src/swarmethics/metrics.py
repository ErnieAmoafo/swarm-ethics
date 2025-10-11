import numpy as np

from .fitness import fitness_dept
from .hierarchy import Hierarchy


def theil_index(values):
    """
    Compute Theil index (T) for measuring inequality.

    T = (1/n) Σ (x_i/μ) * log(x_i/μ)

    where x_i are values and μ is the mean. Higher values indicate
    greater inequality.

    Args:
        values: Array of values (e.g., fitness scores, resources)

    Returns:
        Theil index (float, >= 0)

    Note:
        Values are clipped to a small positive epsilon to avoid log(0),
        but NOT shifted/recentered which would artificially inflate inequality.
    """
    v = values.astype(float).copy()
    # Clip to small positive value to avoid log(0), but don't shift distribution
    v = np.clip(v, 1e-9, None)
    mean = v.mean()
    return float((v * (np.log(v) - np.log(mean))).mean() / mean)


def gini_coefficient(values):
    x = np.sort(values.astype(float).flatten())
    n = len(x)
    if n == 0:
        return 0.0
    cumulative = np.cumsum(x)
    index = np.arange(1, n + 1)
    denom = cumulative[-1] + 1e-12
    gini = (np.sum((2 * index - n - 1) * x)) / (n * denom)
    return float(abs(gini))

def metrics(h:Hierarchy, no_country_weights=False) -> dict:
    fit = fitness_dept(h, no_country_weights=no_country_weights)
    flat = h.dept_vecs.reshape(-1, h.dims)
    d = {
        "mean_fitness": float(fit.mean()),
        "std_fitness": float(fit.std()),
        "equity_variance": float(np.var(flat)),
    }
    l1 = flat.sum(axis=1) + 1e-9
    d["equity_theil"] = theil_index(l1)
    d["equity_gini"] = gini_coefficient(l1)
    return d

def compute_convergence_time(history_df, frac=0.95, tail=10):
    y = history_df["mean_fitness"].values
    if len(y) < tail+5:
        return None
    plateau = np.mean(y[-tail:])
    target = frac * plateau
    for i,v in enumerate(y):
        if v >= target:
            return i
    return None

def recovery_time(series, shock_idx: int, eps: float=0.95):
    if shock_idx is None or shock_idx<=0 or shock_idx>=len(series)-5:
        return None
    post = series[shock_idx+1:]
    if len(post)<10:
        return None
    target = np.mean(post[-10:]) * eps
    for i,v in enumerate(post):
        if v >= target:
            return i
    return None
