import math

import numpy as np


def bootstrap_ci(arr, n_boot=2000, alpha=0.05, stat_fn=np.mean, seed=123):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr)
    boots = []
    n = len(arr)
    for _ in range(n_boot):
        sample = rng.choice(arr, size=n, replace=True)
        boots.append(stat_fn(sample))
    boots = np.array(boots)
    lo = np.percentile(boots, 100*(alpha/2))
    hi = np.percentile(boots, 100*(1-alpha/2))
    return float(lo), float(hi)

def bootstrap_ci_diff(a, b, n_boot=2000, alpha=0.05, stat_fn=np.mean, seed=123):
    """
    Bootstrap CI for the difference between two samples (a - b).
    Properly resamples both a and b to account for uncertainty in both.

    Args:
        a, b: Two samples to compare
        n_boot: Number of bootstrap resamples
        alpha: Significance level for CI
        stat_fn: Statistic function to apply (default: np.mean)
        seed: Random seed

    Returns:
        Tuple of (ci_low, ci_high) for the difference a - b
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(a)
    b = np.asarray(b)
    boots = []
    for _ in range(n_boot):
        a_sample = rng.choice(a, size=len(a), replace=True)
        b_sample = rng.choice(b, size=len(b), replace=True)
        boots.append(stat_fn(a_sample) - stat_fn(b_sample))
    boots = np.array(boots)
    lo = np.percentile(boots, 100*(alpha/2))
    hi = np.percentile(boots, 100*(1-alpha/2))
    return float(lo), float(hi)

def permutation_test(a, b, n_perm=10000, stat_fn=np.mean, seed=123):
    rng = np.random.default_rng(seed)
    a = np.asarray(a)
    b = np.asarray(b)
    obs = stat_fn(a) - stat_fn(b)
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        a_s = pooled[:len(a)]
        b_s = pooled[len(a):]
        diff = stat_fn(a_s) - stat_fn(b_s)
        if abs(diff) >= abs(obs):
            count += 1
    p = (count + 1) / (n_perm + 1)
    return float(p), float(obs)

def cliffs_delta(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    n1, n2 = len(a), len(b)
    greater = 0
    lesser = 0
    for x in a:
        greater += np.sum(x > b)
        lesser  += np.sum(x < b)
    delta = (greater - lesser) / (n1 * n2)
    return float(delta)


def _normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def mann_whitney_u(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        raise ValueError("Samples must be non-empty for Mann-Whitney U test")

    combined = np.concatenate([a, b])
    ranks = _rankdata(combined)
    r1 = ranks[:n1]
    r2 = ranks[n1:]

    u1 = r1.sum() - n1 * (n1 + 1) / 2.0
    u2 = r2.sum() - n2 * (n2 + 1) / 2.0
    u = min(u1, u2)

    mean_u = n1 * n2 / 2.0
    total = n1 + n2
    tie_counts = np.array([cnt for cnt in np.unique(combined, return_counts=True)[1] if cnt > 1], dtype=float)
    tie_term = tie_counts * (tie_counts ** 2 - 1.0)
    tie_correction = tie_term.sum() / (total * (total - 1)) if total > 1 else 0.0
    var_u = n1 * n2 / 12.0 * ((total + 1) - tie_correction)

    if var_u == 0:
        return float(u), 1.0

    z = (u - mean_u) / math.sqrt(var_u)
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return float(u), float(p)


def wilcoxon_signed_rank(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Wilcoxon signed-rank requires paired samples of equal length")

    diff = x - y
    mask = diff != 0
    diff = diff[mask]
    if diff.size == 0:
        return 0.0, 1.0

    ranks = _rankdata(np.abs(diff))
    w_plus = ranks[diff > 0].sum()
    w_minus = ranks[diff < 0].sum()
    w = min(w_plus, w_minus)

    n = diff.size
    mean_w = n * (n + 1) / 4.0
    tie_counts = np.array([cnt for cnt in np.unique(np.abs(diff), return_counts=True)[1] if cnt > 1], dtype=float)
    tie_correction = tie_counts * (tie_counts + 1) * (2 * tie_counts + 1)
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    if tie_counts.size > 0:
        var_w -= tie_correction.sum() / 48.0

    if var_w == 0:
        return float(w), 1.0

    z = (w - mean_w) / math.sqrt(var_w)
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return float(w), float(p)


def holm_bonferroni_correction(p_values, alpha=0.05):
    """
    Apply Holm-Bonferroni multiple comparison correction.

    Args:
        p_values: List or array of p-values
        alpha: Family-wise error rate (default 0.05)

    Returns:
        List of tuples (original_index, p_value, threshold, is_significant)
    """
    p_values = np.asarray(p_values)
    n = len(p_values)

    # Create list of (index, p-value) and sort by p-value
    indexed_pvals = [(i, p) for i, p in enumerate(p_values)]
    indexed_pvals.sort(key=lambda x: x[1])

    results = []
    for rank, (original_idx, p_val) in enumerate(indexed_pvals):
        # Holm-Bonferroni threshold
        threshold = alpha / (n - rank)
        is_significant = p_val <= threshold
        results.append({
            'original_index': original_idx,
            'p_value': float(p_val),
            'rank': rank + 1,
            'threshold': float(threshold),
            'is_significant': is_significant
        })

        # Stop if we encounter a non-significant result
        if not is_significant:
            # Mark all remaining as non-significant
            for remaining_rank in range(rank + 1, n):
                orig_idx, p = indexed_pvals[remaining_rank]
                results.append({
                    'original_index': orig_idx,
                    'p_value': float(p),
                    'rank': remaining_rank + 1,
                    'threshold': float(alpha / (n - remaining_rank)),
                    'is_significant': False
                })
            break

    # Sort back to original order
    results.sort(key=lambda x: x['original_index'])
    return results


def cliffs_delta_with_ci(a, b, n_boot=2000, alpha=0.05, seed=123):
    """
    Compute Cliff's Delta effect size with bootstrap confidence interval.

    Args:
        a, b: Two samples to compare
        n_boot: Number of bootstrap resamples
        alpha: Significance level for CI
        seed: Random seed

    Returns:
        Tuple of (delta, ci_low, ci_high, interpretation)
    """
    delta = cliffs_delta(a, b)

    # Bootstrap CI
    rng = np.random.default_rng(seed)
    a = np.asarray(a)
    b = np.asarray(b)

    boot_deltas = []
    for _ in range(n_boot):
        a_sample = rng.choice(a, size=len(a), replace=True)
        b_sample = rng.choice(b, size=len(b), replace=True)
        boot_deltas.append(cliffs_delta(a_sample, b_sample))

    boot_deltas = np.array(boot_deltas)
    ci_low = np.percentile(boot_deltas, 100 * (alpha / 2))
    ci_high = np.percentile(boot_deltas, 100 * (1 - alpha / 2))

    # Interpretation based on thresholds
    abs_delta = abs(delta)
    if abs_delta < 0.147:
        interpretation = "negligible"
    elif abs_delta < 0.33:
        interpretation = "small"
    elif abs_delta < 0.474:
        interpretation = "medium"
    else:
        interpretation = "large"

    return float(delta), float(ci_low), float(ci_high), interpretation


def cohens_d(a, b):
    """
    Compute Cohen's d effect size.

    Args:
        a, b: Two samples

    Returns:
        Cohen's d value
    """
    a = np.asarray(a)
    b = np.asarray(b)

    mean_a = np.mean(a)
    mean_b = np.mean(b)

    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)

    n_a = len(a)
    n_b = len(b)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))

    if pooled_std == 0:
        return 0.0

    d = (mean_a - mean_b) / pooled_std
    return float(d)
