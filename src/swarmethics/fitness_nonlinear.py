"""
Nonlinear fitness functions for enhanced governance experiments.
Addresses reviewer feedback about objective complexity.
"""

import numpy as np

from .hierarchy import Hierarchy


def fitness_tanh_nonlinear(
    h: Hierarchy,
    beta: float = 2.0,
    lambda_cost: float = 0.0,
    prev_vecs: np.ndarray = None,
    no_country_weights: bool = False
) -> np.ndarray:
    """
    Nonlinear fitness using tanh saturation.

    f(x) = w · tanh(β * x) - λ ||x_t - x_{t-1}||_1

    Args:
        h: Hierarchy instance
        beta: Saturation steepness (default 2.0, range [1.5, 3])
        lambda_cost: L1 cost penalty
        prev_vecs: Previous compliance vectors for cost regularization
        no_country_weights: If True, use uniform weights

    Returns:
        Fitness array of shape (C, U, D)
    """
    C, U, D, d = h.C, h.U_per_C, h.D_per_U, h.dims

    # Apply nonlinear saturation
    x_tanh = np.tanh(beta * h.dept_vecs)  # (C, U, D, d)

    # Compute base fitness
    if no_country_weights:
        base_fit = x_tanh.mean(axis=3)  # (C, U, D)
    else:
        W = h.country_weights[:, None, None, :]  # (C, 1, 1, d)
        base_fit = (x_tanh * W).sum(axis=3)  # (C, U, D)

    # Add cost regularization if enabled
    if lambda_cost > 0 and prev_vecs is not None:
        delta = np.abs(h.dept_vecs - prev_vecs).sum(axis=3)  # (C, U, D)
        return base_fit - lambda_cost * delta

    return base_fit


def fitness_min_operator(
    h: Hierarchy,
    lambda_cost: float = 0.0,
    prev_vecs: np.ndarray = None,
    no_country_weights: bool = False
) -> np.ndarray:
    """
    Lexicographic fitness using min operator (must-hit all pillars).

    f(x) = min_k(x_k) - λ ||x_t - x_{t-1}||_1

    Forces balanced compliance across all dimensions.

    Args:
        h: Hierarchy instance
        lambda_cost: L1 cost penalty
        prev_vecs: Previous compliance vectors for cost regularization
        no_country_weights: Ignored for min-operator (applies to all dims equally)

    Returns:
        Fitness array of shape (C, U, D)
    """
    # Take minimum across all compliance dimensions
    base_fit = h.dept_vecs.min(axis=3)  # (C, U, D)

    # Add cost regularization if enabled
    if lambda_cost > 0 and prev_vecs is not None:
        delta = np.abs(h.dept_vecs - prev_vecs).sum(axis=3)  # (C, U, D)
        return base_fit - lambda_cost * delta

    return base_fit


def fitness_combined_metrics(
    h: Hierarchy,
    alpha_tanh: float = 0.5,
    beta: float = 2.0,
    lambda_cost: float = 0.0,
    prev_vecs: np.ndarray = None,
    no_country_weights: bool = False
) -> np.ndarray:
    """
    Combined fitness: (1-α) * tanh + α * min

    Balances saturation with lexicographic constraints.

    Args:
        h: Hierarchy instance
        alpha_tanh: Blend parameter [0, 1]
        beta: Tanh steepness
        lambda_cost: L1 cost penalty
        prev_vecs: Previous compliance vectors
        no_country_weights: Use uniform weights

    Returns:
        Fitness array of shape (C, U, D)
    """
    fit_tanh = fitness_tanh_nonlinear(
        h, beta=beta, lambda_cost=0, prev_vecs=None,
        no_country_weights=no_country_weights
    )

    fit_min = fitness_min_operator(
        h, lambda_cost=0, prev_vecs=None,
        no_country_weights=no_country_weights
    )

    base_fit = (1 - alpha_tanh) * fit_tanh + alpha_tanh * fit_min

    # Add cost regularization if enabled
    if lambda_cost > 0 and prev_vecs is not None:
        delta = np.abs(h.dept_vecs - prev_vecs).sum(axis=3)  # (C, U, D)
        return base_fit - lambda_cost * delta

    return base_fit
