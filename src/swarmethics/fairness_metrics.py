"""
Decision-level fairness metrics: Demographic Parity (DP) and Equalized Odds (EO).
Addresses reviewer feedback about decision-level fairness evaluation.
"""

from typing import Tuple

import numpy as np


def generate_synthetic_admissions(
    n_applicants: int,
    compliance_score: float,
    sensitive_ratio: float = 0.5,
    base_qualification_rate: float = 0.6,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic admissions data with protected attributes.

    Args:
        n_applicants: Number of applicants
        compliance_score: Overall fairness compliance [0, 1]
        sensitive_ratio: Fraction of protected group
        base_qualification_rate: Base qualification probability
        seed: Random seed

    Returns:
        (sensitive_attr, true_labels, decisions)
        - sensitive_attr: Binary protected attribute (0/1)
        - true_labels: Ground truth qualification (0/1)
        - decisions: Admission decisions (0/1)
    """
    rng = np.random.default_rng(seed)

    # Generate sensitive attribute (e.g., 0=majority, 1=minority)
    sensitive_attr = (rng.random(n_applicants) < sensitive_ratio).astype(int)

    # Generate true qualifications (correlated with but not determined by group)
    qual_prob = np.where(
        sensitive_attr == 1,
        base_qualification_rate * 0.9,  # Slight disadvantage in preparation
        base_qualification_rate * 1.05
    )
    qual_prob = np.clip(qual_prob, 0, 1)
    true_labels = (rng.random(n_applicants) < qual_prob).astype(int)

    # Generate decisions (biased by compliance_score)
    # Higher compliance = less disparate impact
    bias_factor = 1.0 - compliance_score  # [0, 1], 0 = fully fair

    # Decision probability depends on qualification + bias
    decision_prob = np.where(
        true_labels == 1,
        0.85 + 0.10 * compliance_score,  # Accept qualified
        0.05 - 0.02 * compliance_score   # Reject unqualified
    )

    # Add bias against protected group
    bias_penalty = np.where(sensitive_attr == 1, bias_factor * 0.3, 0.0)
    decision_prob = np.clip(decision_prob - bias_penalty, 0, 1)

    decisions = (rng.random(n_applicants) < decision_prob).astype(int)

    return sensitive_attr, true_labels, decisions


def demographic_parity(
    sensitive_attr: np.ndarray,
    decisions: np.ndarray,
    eps: float = 1e-6
) -> float:
    """
    Compute demographic parity violation (ΔDP).

    ΔDP = |P(D=1|A=0) - P(D=1|A=1)|

    Perfect fairness: ΔDP = 0

    Args:
        sensitive_attr: Binary protected attribute
        decisions: Binary decisions
        eps: Smoothing constant

    Returns:
        ΔDP ∈ [0, 1]
    """
    # Compute selection rates per group
    group_0 = sensitive_attr == 0
    group_1 = sensitive_attr == 1

    rate_0 = decisions[group_0].mean() if group_0.sum() > 0 else 0.0
    rate_1 = decisions[group_1].mean() if group_1.sum() > 0 else 0.0

    return abs(rate_0 - rate_1)


def equalized_odds(
    sensitive_attr: np.ndarray,
    true_labels: np.ndarray,
    decisions: np.ndarray,
    eps: float = 1e-6
) -> float:
    """
    Compute equalized odds violation (ΔEO).

    ΔEO = max(ΔTPR, ΔFPR)
    where:
        ΔTPR = |P(D=1|Y=1,A=0) - P(D=1|Y=1,A=1)|  (true positive rate gap)
        ΔFPR = |P(D=1|Y=0,A=0) - P(D=1|Y=0,A=1)|  (false positive rate gap)

    Perfect fairness: ΔEO = 0

    Args:
        sensitive_attr: Binary protected attribute
        true_labels: Ground truth labels
        decisions: Binary decisions
        eps: Smoothing constant

    Returns:
        ΔEO ∈ [0, 1]
    """
    # Compute TPR per group
    pos_0 = (sensitive_attr == 0) & (true_labels == 1)
    pos_1 = (sensitive_attr == 1) & (true_labels == 1)

    tpr_0 = decisions[pos_0].mean() if pos_0.sum() > 0 else 0.0
    tpr_1 = decisions[pos_1].mean() if pos_1.sum() > 0 else 0.0
    delta_tpr = abs(tpr_0 - tpr_1)

    # Compute FPR per group
    neg_0 = (sensitive_attr == 0) & (true_labels == 0)
    neg_1 = (sensitive_attr == 1) & (true_labels == 0)

    fpr_0 = decisions[neg_0].mean() if neg_0.sum() > 0 else 0.0
    fpr_1 = decisions[neg_1].mean() if neg_1.sum() > 0 else 0.0
    delta_fpr = abs(fpr_0 - fpr_1)

    return max(delta_tpr, delta_fpr)


def evaluate_fairness_metrics(
    compliance_scores: np.ndarray,
    n_applicants: int = 1000,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate ΔDP and ΔEO for an array of compliance scores.

    Args:
        compliance_scores: Array of compliance values [0, 1]
        n_applicants: Applicants per scenario
        seed: Random seed base

    Returns:
        (delta_dp, delta_eo) arrays matching compliance_scores shape
    """
    flat_scores = compliance_scores.flatten()
    n = len(flat_scores)

    delta_dp = np.zeros(n)
    delta_eo = np.zeros(n)

    for i, score in enumerate(flat_scores):
        sens, labels, decisions = generate_synthetic_admissions(
            n_applicants=n_applicants,
            compliance_score=score,
            seed=seed + i
        )
        delta_dp[i] = demographic_parity(sens, decisions)
        delta_eo[i] = equalized_odds(sens, labels, decisions)

    return delta_dp.reshape(compliance_scores.shape), delta_eo.reshape(compliance_scores.shape)


def fairness_summary(
    compliance_scores: np.ndarray,
    n_applicants: int = 1000,
    seed: int = 42
) -> dict:
    """
    Compute summary statistics for fairness metrics.

    Args:
        compliance_scores: Compliance values [0, 1]
        n_applicants: Applicants per scenario
        seed: Random seed

    Returns:
        Dictionary with mean/std/max for ΔDP and ΔEO
    """
    delta_dp, delta_eo = evaluate_fairness_metrics(
        compliance_scores, n_applicants, seed
    )

    return {
        "delta_dp_mean": float(delta_dp.mean()),
        "delta_dp_std": float(delta_dp.std()),
        "delta_dp_max": float(delta_dp.max()),
        "delta_eo_mean": float(delta_eo.mean()),
        "delta_eo_std": float(delta_eo.std()),
        "delta_eo_max": float(delta_eo.max()),
    }
