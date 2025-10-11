"""
Tests for nonlinear fitness functions and fairness metrics.
"""

import numpy as np

from swarmethics import (fitness_combined_metrics, fitness_dept,
                         fitness_min_operator, fitness_tanh_nonlinear,
                         generate_hierarchy)
from swarmethics.fairness_metrics import (demographic_parity, equalized_odds,
                                          evaluate_fairness_metrics,
                                          fairness_summary,
                                          generate_synthetic_admissions)


def test_tanh_fitness_shape():
    """Test tanh fitness returns correct shape."""
    h = generate_hierarchy(2, 2, 4, 5, seed=42)
    fit = fitness_tanh_nonlinear(h, beta=2.0)
    assert fit.shape == (2, 2, 4), f"Expected (2,2,4), got {fit.shape}"
    assert fit.min() >= 0.0, "Fitness should be non-negative"
    assert fit.max() <= 1.0, "Fitness should be ≤1 for tanh(beta*x) with x∈[0,1]"


def test_tanh_fitness_saturation():
    """Test that tanh saturates for high compliance."""
    h = generate_hierarchy(2, 2, 4, 5, seed=42)
    h.dept_vecs[:] = 0.99  # High compliance
    fit = fitness_tanh_nonlinear(h, beta=2.0)
    # tanh(2.0 * 0.99) ≈ 0.96
    assert fit.mean() > 0.9, "High compliance should yield high fitness"


def test_min_operator_shape():
    """Test min-operator fitness returns correct shape."""
    h = generate_hierarchy(2, 2, 4, 5, seed=42)
    fit = fitness_min_operator(h)
    assert fit.shape == (2, 2, 4)
    assert fit.min() >= 0.0
    assert fit.max() <= 1.0


def test_min_operator_strictness():
    """Test that min-operator is stricter than mean."""
    h = generate_hierarchy(2, 2, 4, 5, seed=42)
    # Set one dim very low
    h.dept_vecs[0, 0, 0, :] = [0.9, 0.9, 0.9, 0.9, 0.1]
    fit_min = fitness_min_operator(h)[0, 0, 0]
    fit_mean = fitness_dept(h)[0, 0, 0]
    assert fit_min < fit_mean, "Min should be lower than mean when dims are uneven"
    assert abs(fit_min - 0.1) < 0.01, "Min should be ≈0.1"


def test_combined_fitness():
    """Test combined tanh + min operator."""
    h = generate_hierarchy(2, 2, 4, 5, seed=42)
    fit_combined = fitness_combined_metrics(h, alpha_tanh=0.5, beta=2.0)
    assert fit_combined.shape == (2, 2, 4)
    assert fit_combined.min() >= 0.0
    assert fit_combined.max() <= 1.0


def test_cost_regularization_nonlinear():
    """Test that cost penalty reduces fitness."""
    h = generate_hierarchy(2, 2, 4, 5, seed=42)
    prev = h.dept_vecs.copy()
    h.dept_vecs += 0.1  # Large change
    h.dept_vecs = np.clip(h.dept_vecs, 0, 1)

    fit_no_cost = fitness_tanh_nonlinear(h, beta=2.0, lambda_cost=0.0)
    fit_with_cost = fitness_tanh_nonlinear(h, beta=2.0, lambda_cost=0.1, prev_vecs=prev)

    assert fit_with_cost.mean() < fit_no_cost.mean(), "Cost penalty should reduce fitness"


def test_synthetic_admissions_shape():
    """Test synthetic admissions generation."""
    sens, labels, decisions = generate_synthetic_admissions(
        n_applicants=1000, compliance_score=0.8, seed=42
    )
    assert sens.shape == (1000,)
    assert labels.shape == (1000,)
    assert decisions.shape == (1000,)
    assert set(sens).issubset({0, 1})
    assert set(labels).issubset({0, 1})
    assert set(decisions).issubset({0, 1})


def test_demographic_parity_perfect():
    """Test ΔDP = 0 for perfectly fair decisions."""
    n = 1000
    sens = np.random.randint(0, 2, size=n)
    decisions = np.random.randint(0, 2, size=n)  # Random, independent of sens
    dp = demographic_parity(sens, decisions)
    # With large n, ΔDP should be small (not exactly 0 due to randomness)
    assert dp < 0.1, f"Random decisions should have low ΔDP, got {dp}"


def test_equalized_odds_perfect():
    """Test ΔEO for fair decisions."""
    n = 1000
    sens = np.random.randint(0, 2, size=n)
    labels = np.random.randint(0, 2, size=n)
    decisions = labels.copy()  # Perfect predictor, no group bias
    eo = equalized_odds(sens, labels, decisions)
    # Perfect predictor should have ΔEO ≈ 0
    assert eo < 0.1, f"Perfect predictor should have low ΔEO, got {eo}"


def test_evaluate_fairness_metrics():
    """Test batch evaluation of fairness metrics."""
    compliance_scores = np.array([[0.5, 0.7], [0.8, 0.9]])
    delta_dp, delta_eo = evaluate_fairness_metrics(compliance_scores, n_applicants=500, seed=42)
    assert delta_dp.shape == (2, 2)
    assert delta_eo.shape == (2, 2)
    assert (delta_dp >= 0).all()
    assert (delta_eo >= 0).all()
    # Higher compliance should generally correlate with lower ΔDP/ΔEO
    # (though not guaranteed due to randomness)


def test_fairness_summary():
    """Test fairness summary statistics."""
    compliance_scores = np.random.uniform(0.5, 1.0, size=(3, 3))
    summary = fairness_summary(compliance_scores, n_applicants=500, seed=42)
    assert "delta_dp_mean" in summary
    assert "delta_eo_mean" in summary
    assert summary["delta_dp_mean"] >= 0
    assert summary["delta_eo_mean"] >= 0
    assert summary["delta_dp_max"] >= summary["delta_dp_mean"]
    assert summary["delta_eo_max"] >= summary["delta_eo_mean"]
