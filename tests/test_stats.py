import numpy as np

from swarmethics.stats import mann_whitney_u, wilcoxon_signed_rank


def test_mann_whitney_u_rejects_identical_ordering():
    a = np.arange(10)
    b = np.arange(10) + 10
    u, p = mann_whitney_u(a, b)
    assert u == 0
    assert p < 0.001


def test_wilcoxon_signed_rank_symmetry():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.1, 1.9, 2.8, 4.2])
    w, p = wilcoxon_signed_rank(x, y)
    assert 0 <= w <= 6
    assert 0.0 <= p <= 1.0

    w_back, p_back = wilcoxon_signed_rank(y, x)
    assert w == w_back
    assert abs(p - p_back) < 1e-9
