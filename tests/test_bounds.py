import numpy as np

from swarmethics.algos import random_search_step
from swarmethics.hierarchy import clamp01, generate_hierarchy


def test_clamp_bounds():
    x = np.array([-0.5, 0.5, 1.5])
    y = clamp01(x)
    assert y.min() >= 0.0 and y.max() <= 1.0


def test_random_search_bounds():
    h = generate_hierarchy(2, 2, 2, 5, seed=123)
    cfg = {"sigma": 0.5, "proposal": "gaussian", "restarts": 2}
    random_search_step(h, cfg, no_country_weights=False)
    assert h.dept_vecs.min() >= 0.0
    assert h.dept_vecs.max() <= 1.0
