import json
from dataclasses import dataclass

import numpy as np


@dataclass
class Hierarchy:
    C: int
    U_per_C: int
    D_per_U: int
    dims: int
    dept_vecs: np.ndarray
    dept_vels: np.ndarray
    pbest: np.ndarray
    pbest_fit: np.ndarray
    country_weights: np.ndarray
    rg_graph: np.ndarray


def normalize_rows(x, eps=1e-9):
    s = x.sum(axis=1, keepdims=True) + eps
    return x / s


def load_reg_graph(path, expected_size):
    with open(path) as f:
        data = json.load(f)
    arr = np.array(data, dtype=float)
    if arr.shape != (expected_size, expected_size):
        raise ValueError(
            f"reg_graph shape {arr.shape} does not match expected ({expected_size}, {expected_size})"
        )
    arr = np.clip(arr, 0.0, None)
    return normalize_rows(arr + 1e-6)


def _random_reg_graph(rng, size, density, noise):
    G = np.eye(size)
    for i in range(size):
        for j in range(size):
            if i == j:
                continue
            if rng.random() < density:
                G[i, j] = abs(rng.normal(1.0, noise))
            else:
                G[i, j] = 0.0
    return normalize_rows(G + 1e-6)


def generate_hierarchy(
    C,
    U,
    D,
    dims,
    graph_density=0.8,
    graph_noise=0.05,
    seed=42,
    reg_graph_path=None,
    reg_graph=None,
) -> Hierarchy:
    rng = np.random.default_rng(seed)
    dept_vecs = rng.random((C, U, D, dims))
    dept_vels = np.zeros_like(dept_vecs)
    pbest = dept_vecs.copy()
    # Initialize to -inf so any fitness (including negative) is an improvement initially
    pbest_fit = np.full((C, U, D), -np.inf, dtype=float)
    cw = normalize_rows(rng.random((C, dims)))

    if reg_graph is None and reg_graph_path is not None:
        reg_graph = load_reg_graph(reg_graph_path, C)

    if reg_graph is None:
        G = _random_reg_graph(rng, C, graph_density, graph_noise)
    else:
        arr = np.array(reg_graph, dtype=float)
        if arr.shape != (C, C):
            raise ValueError(
                f"reg_graph shape {arr.shape} does not match expected ({C}, {C})"
            )
        arr = np.clip(arr, 0.0, None)
        G = normalize_rows(arr + 1e-6)

    return Hierarchy(C, U, D, dims, dept_vecs, dept_vels, pbest, pbest_fit, cw, G)


def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def agg_university(h: Hierarchy):
    return h.dept_vecs.mean(axis=2)


def agg_country(h: Hierarchy):
    return agg_university(h).mean(axis=1)


def shock_weights(h: Hierarchy, shock_dim: int, magnitude: float = 0.5):
    for c in range(h.C):
        w = h.country_weights[c].copy()
        w[shock_dim] += magnitude
        w = w.clip(1e-6, None)
        h.country_weights[c] = w / w.sum()
