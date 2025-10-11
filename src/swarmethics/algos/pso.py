"""
Particle Swarm Optimization (PSO) algorithm implementation.

Note on RNG:
    This module uses legacy np.random global state (np.random.rand(), etc.)
    for historical compatibility. For reproducibility, ensure np.random.seed()
    is called before running experiments, or use swarmethics.seed_all() to
    seed both global and Generator-based RNGs.

    Future versions should accept a np.random.Generator parameter to eliminate
    global state dependency.
"""
import numpy as np

from ..fitness import country_bests, fitness_dept, global_best
from ..hierarchy import Hierarchy, clamp01


def _param_range(key, pso_cfg, overrides):
    override_range = (overrides or {}).get(f"{key}_range")
    cfg_range = pso_cfg.get(f"{key}_range")
    if override_range is not None:
        return override_range
    if cfg_range is not None:
        return cfg_range
    base = pso_cfg[key]
    return [base, base]


def sample_hetero_params(h: Hierarchy, pso_cfg: dict, overrides=None):
    hetero = (overrides or {}).get("hetero", pso_cfg.get("hetero", False))
    drift_rate = (overrides or {}).get("drift_rate", pso_cfg.get("drift_rate", 0.0))
    beta_cfg = (overrides or {}).get("hetero_beta", pso_cfg.get("hetero_beta"))
    C, U, D = h.C, h.U_per_C, h.D_per_U

    def draw(key):
        lo, hi = _param_range(key, pso_cfg, overrides)
        lo = float(lo)
        hi = float(hi)
        if not hetero:
            return np.full((C, U, D), pso_cfg[key])
        if key == "lr" and beta_cfg:
            alpha = beta_cfg.get("alpha", 2.0)
            beta_param = beta_cfg.get("beta", 5.0)
            samples = np.random.beta(alpha, beta_param, size=(C, U, D))
            if hi != lo:
                return lo + (hi - lo) * samples
            # When lo == hi (no range), return constant lr instead of scaling beta samples
            return np.full((C, U, D), lo)
        if hi == lo:
            return np.full((C, U, D), lo)
        return np.random.uniform(lo, hi, size=(C, U, D))

    omega = draw("omega")
    c1 = draw("c1")
    c2 = draw("c2")
    lr = draw("lr")
    return omega, c1, c2, lr, drift_rate


def resolve_ablations(ablations):
    if ablations is None:
        ablations = {}
    micro_only = bool(ablations.get("micro_only"))
    meso_only = bool(ablations.get("meso_only"))
    macro_only = bool(ablations.get("macro_only"))
    active = sum([micro_only, meso_only, macro_only])
    if active > 1:
        raise ValueError("Only one of micro_only/meso_only/macro_only can be enabled at once")
    return micro_only, meso_only, macro_only


def pso_step(
    h: Hierarchy,
    pso_cfg: dict,
    no_global_vector: bool = False,
    ablations=None,
    overrides=None,
    no_country_weights: bool = False,
):
    fit = fitness_dept(h, no_country_weights=no_country_weights)
    improved = fit > h.pbest_fit
    h.pbest[improved] = h.dept_vecs[improved]
    h.pbest_fit[improved] = fit[improved]

    gvec, _, _ = global_best(h, fit)
    cbest, _ = country_bests(h, fit)
    omega, c1, c2, lr, drift = sample_hetero_params(h, pso_cfg, overrides)
    C, U, D, d = h.C, h.U_per_C, h.D_per_U, h.dims
    r1 = np.random.rand(C, U, D, d)
    r2 = np.random.rand(C, U, D, d)

    micro_only, meso_only, macro_only = resolve_ablations(ablations)

    social = np.zeros((C, U, D, d))
    if not micro_only:
        for c in range(C):
            if macro_only:
                target = gvec
            else:
                if no_global_vector or meso_only:
                    target = cbest[c]
                else:
                    target = 0.7 * cbest[c] + 0.3 * gvec
            social[c] = target - h.dept_vecs[c]

    cognitive = np.zeros_like(h.dept_vecs)
    if not (meso_only or macro_only):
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
