import numpy as np

from ..fitness import country_bests, fitness_dept
from ..hierarchy import Hierarchy, clamp01
from .pso import resolve_ablations, sample_hetero_params


def rg_pso_step(
    h: Hierarchy,
    pso_cfg: dict,
    alpha: float = 0.35,
    ablations=None,
    overrides=None,
    no_country_weights=False,
):
    fit = fitness_dept(h, no_country_weights=no_country_weights)
    improved = fit > h.pbest_fit
    h.pbest[improved] = h.dept_vecs[improved]
    h.pbest_fit[improved] = fit[improved]

    cbest, _ = country_bests(h, fit)
    blended = h.rg_graph @ cbest

    omega, c1, c2, lr, drift = sample_hetero_params(h, pso_cfg, overrides)
    C, U, D, d = h.C, h.U_per_C, h.D_per_U, h.dims
    r1 = np.random.rand(C, U, D, d)
    r2 = np.random.rand(C, U, D, d)

    micro_only, meso_only, macro_only = resolve_ablations(ablations)
    social = np.zeros((C, U, D, d))
    if not micro_only:
        for c in range(C):
            if macro_only:
                target = blended[c]
            elif meso_only:
                target = cbest[c]
            else:
                target = (1.0 - alpha) * cbest[c] + alpha * blended[c]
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
