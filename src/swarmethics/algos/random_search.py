import numpy as np

from ..fitness import fitness_dept
from ..hierarchy import Hierarchy, clamp01


def _propose(current, cfg):
    mode = cfg.get('proposal', 'gaussian')
    if mode == 'uniform':
        return np.random.rand(*current.shape)
    sigma = cfg.get('sigma', 0.2)
    return clamp01(current + np.random.normal(0.0, sigma, size=current.shape))


def _evaluate(proposal, h: Hierarchy, no_country_weights: bool):
    if no_country_weights:
        return proposal.mean(axis=3)
    weights = h.country_weights[:, None, None, :]
    return (proposal * weights).sum(axis=3)


def random_search_step(h: Hierarchy, cfg: dict, no_country_weights: bool = False):
    current_fit = fitness_dept(h, no_country_weights=no_country_weights)
    best_vecs = h.dept_vecs.copy()
    best_fit = current_fit.copy()
    restarts = max(1, int(cfg.get('restarts', 1)))
    accept_tie = bool(cfg.get('accept_tie', False))

    for _ in range(restarts):
        proposal = _propose(h.dept_vecs, cfg)
        prop_fit = _evaluate(proposal, h, no_country_weights=no_country_weights)
        better_mask = prop_fit > best_fit
        if accept_tie:
            better_mask |= np.isclose(prop_fit, best_fit)
        best_vecs = np.where(better_mask[..., None], proposal, best_vecs)
        best_fit = np.where(better_mask, prop_fit, best_fit)

    improved = best_fit > current_fit
    if accept_tie:
        improved |= np.isclose(best_fit, current_fit)
    h.dept_vecs = np.where(improved[..., None], best_vecs, h.dept_vecs)
    h.dept_vels[improved] = 0.0
    h.pbest[improved] = h.dept_vecs[improved]
    h.pbest_fit[improved] = best_fit[improved]
