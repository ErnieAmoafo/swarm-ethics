import numpy as np

from .hierarchy import Hierarchy


def fitness_dept(h:Hierarchy, no_country_weights: bool=False) -> np.ndarray:
    if no_country_weights:
        return h.dept_vecs.mean(axis=3)
    W = h.country_weights[:,None,None,:]
    return (h.dept_vecs*W).sum(axis=3)

def global_best(h:Hierarchy, fit):
    idx = np.unravel_index(np.argmax(fit), fit.shape)
    return h.dept_vecs[idx], float(fit[idx]), idx

def country_bests(h:Hierarchy, fit):
    C = h.C
    bests = np.zeros((C, h.dims))
    bestf = np.zeros((C,))
    for c in range(C):
        sub = fit[c]
        idx = np.unravel_index(np.argmax(sub), sub.shape)
        bests[c] = h.dept_vecs[c, idx[0], idx[1]]
        bestf[c] = sub[idx]
    return bests, bestf
