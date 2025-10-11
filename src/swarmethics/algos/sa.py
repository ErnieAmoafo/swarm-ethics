import math

import numpy as np

from ..fitness import fitness_dept
from ..hierarchy import Hierarchy, clamp01


def local_mutation(x, sigma=0.1): return clamp01(x + np.random.normal(0, sigma, size=x.shape))

def sa_step(h: Hierarchy, T: float, step: float, no_country_weights=False):
    fit = fitness_dept(h, no_country_weights=no_country_weights)
    for c in range(h.C):
        for u in range(h.U_per_C):
            for d in range(h.D_per_U):
                cur = h.dept_vecs[c,u,d]
                cur_fit = fit[c,u,d]
                prop = local_mutation(cur, sigma=step)
                prop_fit = prop @ h.country_weights[c] if not no_country_weights else prop.mean()
                if prop_fit >= cur_fit or np.random.rand() < math.exp((prop_fit-cur_fit)/max(T,1e-6)):
                    h.dept_vecs[c,u,d]=prop
                    fit[c,u,d]=prop_fit
