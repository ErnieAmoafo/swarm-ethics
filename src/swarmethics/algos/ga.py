import numpy as np

from ..hierarchy import Hierarchy, clamp01


def local_mutation(x, sigma=0.1): return clamp01(x + np.random.normal(0, sigma, size=x.shape))

def tournament_select(pop, fits, k=3):
    idxs = np.random.choice(len(pop), k, replace=False)
    best = idxs[np.argmax(fits[idxs])]
    return pop[best].copy()

def ga_step(h: Hierarchy, cfg: dict, no_country_weights=False):
    for c in range(h.C):
        pop = h.dept_vecs[c].reshape(-1, h.dims)
        fits = pop @ h.country_weights[c] if not no_country_weights else pop.mean(axis=1)
        N=len(pop)
        off=[]
        for _ in range(N):
            p1=tournament_select(pop,fits,cfg["tournament_k"])
            p2=tournament_select(pop,fits,cfg["tournament_k"])
            child=p1.copy()
            if np.random.rand()<cfg["cx_prob"]:
                mask=np.random.rand(h.dims)<0.5
                child[mask]=p2[mask]
            if np.random.rand()<cfg["mut_prob"]:
                child=local_mutation(child,sigma=cfg["mut_sigma"])
            off.append(child)
        h.dept_vecs[c]=np.array(off).reshape(h.U_per_C,h.D_per_U,h.dims)
