from ..hierarchy import Hierarchy, agg_country, agg_university, clamp01


def consensus_step(h: Hierarchy, lamb_uni: float, lamb_country: float):
    Umean = agg_university(h)
    Cmean = agg_country(h)
    for c in range(h.C):
        for u in range(h.U_per_C):
            for d in range(h.D_per_U):
                x=h.dept_vecs[c,u,d]
                x = (1-lamb_uni-lamb_country)*x + lamb_uni*Umean[c,u] + lamb_country*Cmean[c]
                h.dept_vecs[c,u,d]=clamp01(x)

def fj_consensus_step(h: Hierarchy, stubbornness=0.2, lamb_uni=0.5, lamb_country=0.2, x0=None):
    if x0 is None:
        if not hasattr(h, "_fj_x0"):
            h._fj_x0 = h.dept_vecs.copy()
        x0 = h._fj_x0
    Umean = agg_university(h)
    Cmean = agg_country(h)
    for c in range(h.C):
        for u in range(h.U_per_C):
            for d in range(h.D_per_U):
                x = h.dept_vecs[c,u,d]
                x_cons = (1-lamb_uni-lamb_country)*x + lamb_uni*Umean[c,u] + lamb_country*Cmean[c]
                x_next = (1.0 - stubbornness)*x_cons + stubbornness*x0[c,u,d]
                h.dept_vecs[c,u,d] = clamp01(x_next)
