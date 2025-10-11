import numpy as np

from ..hierarchy import Hierarchy, clamp01


def local_mutation(x, sigma=0.1):
    return clamp01(x + np.random.normal(0, sigma, size=x.shape))


def _objective_values(pop: np.ndarray, weights: np.ndarray, no_country_weights: bool) -> tuple[np.ndarray, np.ndarray]:
    if no_country_weights:
        wfit = pop.mean(axis=1)
    else:
        wfit = pop @ weights
    fairness = -np.var(pop, axis=1)
    return wfit, fairness

def nondom_sort(F):
    N=len(F)
    S=[set() for _ in range(N)]
    n=np.zeros(N,dtype=int)
    rank=np.zeros(N,dtype=int)
    fronts=[[]]
    def dom(i,j): return (F[i,0]>=F[j,0] and F[i,1]>=F[j,1]) and (F[i,0]>F[j,0] or F[i,1]>F[j,1])
    for i in range(N):
        for j in range(N):
            if i==j: continue
            if dom(i,j): S[i].add(j)
            elif dom(j,i): n[i]+=1
        if n[i]==0:
            rank[i]=0
            fronts[0].append(i)
    i=0
    while fronts[i]:
        Q=[]
        for p in fronts[i]:
            for q in S[p]:
                n[q]-=1
                if n[q]==0:
                    rank[q]=i+1
                    Q.append(q)
        i+=1
        fronts.append(Q)
    if not fronts[-1]:
        fronts=fronts[:-1]
    return fronts, rank

def crowding_distance(F, front):
    N=len(front)
    D=np.zeros(N)
    if N==0:
        return D
    for m in range(F.shape[1]):
        idx=np.argsort(F[front,m])
        D[idx[0]]=D[idx[-1]]=np.inf
        fmin,fmax=F[front,m][idx[0]],F[front,m][idx[-1]]
        if fmax-fmin<1e-12: continue
        for i in range(1,N-1):
            D[idx[i]] += (F[front,m][idx[i+1]]-F[front,m][idx[i-1]])/(fmax-fmin)
    return D

def nsga2_step(h: Hierarchy, cfg: dict, no_country_weights=False):
    for c in range(h.C):
        pop = h.dept_vecs[c].reshape(-1, h.dims)
        N=len(pop)
        wfit, fairness = _objective_values(pop, h.country_weights[c], no_country_weights)
        F = np.stack([wfit, fairness], axis=1)
        off=[]
        for _ in range(N):
            i,j=np.random.randint(0,N),np.random.randint(0,N)
            child=pop[i].copy()
            if np.random.rand()<cfg["cx_prob"]:
                mask=np.random.rand(h.dims)<0.5
                child[mask]=pop[j][mask]
            if np.random.rand()<cfg["mut_prob"]:
                child=local_mutation(child, sigma=cfg["mut_sigma"])
            off.append(child)
        comb=np.vstack([pop,np.array(off)])
        w2, fairness2 = _objective_values(comb, h.country_weights[c], no_country_weights)
        F2=np.stack([w2, fairness2], axis=1)
        fronts, _ = nondom_sort(F2)
        selected=[]
        for front in fronts:
            if len(selected)+len(front)<=N: selected+=front
            else:
                D=crowding_distance(F2, front)
                order=np.argsort(-D)
                need=N-len(selected)
                selected += [front[i] for i in order[:need]]
                break
        h.dept_vecs[c]=comb[selected].reshape(h.U_per_C,h.D_per_U,h.dims)
