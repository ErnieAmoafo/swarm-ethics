import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from swarmethics.algos import (consensus_step, fj_consensus_step, ga_step,
                               nsga2_step, pso_step, random_search_step,
                               rg_pso_step, sa_step, static_step)
from swarmethics.hierarchy import generate_hierarchy, shock_weights
from swarmethics.io import append_summary, save_history
from swarmethics.metrics import (compute_convergence_time, metrics,
                                 recovery_time)


def set_seed(seed:int): np.random.seed(seed)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', type=str, default='pso')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--scale', type=str, default='M')
    ap.add_argument('--config', type=str, default='configs/base.yaml')
    ap.add_argument('--scales', type=str, default='configs/scales.yaml')
    ap.add_argument('--out', type=str, default='results/demo')
    ap.add_argument('--no-country-weights', action='store_true')
    ap.add_argument('--hetero', action='store_true')
    ap.add_argument('--drift-rate', type=float, default=None)
    ap.add_argument('--reg-graph', type=str, default=None)
    ap.add_argument('--ablations', nargs='*', default=[])
    ap.add_argument('--save-final', type=str, default=None,
                    help='Optional path to JSON file capturing final compliance vectors')
    args = ap.parse_args()

    with open(args.config) as f: cfg = yaml.safe_load(f)
    with open(args.scales) as f: scales = yaml.safe_load(f)
    sc = scales.get(args.scale, scales['M'])
    cfg.update(sc)
    cfg['algo'] = args.algo
    cfg.setdefault('ablations', {})
    cfg.setdefault('random_search', {})
    dim_names = cfg.get('dimension_names')
    if not dim_names or len(dim_names) != cfg['dims']:
        dim_names = [f'dim_{i}' for i in range(cfg['dims'])]
        cfg['dimension_names'] = dim_names

    if args.hetero:
        cfg['pso']['hetero'] = True
    if args.drift_rate is not None:
        cfg['pso']['drift_rate'] = args.drift_rate
    if args.ablations:
        ab_keys = set(args.ablations)
        for key in cfg.get('ablations', {}):
            cfg['ablations'][key] = key in ab_keys
    if args.reg_graph:
        cfg['reg_graph_path'] = args.reg_graph

    set_seed(args.seed)
    h = generate_hierarchy(
        cfg['countries'],
        cfg['universities_per_country'],
        cfg['departments_per_university'],
        cfg['dims'],
        cfg['graph_density'],
        cfg['graph_noise'],
        args.seed,
        reg_graph_path=cfg.get('reg_graph_path')
    )

    history = []
    T = cfg['sa'].get('T0', 1.0)
    cooling = cfg['sa'].get('cooling', 1.0)
    Tmin = cfg['sa'].get('T_min', 1e-3)
    pso_overrides = cfg.get('hd_pso_overrides') if args.algo=='hd_pso' else (cfg.get('rg_pso_overrides') if args.algo=='rg_pso' else None)
    for t in range(cfg['iterations']):
        if cfg['shock_at'] is not None and t==cfg['shock_at']:
            shock_weights(h, shock_dim=cfg['shock_dim'], magnitude=cfg['shock_magnitude'])
            # Recompute pbest fitness with new objective after shock
            # (pbest_fit was computed with pre-shock weights, now stale)
            if args.no_country_weights:
                h.pbest_fit = h.pbest.mean(axis=3)  # (C, U, D)
            else:
                W = h.country_weights[:, None, None, :]  # (C, 1, 1, dims)
                h.pbest_fit = (h.pbest * W).sum(axis=3)  # (C, U, D)
        if args.algo in ('pso', 'hd_pso'):
            pso_step(
                h,
                cfg['pso'],
                no_global_vector=cfg['ablations'].get('no_global_vector', False),
                ablations=cfg.get('ablations'),
                overrides=pso_overrides,
                no_country_weights=args.no_country_weights,
            )
        elif args.algo == 'rg_pso':
            rg_pso_step(
                h,
                cfg['pso'],
                alpha=cfg['rg_alpha'],
                ablations=cfg.get('ablations'),
                overrides=pso_overrides,
                no_country_weights=args.no_country_weights,
            )
        elif args.algo=='ga':
            ga_step(h, cfg['ga'], no_country_weights=args.no_country_weights)
        elif args.algo=='sa':
            sa_step(h, T, cfg['sa']['step'], no_country_weights=args.no_country_weights)
            T = max(T * cooling, Tmin)
        elif args.algo=='consensus':
            consensus_step(h, cfg['consensus']['lambda_uni'], cfg['consensus']['lambda_country'])
        elif args.algo=='fj_consensus':
            fj_consensus_step(h, stubbornness=0.2, lamb_uni=cfg['consensus']['lambda_uni'], lamb_country=cfg['consensus']['lambda_country'])
        elif args.algo=='nsga2':
            nsga2_step(h, cfg['nsga2'], no_country_weights=args.no_country_weights)
        elif args.algo in ('static', 'static_audit'):
            static_step(h)
        elif args.algo in ('rs', 'random_search'):
            random_search_step(h, cfg['random_search'], no_country_weights=args.no_country_weights)
        else:
            raise ValueError(f'Unknown algo: {args.algo}')
        m = metrics(h, no_country_weights=args.no_country_weights)
        m['iter']=t
        history.append(m)

    hist_df = pd.DataFrame(history)
    os.makedirs(args.out, exist_ok=True)
    hist_path = save_history(hist_df, os.path.join(args.out, 'histories'), args.algo, args.scale, args.seed)
    conv = compute_convergence_time(hist_df, frac=0.95, tail=10)
    recov = recovery_time(hist_df['mean_fitness'].tolist(), cfg['shock_at'], eps=0.95)
    summary = dict(algo=args.algo, seed=args.seed, scale=args.scale,
                   mean_fitness=float(hist_df['mean_fitness'].iloc[-1]),
                   std_fitness=float(hist_df['std_fitness'].iloc[-1]),
                   equity_variance=float(hist_df['equity_variance'].iloc[-1]),
                   equity_theil=float(hist_df['equity_theil'].iloc[-1]),
                   equity_gini=float(hist_df['equity_gini'].iloc[-1]),
                   convergence_iters=None if conv is None else int(conv),
                   recovery_iters=None if recov is None else int(recov))
    sum_csv = os.path.join(args.out, 'summary.csv')
    append_summary(summary, sum_csv)
    print('Saved history:', hist_path)
    print('Updated summary:', sum_csv)

    if args.save_final:
        dept_mean = h.dept_vecs.reshape(-1, h.dims).mean(axis=0)
        country_means = h.dept_vecs.mean(axis=2).mean(axis=1)
        university_means = h.dept_vecs.mean(axis=2)
        final_payload = {
            'algo': args.algo,
            'seed': args.seed,
            'scale': args.scale,
            'dimension_names': dim_names,
            'department_mean': dept_mean.tolist(),
            'country_means': country_means.tolist(),
            'university_means': university_means.tolist(),
            'mean_fitness': summary['mean_fitness'],
            'equity_gini': summary['equity_gini'],
            'convergence_iters': summary['convergence_iters'],
            'recovery_iters': summary['recovery_iters']
        }
        os.makedirs(os.path.dirname(args.save_final), exist_ok=True)
        with open(args.save_final, 'w') as f:
            json.dump(final_payload, f, indent=2)

if __name__ == '__main__':
    main()
