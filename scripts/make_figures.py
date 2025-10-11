import argparse
import os

import numpy as np
import pandas as pd

from swarmethics.plots import plot_boxplot
from swarmethics.stats import (bootstrap_ci_diff, cliffs_delta, mann_whitney_u,
                               permutation_test, wilcoxon_signed_rank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', required=True)
    ap.add_argument('--fig-out', type=str, default='results/figures')
    ap.add_argument('--latex-out', type=str, default='results/latex')
    args = ap.parse_args()

    os.makedirs(args.fig_out, exist_ok=True)
    os.makedirs(args.latex_out, exist_ok=True)
    df = pd.read_csv(args.summary)

    # Boxplot
    plot_boxplot(df, 'mean_fitness', os.path.join(args.fig_out, 'boxplot_mean_fitness.png'),
                 title='Final Mean Fitness per Algo')

    # Stats vs PSO baseline
    baseline = 'pso'
    metrics = [
        'mean_fitness',
        'equity_variance',
        'equity_theil',
        'equity_gini',
        'convergence_iters',
        'recovery_iters'
    ]
    rows=[]
    base_df = df[df['algo']==baseline]
    for metric in metrics:
        for algo in sorted(df['algo'].unique()):
            if algo==baseline: 
                continue
            a = df[df['algo']==algo][metric].dropna().values
            b = base_df[metric].dropna().values
            if len(a)==0 or len(b)==0: continue
            perm_p, obs = permutation_test(a, b, n_perm=5000)
            lo, hi = bootstrap_ci_diff(a, b, n_boot=1000)
            delta = cliffs_delta(a, b)
            mw_u, mw_p = mann_whitney_u(a, b)

            algo_metric = df[df['algo']==algo][['seed', metric]].rename(columns={metric: 'algo_metric'})
            base_metric = base_df[['seed', metric]].rename(columns={metric: 'baseline_metric'})
            paired = algo_metric.merge(base_metric, on='seed', how='inner')
            if not paired.empty:
                w_stat, w_p = wilcoxon_signed_rank(paired['algo_metric'].values, paired['baseline_metric'].values)
            else:
                w_stat, w_p = np.nan, np.nan

            rows.append(
                dict(
                    metric=metric,
                    algo=algo,
                    baseline=baseline,
                    diff_mean=float(a.mean() - b.mean()),
                    ci_lo=lo,
                    ci_hi=hi,
                    perm_p_value=perm_p,
                    cliffs_delta=delta,
                    mann_whitney_u=mw_u,
                    mann_whitney_p=mw_p,
                    wilcoxon_w=w_stat,
                    wilcoxon_p=w_p,
                    paired_n=len(paired),
                )
            )
    stats_df = pd.DataFrame(rows)
    stats_csv = os.path.join(args.latex_out, 'stats_vs_pso.csv')
    stats_df.to_csv(stats_csv, index=False)

    # LaTeX table
    lines = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        r"Metric & Algo & Diff(mean) & CI Low & CI High & Perm $p$ & MW $p$ & Wilcoxon $p$ & Cliff's $\\Delta$ \\",
        "\\midrule",
    ]
    for _, r in stats_df.iterrows():
        row = (
            "{metric} & {algo} & {diff:.3f} & {lo:.3f} & {hi:.3f} & {perm:.4f} & {mw:.4f} & {wil:.4f} & {delta:.3f}"
        ).format(
            metric=r["metric"],
            algo=r["algo"],
            diff=r["diff_mean"],
            lo=r["ci_lo"],
            hi=r["ci_hi"],
            perm=r["perm_p_value"],
            mw=r["mann_whitney_p"],
            wil=r["wilcoxon_p"],
            delta=r["cliffs_delta"],
        )
        lines.append(row + ' \\')
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(args.latex_out, 'table_stats_vs_pso.tex'), 'w') as f:
        f.write("\n".join(lines))

    # Overall LaTeX (means per algo)
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Algo & Mean & Std & Theil & Gini & Converge & Recover \\\\",
        "\\midrule",
    ]
    for algo in sorted(df['algo'].unique()):
        sub = df[df['algo'] == algo]
        row = (
            f"{algo} & {sub['mean_fitness'].mean():.3f} & {sub['std_fitness'].mean():.3f} & "
            f"{sub['equity_theil'].mean():.3f} & {sub['equity_gini'].mean():.3f} & "
            f"{sub['convergence_iters'].dropna().mean() if sub['convergence_iters'].notna().any() else np.nan:.1f} & "
            f"{sub['recovery_iters'].dropna().mean() if sub['recovery_iters'].notna().any() else np.nan:.1f}"
        )
        lines.append(row + ' \\')
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(args.latex_out, 'table_overall.tex'), 'w') as f:
        f.write("\n".join(lines))

    print('Figures at:', args.fig_out, '| LaTeX at:', args.latex_out)

if __name__ == '__main__':
    main()
