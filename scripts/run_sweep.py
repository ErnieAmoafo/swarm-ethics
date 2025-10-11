import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default='configs/base.yaml')
    ap.add_argument('--scales', type=str, default='configs/scales.yaml')
    ap.add_argument('--algos', nargs='+', required=True)
    ap.add_argument('--scale', type=str, default='L')
    ap.add_argument('--seed-start', type=int, default=100)
    ap.add_argument('--seed-end', type=int, default=130)
    ap.add_argument('--out', type=str, default='results/L_30seeds')
    ap.add_argument('--max-workers', type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jobs = []
    for algo in args.algos:
        for seed in range(args.seed_start, args.seed_end):
            cmd = ['python', 'scripts/run_experiment.py', '--algo', algo, '--scale', args.scale,
                   '--seed', str(seed), '--config', args.config, '--scales', args.scales, '--out', args.out]
            jobs.append(cmd)

    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futs = [ex.submit(subprocess.run, cmd, capture_output=True, text=True) for cmd in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res.returncode != 0:
                print('FAILED:', res.args, res.stderr[:200])
            else:
                print('OK:', res.args)

    # merge summaries
    sum_csv = os.path.join(args.out, 'summary.csv')
    if os.path.exists(sum_csv):
        df = pd.read_csv(sum_csv)
        df.to_csv(sum_csv, index=False)
        print('Sweep summary at:', sum_csv)
    else:
        print('No summaries found.')

if __name__ == '__main__':
    main()
