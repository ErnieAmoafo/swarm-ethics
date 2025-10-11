# Reproducibility Guide

Run these commands line by line to reproduce all results from the paper.

## Step 1: Setup

**Option A: Using pip**
```bash
pip3 install numpy matplotlib pandas pytest scipy scikit-learn pyyaml
export PYTHONPATH=src
python3 -m pytest tests/ -v
```

**Option B: Using conda**
```bash
conda env create -f environment.yml
conda activate swarmethics
export PYTHONPATH=src
python3 -m pytest tests/ -v
```

## Step 2: Run Experiments

```bash
# Figure 3 (Pareto/Alpha Sweep) - 390 experiments
python3 scripts/run_alpha_sweep_simple.py --n-seeds 30 --workers 4 --out results/alpha_sweep

# Table 3 (L-scale) + Figure 2 (Convergence) - 300 experiments
python3 scripts/run_sweep.py --algos pso rg_pso hd_pso ga sa consensus fj_consensus nsga2 rs static --scale L --seed-start 100 --seed-end 130 --max-workers 4 --out results/L_30seeds_full

# Table 3 (S-scale) - 120 experiments
python3 scripts/run_sweep.py --algos pso nsga2 ga consensus --scale S --seed-start 100 --seed-end 130 --max-workers 4 --out results/S_30seeds_full

# Table 3 (M-scale) - 120 experiments
python3 scripts/run_sweep.py --algos pso nsga2 ga consensus --scale M --seed-start 100 --seed-end 130 --max-workers 4 --out results/M_30seeds_full

# Table 2 (Adversarial Detection) - 1080 experiments
python3 scripts/run_adversarial_detection.py --scale L --n-seeds 30 --workers 8 --out results/adversarial

# Table 4 (Friction) - 480 experiments
python3 scripts/run_comprehensive_friction.py --scale L --n-seeds 30 --workers 8 --out results/friction_comprehensive
```

## Step 3: Generate Figures

```bash
# Figure 3: Pareto frontier (alpha sweep)
python3 scripts/plot_pareto_real.py

# Figure 2: Convergence comparison
python3 scripts/plot_convergence_comparison.py --scale L
```

Output: `docs/figures/pareto_front.png` and `docs/figures/convergence_comparison_L.png`

## Expected Results

### Table 2: Adversarial Detection

| Type         | Method           | Precision | Recall | AUC   |
| ------------ | ---------------- | --------- | ------ | ----- |
| Static       | Z-score          | 0.011     | 0.001  | 0.500 |
| Static       | Isolation Forest | 0.011     | 0.001  | 0.500 |
| Manipulation | Z-score          | 0.356     | 0.188  | 0.594 |
| Manipulation | Isolation Forest | 1.000     | 1.000  | 1.000 |
| Oscillation  | Z-score          | 0.333     | 0.203  | 0.602 |
| Oscillation  | Isolation Forest | 1.000     | 1.000  | 1.000 |

### Table 3: Mean Fitness

| Method    | S     | M     | L     |
| --------- | ----- | ----- | ----- |
| PSO       | 1.000 | 1.000 | 1.000 |
| NSGA-II   | 0.981 | 1.000 | 0.990 |
| GA        | 0.989 | 0.991 | 0.990 |
| Consensus | 0.492 | 0.494 | 0.498 |

### Table 4: Friction (lambda=0.1, sigma=0.04)

| Method  | Fitness | Gini  | Convergence |
| ------- | ------- | ----- | ----------- |
| PSO     | 0.973   | 0.006 | 3.5         |
| HD-PSO  | 0.969   | 0.006 | 3.2         |
| NSGA-II | 0.949   | 0.010 | 21.7        |
| GA      | 0.940   | 0.019 | 13.1        |

### Figure 2: Convergence

- PSO: ~3 iterations
- NSGA-II: ~51 iterations

### Figure 3: Alpha Sweep

| Alpha | Fitness | Gini   |
| ----- | ------- | ------ |
| 0.00  | 0.9945  | 0.0025 |
| 0.35  | 0.9946  | 0.0010 |
| 0.60  | 0.9946  | 0.0009 |

## Troubleshooting

```bash
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"
pip3 install numpy matplotlib pandas pytest scipy scikit-learn pyyaml
```

## Citation

```bibtex
@inproceedings{khurana2025swarmethics,
  title={A Fair-Baseline Protocol for Evaluating Multi-Agent Governance
         in Continuous AI Ethics Compliance},
  author={Khurana, Sanchit and Memarmoshrefi, Parisa},
  booktitle={AAAI Workshop on AI Governance},
  year={2026}
}
```
