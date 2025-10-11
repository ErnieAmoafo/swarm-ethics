# Swarm Ethics

**Multi-Layer AI Ethics Compliance Framework**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

A research framework for continuous ethical compliance in AI-enabled institutions using multi-agent particle swarm optimization.

**Paper**: Accepted at AAAI 2026 Workshop on AI Governance
**Authors**: Sanchit Khurana & Parisa Memarmoshrefi (University of Göttingen)

---

## Overview

This framework simulates hierarchical governance for AI ethics compliance across three levels:

- **Countries** (macro-level): Set regulatory weights for compliance dimensions
- **Universities** (meso-level): Aggregate compliance from constituent departments
- **Departments** (micro-level): Autonomous agents optimizing compliance vectors

The key contribution is Regulatory-Graph PSO (RG-PSO), which balances local autonomy with global harmonization via parameter α.

### Main Results

| Parameter α | Mean Fitness  | Gini Coefficient | Interpretation      |
| ----------- | ------------- | ---------------- | ------------------- |
| α = 0.00    | 0.9945±0.0004 | 0.0025           | Pure local autonomy |
| α = 0.35    | 0.9946±0.0002 | 0.0010           | Optimal balance     |
| α = 0.60    | 0.9946±0.0002 | 0.0009           | Full harmonization  |

The optimal operating range α ∈ [0.30, 0.35] achieves high compliance with minimal cross-departmental disparity.

---

## Installation

```bash
git clone https://github.com/GeniusLearner/swarm-ethics.git
cd swarm-ethics
pip3 install -r requirements.txt
```

## Quick Start

Run a single experiment:

```bash
export PYTHONPATH=src
python3 scripts/run_experiment.py --algo pso --scale L --seed 42 --out results/demo
cat results/demo/summary.csv
```

Reproduce paper figures:

```bash
python3 scripts/plot_pareto_real.py
python3 scripts/plot_convergence_comparison.py --scale L
```

Run tests:

```bash
python3 -m pytest tests/ -v
```

---

## Experimental Results

**Total experiments**: 2,797

| Experiment Type       | Count | Description                              |
| --------------------- | ----- | ---------------------------------------- |
| Alpha sweep           | 390   | 13 α values × 30 seeds                   |
| Algorithm comparison  | 967   | 10 algorithms × ~32 seeds × 3 scales     |
| Adversarial detection | 1,080 | 3 attack types × 4 methods × 90 seeds    |
| Friction analysis     | 360   | 4 algorithms × 9 conditions × 10 seeds   |

### Algorithm Comparison (L-scale, 72 departments)

| Algorithm    | Mean Fitness | Convergence      |
| ------------ | ------------ | ---------------- |
| PSO          | 1.000±0.000  | 2.9 iterations   |
| RS           | 0.999±0.000  | 34.1 iterations  |
| RG-PSO       | 0.995±0.000  | 3.0 iterations   |
| HD-PSO       | 0.995±0.000  | 3.3 iterations   |
| NSGA-II      | 0.990±0.030  | 51.4 iterations  |
| GA           | 0.990±0.003  | 9.8 iterations   |
| SA           | 0.929±0.010  | 150.6 iterations |
| Static       | 0.499±0.016  | —                |
| Consensus    | 0.498±0.018  | —                |
| FJ-Consensus | 0.498±0.018  | —                |

---

## Repository Structure

```
swarm-ethics/
├── src/swarmethics/          # Core library
│   ├── hierarchy.py          # Hierarchy generation
│   ├── fitness.py            # Fitness functions
│   ├── metrics.py            # Fairness metrics
│   └── algos/                # Optimization algorithms
├── scripts/                  # Experiment scripts
├── results/                  # Pre-computed results (1,089 CSV files)
├── configs/                  # Configuration files
├── tests/                    # Unit tests
├── REPRODUCIBILITY.md        # Reproduction guide
└── requirements.txt
```

---

## Reproducibility

### Verify Existing Results

```bash
# Check data files
wc -l results/alpha_sweep/alpha_sweep_L_30seeds.csv
# Expected: 391 (header + 390 experiments)

# Verify α=0.35 results
python3 << 'EOF'
import csv
with open('results/alpha_sweep/alpha_sweep_L_30seeds.csv') as f:
    reader = csv.DictReader(f)
    data = [r for r in reader if r['alpha'] == '0.35']
    fitness = [float(r['mean_fitness']) for r in data]
    print(f"α=0.35: n={len(fitness)}, mean={sum(fitness)/len(fitness):.4f}")
EOF
```

### Rerun Experiments

Alpha sweep (390 experiments, ~40 min):

```bash
python3 scripts/run_alpha_sweep_simple.py --n-seeds 30 --workers 4 --out results/alpha_new
```

Algorithm comparison (90 experiments, ~30 min):

```bash
python3 scripts/run_sweep.py --algos pso nsga2 ga --scale L --seed-start 100 --seed-end 130 --out results/L_new
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for complete instructions.

---

## Experimental Design

### Hierarchy Scales

| Scale | Departments | Iterations | Structure |
| ----- | ----------- | ---------- | --------- |
| S     | 16          | 120        | 2×2×4     |
| M     | 36          | 150        | 3×2×6     |
| L     | 72          | 180        | 4×3×6     |

### Fair-Baseline Protocol

- **Tuning seeds**: 0–29 (hyperparameter search)
- **Evaluation seeds**: 100–129 (reported results)
- **Statistical tests**: Holm-Bonferroni correction, bootstrap CIs (B=1000), Cliff's δ

All hierarchies are synthetically generated. Results are deterministic given the random seed.

---

## Usage Example

```python
from swarmethics.hierarchy import generate_hierarchy
from swarmethics.algos.pso import pso_step
from swarmethics.metrics import metrics

# Generate hierarchy
h = generate_hierarchy(C=4, U=3, D=6, dims=5, seed=42)

# Run PSO
cfg = {'omega': 0.7, 'c1': 1.5, 'c2': 1.5, 'lr': 1.0}
for _ in range(150):
    pso_step(h, cfg)

# Evaluate
m = metrics(h)
print(f"Fitness: {m['mean_fitness']:.4f}, Gini: {m['equity_gini']:.4f}")
```

---

## Citation

```bibtex
@inproceedings{khurana2026swarmethics,
  title={A Fair-Baseline Protocol for Evaluating Multi-Agent Governance
         in Continuous AI Ethics Compliance},
  author={Khurana, Sanchit and Memarmoshrefi, Parisa},
  booktitle={AAAI Workshop on AI Governance},
  year={2026}
}
```

---

## Contact

Sanchit Khurana
University of Göttingen
sanchit.khurana01@stud.uni-goettingen.de

For questions or issues, please open a GitHub issue or contact the authors.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
