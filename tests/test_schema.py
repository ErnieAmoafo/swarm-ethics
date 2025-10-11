from swarmethics.hierarchy import generate_hierarchy
from swarmethics.io import validate_summary
from swarmethics.metrics import metrics


def test_metrics_schema():
    h = generate_hierarchy(2, 2, 3, 5, 0.8, 0.05, seed=1)
    m = metrics(h)
    required = {
        "mean_fitness",
        "std_fitness",
        "equity_variance",
        "equity_theil",
        "equity_gini",
    }
    assert required.issubset(m.keys())


def test_summary_validation_roundtrip(tmp_path):
    summary = {
        "algo": "pso",
        "seed": 1,
        "scale": "S",
        "mean_fitness": 0.9,
        "std_fitness": 0.01,
        "equity_variance": 0.02,
        "equity_theil": 0.03,
        "equity_gini": 0.04,
        "convergence_iters": 12,
        "recovery_iters": None,
    }
    validate_summary(summary)
