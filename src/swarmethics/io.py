import json
import sys
import time
from pathlib import Path

import pandas as pd
from jsonschema import ValidationError, validate

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "configs" / "schemas" / "summary.schema.json"
with _SCHEMA_PATH.open() as _fh:
    _SUMMARY_SCHEMA = json.load(_fh)

_PARQUET_WARNED = False


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_history(history_df, out_dir, algo, scale, seed):
    ensure_dir(out_dir)
    # Use microsecond precision to prevent concurrent runs from colliding
    timestamp_us = int(time.time() * 1_000_000)
    path = Path(out_dir) / f"history_{algo}_{scale}_seed{seed}_{timestamp_us}.csv"
    history_df.to_csv(path, index=False)
    return str(path)


def _normalize_summary(summary_row: dict) -> dict:
    normalized = dict(summary_row)
    float_keys = [
        "mean_fitness",
        "std_fitness",
        "equity_variance",
        "equity_theil",
        "equity_gini",
    ]
    int_keys = ["seed"]
    optional_int_keys = ["convergence_iters", "recovery_iters"]

    for key in float_keys:
        if key in normalized and normalized[key] is not None:
            normalized[key] = float(normalized[key])

    for key in int_keys:
        if key in normalized:
            normalized[key] = int(normalized[key])

    for key in optional_int_keys:
        if normalized.get(key) is not None:
            normalized[key] = int(normalized[key])

    return normalized


def validate_summary(summary_row: dict) -> None:
    try:
        validate(instance=summary_row, schema=_SUMMARY_SCHEMA)
    except ValidationError as exc:  # pragma: no cover - clarity for debugging
        raise ValueError(f"Summary row failed schema validation: {exc.message}") from exc


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    global _PARQUET_WARNED
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    except Exception as exc:  # pragma: no cover - only triggers when dependencies missing
        if not _PARQUET_WARNED:
            print(f"[swarmethics] Parquet export skipped: {exc}", file=sys.stderr)
            _PARQUET_WARNED = True


def append_summary(summary_row: dict, summary_csv: str):
    path = Path(summary_csv)
    ensure_dir(path.parent)

    normalized = _normalize_summary(summary_row)
    validate_summary(normalized)

    if path.exists():
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([normalized])], ignore_index=True)
    else:
        df = pd.DataFrame([normalized])

    df.to_csv(path, index=False)
    _write_parquet(df, path)
    return str(path)
