"""Measure Spearman split-half network/module stability on the locked v2 design."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedShuffleSplit

from pipeline.stability_common import (
    RANDOM_STATE,
    THRESHOLD,
    TOP_K,
    _module_labels,
    _split_metrics,
    _stratum_labels,
    _threshold_edges,
)

from shared.paths import PROCESSED
from shared.pipeline_utils import write_json

OUTPUT = PROCESSED / "stability" / "spearman"
N_REPEATS = 100


def run() -> dict[str, Any]:
    expression = pd.read_parquet(PROCESSED / "muscle_logcpm_corrected_top5000.parquet")
    metadata = pd.read_parquet(PROCESSED / "muscle_metadata.parquet")
    if expression.shape != (5_000, 803) or not metadata.index.equals(expression.columns):
        raise ValueError("Locked expression matrix or metadata changed")
    genes = expression.index.astype(str).tolist()
    sample_ids = expression.columns.astype(str).to_numpy()
    strata = _stratum_labels(metadata).to_numpy()
    splitter = StratifiedShuffleSplit(n_splits=N_REPEATS, test_size=0.5, random_state=RANDOM_STATE)
    rows: list[dict[str, Any]] = []
    for repeat, (idx_a, idx_b) in enumerate(splitter.split(np.zeros(len(sample_ids)), strata), start=1):
        edge_tables: dict[str, pd.DataFrame] = {}
        labels: dict[str, pd.Series] = {}
        for split, indices in [("A", idx_a), ("B", idx_b)]:
            samples = sample_ids[indices].tolist()
            matrix = _spearman_matrix(expression.loc[:, samples].to_numpy(dtype=np.float64, copy=False))
            edges = _threshold_edges(matrix, genes)
            del matrix
            edge_tables[split] = edges
            labels[split] = _module_labels(genes, edges)
        metrics = _split_metrics(edge_tables["A"], edge_tables["B"], labels["A"], labels["B"])
        metrics["repeat"] = repeat
        rows.append(metrics)
        if repeat % 10 == 0:
            print(f"Completed Spearman {repeat}/{N_REPEATS} splits", flush=True)

    repeat_metrics = pd.DataFrame(rows).sort_values("repeat").reset_index(drop=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    repeat_metrics.to_parquet(OUTPUT / "spearman_repeat_metrics.parquet", index=False)
    summary = {
        "status": "PASS",
        "method": "Spearman rank correlation computed within each half-split",
        "design": {
            "repeats": N_REPEATS, "half_networks": 2 * N_REPEATS,
            "split_seed": RANDOM_STATE, "stratification": "DTHHRDY including Missing",
            "matrix_shape": list(expression.shape), "threshold_abs_r": THRESHOLD,
            "top_edge_k": TOP_K, "module_edge_rule": "positive Spearman r >= 0.65",
            "louvain_resolution": 1.0, "louvain_seed": RANDOM_STATE,
            "module_minimum_size": 10,
        },
        "edge_metrics": {column: _distribution(repeat_metrics[column]) for column in [
            "thresholded_edge_jaccard", "top_edge_overlap_fraction",
            "shared_edge_weight_pearson_r", "shared_edge_sign_concordance",
        ]},
        "module_metrics": {column: _distribution(repeat_metrics[column]) for column in [
            "module_ari_all_genes_m0_as_label", "module_ari_assigned_in_both",
            "assigned_gene_jaccard", "best_match_module_jaccard_macro",
        ]},
        "outputs": {
            "repeat_metrics": "spearman_repeat_metrics.parquet",
            "sample_splits": "../sample_split_assignments_repeats.parquet",
        },
    }
    write_json(OUTPUT / "spearman_stability.json", summary, allow_nan=False)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return summary


def _spearman_matrix(values: np.ndarray) -> np.ndarray:
    ranked = rankdata(np.asarray(values, dtype=np.float64), axis=1, method="average")
    ranked -= ranked.mean(axis=1, keepdims=True)
    standard_deviation = ranked.std(axis=1, ddof=1, keepdims=True)
    if not np.isfinite(standard_deviation).all() or (standard_deviation == 0).any():
        raise ValueError("A gene has zero or invalid variance after within-half ranking")
    ranked /= standard_deviation
    correlation = ranked @ ranked.T / (ranked.shape[1] - 1)
    np.clip(correlation, -1.0, 1.0, out=correlation)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def _distribution(values: pd.Series) -> dict[str, float | int]:
    values = values.dropna().astype(float)
    return {
        "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
        "median": float(values.median()), "p05": float(values.quantile(0.05)),
        "p95": float(values.quantile(0.95)), "min": float(values.min()),
        "max": float(values.max()), "n": int(len(values)),
    }

if __name__ == "__main__":
    run()
