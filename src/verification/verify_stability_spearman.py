"""Independently recompute the 100 Spearman split-half runs."""

from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedShuffleSplit

from shared.pipeline_utils import write_json

from shared.paths import PROCESSED
OUTPUT = PROCESSED / "stability" / "spearman"
THRESHOLD = 0.65
TOP_K = 5_000
SEED = 42
N_REPEATS = 100
CHECKS = 0


def _check(condition: bool, message: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(message)


def _rebuild_edges(values: np.ndarray, genes: list[str]) -> pd.DataFrame:
    ranks = rankdata(np.asarray(values, dtype=np.float64), axis=1, method="average")
    ranks -= ranks.mean(axis=1, keepdims=True)
    ranks /= ranks.std(axis=1, ddof=1, keepdims=True)
    correlation = ranks @ ranks.T / (ranks.shape[1] - 1)
    np.clip(correlation, -1.0, 1.0, out=correlation)
    if not np.isfinite(correlation).all():
        raise AssertionError("Spearman correlation matrix contains non-finite values")
    rows = []
    for i, gene_a in enumerate(genes[:-1]):
        selected = np.flatnonzero(np.abs(correlation[i, i + 1 :]) >= THRESHOLD)
        rows.extend((gene_a, genes[i + 1 + int(j)], float(correlation[i, i + 1 + int(j)])) for j in selected)
    return pd.DataFrame(rows, columns=["gene_1", "gene_2", "r"])


def _rebuild_modules(genes: list[str], edges: pd.DataFrame) -> pd.Series:
    graph = nx.Graph()
    graph.add_nodes_from(genes)
    graph.add_edges_from(
        (str(row.gene_1), str(row.gene_2), {"weight": float(row.r)})
        for row in edges.loc[edges["r"] >= THRESHOLD].itertuples(index=False)
    )
    communities = sorted(
        nx.community.louvain_communities(graph, weight="weight", resolution=1.0, seed=SEED),
        key=lambda group: (-len(group), min(group)),
    )
    large = [group for group in communities if len(group) >= 10]
    large_labels = {frozenset(group): f"M{i:03d}" for i, group in enumerate(large, start=1)}
    mapping = {gene: large_labels.get(frozenset(group), "M0") for group in communities for gene in group}
    return pd.Series(mapping, dtype="string").reindex(genes)


def _edge_keys(edges: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(edges["gene_1"].astype(str), edges["gene_2"].astype(str)))


def _best_match_jaccard(a: pd.Series, b: pd.Series) -> float:
    from scipy.optimize import linear_sum_assignment

    modules_a = sorted(set(a) - {"M0"})
    modules_b = sorted(set(b) - {"M0"})
    if not modules_a and not modules_b:
        return 1.0
    if not modules_a or not modules_b:
        return 0.0
    sets_a = {module: set(a.index[a == module]) for module in modules_a}
    sets_b = {module: set(b.index[b == module]) for module in modules_b}
    scores = np.zeros((len(modules_a), len(modules_b)), dtype=np.float64)
    for i, module_a in enumerate(modules_a):
        for j, module_b in enumerate(modules_b):
            union = sets_a[module_a] | sets_b[module_b]
            scores[i, j] = len(sets_a[module_a] & sets_b[module_b]) / len(union) if union else 0.0
    row, column = linear_sum_assignment(-scores)
    return float(scores[row, column].sum() / max(len(modules_a), len(modules_b)))


def _metrics(edges_a: pd.DataFrame, edges_b: pd.DataFrame,
             labels_a: pd.Series, labels_b: pd.Series) -> dict[str, int | float | None]:
    keys_a, keys_b = _edge_keys(edges_a), _edge_keys(edges_b)
    shared, union = keys_a & keys_b, keys_a | keys_b
    k = min(TOP_K, len(edges_a), len(edges_b))
    def top_k(edges: pd.DataFrame) -> set[tuple[str, str]]:
        ranked = edges.assign(_abs=edges["r"].abs()).sort_values(
            ["_abs", "gene_1", "gene_2"], ascending=[False, True, True], kind="mergesort"
        ).head(k)
        return _edge_keys(ranked)
    table_a = edges_a.set_index(["gene_1", "gene_2"])["r"]
    table_b = edges_b.set_index(["gene_1", "gene_2"])["r"]
    common = sorted(shared)
    wa = np.asarray([table_a.loc[key] for key in common], dtype=float)
    wb = np.asarray([table_b.loc[key] for key in common], dtype=float)
    assigned_a, assigned_b = labels_a != "M0", labels_b != "M0"
    both, assigned_union = assigned_a & assigned_b, assigned_a | assigned_b
    return {
        "network_A_edges_abs_threshold": len(edges_a),
        "network_B_edges_abs_threshold": len(edges_b),
        "thresholded_edge_jaccard": len(shared) / len(union) if union else 1.0,
        "shared_thresholded_edges": len(shared),
        "top_edges_k": k,
        "top_edge_overlap_fraction": len(top_k(edges_a) & top_k(edges_b)) / k if k else None,
        "shared_edge_weight_pearson_r": (
            float(np.corrcoef(wa, wb)[0, 1])
            if len(common) > 1 and wa.std() > 0 and wb.std() > 0 else None
        ),
        "shared_edge_sign_concordance": float(np.mean(np.sign(wa) == np.sign(wb))) if common else None,
        "module_ari_all_genes_m0_as_label": float(adjusted_rand_score(labels_a, labels_b)),
        "module_ari_assigned_in_both": float(adjusted_rand_score(labels_a[both], labels_b[both])) if both.sum() > 1 else None,
        "assigned_gene_jaccard": float(both.sum() / assigned_union.sum()) if assigned_union.any() else 1.0,
        "best_match_module_jaccard_macro": _best_match_jaccard(labels_a, labels_b),
        "modules_A_size_at_least_10": int(labels_a[labels_a != "M0"].nunique()),
        "modules_B_size_at_least_10": int(labels_b[labels_b != "M0"].nunique()),
        "assigned_genes_A": int(assigned_a.sum()),
        "assigned_genes_B": int(assigned_b.sum()),
        "assigned_genes_in_both": int(both.sum()),
    }


def _aggregate(values: pd.Series) -> dict[str, float | int]:
    values = values.dropna().astype(float)
    return {
        "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
        "median": float(values.median()), "p05": float(values.quantile(0.05)),
        "p95": float(values.quantile(0.95)), "min": float(values.min()),
        "max": float(values.max()), "n": int(len(values)),
    }


def run() -> dict:
    global CHECKS
    CHECKS = 0
    summary = json.loads((OUTPUT / "spearman_stability.json").read_text())
    expression = pd.read_parquet(PROCESSED / "muscle_logcpm_corrected_top5000.parquet")
    metadata = pd.read_parquet(PROCESSED / "muscle_metadata.parquet")
    metrics_saved = pd.read_parquet(OUTPUT / "spearman_repeat_metrics.parquet").set_index("repeat")
    split_saved = pd.read_parquet(
        OUTPUT.parent / "sample_split_assignments_repeats.parquet"
    )
    genes = expression.index.astype(str).tolist()
    sample_ids = expression.columns.astype(str).to_numpy()
    strata = metadata["DTHHRDY"].astype("string").fillna("Missing").astype(str).to_numpy()
    _check(summary["status"] == "PASS" and summary["design"]["repeats"] == N_REPEATS, "Spearman summary state differs")
    _check(expression.shape == (5_000, 803) and metadata.index.equals(expression.columns), "Locked input matrix differs")
    _check(len(metrics_saved) == N_REPEATS and metrics_saved.index.astype(int).tolist() == list(range(1, N_REPEATS + 1)), "Spearman repeat table is incomplete")
    # Each repeat assigns every sample to exactly one of its two disjoint halves.
    _check(len(split_saved) == N_REPEATS * len(sample_ids), "Spearman split table has wrong size")
    saved_groups = {(int(repeat), str(split)): group for (repeat, split), group in split_saved.groupby(["repeat", "split"], sort=False)}
    splitter = StratifiedShuffleSplit(n_splits=N_REPEATS, test_size=0.5, random_state=SEED)
    for repeat, (idx_a, idx_b) in enumerate(splitter.split(np.zeros(len(sample_ids)), strata), start=1):
        edges: dict[str, pd.DataFrame] = {}
        labels: dict[str, pd.Series] = {}
        for split, indices in [("A", idx_a), ("B", idx_b)]:
            samples = sample_ids[indices].tolist()
            saved_group = saved_groups[(repeat, split)]
            _check(len(saved_group) == len(samples), f"Sample split has duplicate or missing rows: {repeat}/{split}")
            saved = saved_group.set_index("sample_id")["DTHHRDY_stratum"].astype(str)
            expected_strata = pd.Series(strata[indices], index=samples, dtype="string").astype(str)
            _check(saved.sort_index().equals(expected_strata.sort_index()), f"Sample split or stratum differs: {repeat}/{split}")
            edges[split] = _rebuild_edges(expression.loc[:, samples].to_numpy(dtype=np.float64), genes)
            labels[split] = _rebuild_modules(genes, edges[split])
        expected = _metrics(edges["A"], edges["B"], labels["A"], labels["B"])
        actual = metrics_saved.loc[repeat]
        for key, value in expected.items():
            if value is None:
                _check(pd.isna(actual[key]), f"Expected null metric {key}, repeat {repeat}")
            elif isinstance(value, (int, np.integer)):
                _check(int(actual[key]) == int(value), f"Metric differs: {key}, repeat {repeat}")
            else:
                _check(np.isclose(float(actual[key]), float(value), rtol=1e-10, atol=1e-12), f"Metric differs: {key}, repeat {repeat}")
        if repeat % 10 == 0:
            print(f"Verified Spearman {repeat}/{N_REPEATS} splits", flush=True)
    for column in ["thresholded_edge_jaccard", "top_edge_overlap_fraction",
                   "shared_edge_weight_pearson_r", "shared_edge_sign_concordance"]:
        _check(summary["edge_metrics"][column] == _aggregate(metrics_saved[column]), f"Edge summary differs: {column}")
    for column in ["module_ari_all_genes_m0_as_label", "module_ari_assigned_in_both",
                   "assigned_gene_jaccard", "best_match_module_jaccard_macro"]:
        _check(summary["module_metrics"][column] == _aggregate(metrics_saved[column]), f"Module summary differs: {column}")
    result = {
        "status": "PASS", "independent_checks": CHECKS,
        "repeats_recomputed": N_REPEATS, "half_networks_recomputed": 2 * N_REPEATS,
        "repeat_metrics_verified": len(metrics_saved), "sample_assignments_verified": len(split_saved),
    }
    write_json(OUTPUT / "spearman_stability_verification.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run()
