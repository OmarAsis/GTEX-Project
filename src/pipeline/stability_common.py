"""Shared network and module calculations for split-half stability analyses."""

from __future__ import annotations

from typing import Any

import numpy as np
import networkx as nx
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from shared.pipeline_utils import edge_keys, top_edge_keys

THRESHOLD = 0.65
RESOLUTION = 1.0
MIN_MODULE_SIZE = 10
RANDOM_STATE = 42
TOP_K = 5_000


def _stratum_labels(metadata: pd.DataFrame) -> pd.Series:
    return metadata["DTHHRDY"].astype("string").fillna("Missing").astype(str)


def _correlation_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValueError("Expected genes × at least three samples")
    values = values - values.mean(axis=1, keepdims=True)
    standard_deviation = values.std(axis=1, ddof=1, keepdims=True)
    if not np.isfinite(standard_deviation).all() or (standard_deviation == 0).any():
        raise ValueError("A gene has zero or invalid variance in this half-split")
    values /= standard_deviation
    correlation = values @ values.T / (values.shape[1] - 1)
    np.clip(correlation, -1.0, 1.0, out=correlation)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def _threshold_edges(correlation: np.ndarray, genes: list[str]) -> pd.DataFrame:
    edge_rows: list[tuple[str, str, float]] = []
    for i, gene_1 in enumerate(genes[:-1]):
        row = correlation[i, i + 1 :]
        selected = np.flatnonzero(np.abs(row) >= THRESHOLD)
        edge_rows.extend(
            (gene_1, genes[i + 1 + int(j)], float(row[j])) for j in selected
        )
    edges = pd.DataFrame(edge_rows, columns=["gene_1", "gene_2", "r"])
    if not edges.empty:
        edges["weight"] = edges["r"].abs()
        edges = edges.sort_values(["gene_1", "gene_2"], kind="mergesort").reset_index(drop=True)
    else:
        edges["weight"] = pd.Series(dtype=np.float64)
    return edges


def _module_labels(genes: list[str], edges: pd.DataFrame) -> pd.Series:
    graph = nx.Graph()
    graph.add_nodes_from(genes)
    graph.add_edges_from(
        (str(row.gene_1), str(row.gene_2), {"weight": float(row.r)})
        for row in edges.loc[edges["r"] >= THRESHOLD].itertuples(index=False)
    )
    communities = list(
        nx.community.louvain_communities(
            graph, weight="weight", resolution=RESOLUTION, seed=RANDOM_STATE
        )
    )
    ordered = sorted(communities, key=lambda group: (-len(group), min(group)))
    eligible = [group for group in ordered if len(group) >= MIN_MODULE_SIZE]
    labels: dict[str, str] = {}
    module_position = {frozenset(group): i for i, group in enumerate(eligible, start=1)}
    for group in ordered:
        module = f"M{module_position[frozenset(group)]:03d}" if len(group) >= MIN_MODULE_SIZE else "M0"
        labels.update({gene: module for gene in group})
    return pd.Series(labels, dtype="string").reindex(genes)


def _compare_networks(
    edges_a: pd.DataFrame,
    edges_b: pd.DataFrame,
    labels_a: pd.Series,
    labels_b: pd.Series,
    reference_labels: pd.Series,
    full_data_reference_edge_count: int,
) -> dict[str, Any]:
    metrics = _split_metrics(edges_a, edges_b, labels_a, labels_b)
    metrics.update({
        "full_data_reference_edges_abs_threshold": full_data_reference_edge_count,
        "reference_module_ari_A": float(adjusted_rand_score(reference_labels, labels_a)),
        "reference_module_ari_B": float(adjusted_rand_score(reference_labels, labels_b)),
    })
    return metrics


def _split_metrics(
    edges_a: pd.DataFrame,
    edges_b: pd.DataFrame,
    labels_a: pd.Series,
    labels_b: pd.Series,
) -> dict[str, Any]:
    keys_a, keys_b = edge_keys(edges_a), edge_keys(edges_b)
    shared, union = keys_a & keys_b, keys_a | keys_b
    top_k = min(TOP_K, len(edges_a), len(edges_b))
    top_a, top_b = top_edge_keys(edges_a, top_k), top_edge_keys(edges_b, top_k)
    table_a = edges_a.set_index(["gene_1", "gene_2"])["r"]
    table_b = edges_b.set_index(["gene_1", "gene_2"])["r"]
    shared_order = sorted(shared)
    weights_a = np.array([table_a.loc[key] for key in shared_order], dtype=np.float64)
    weights_b = np.array([table_b.loc[key] for key in shared_order], dtype=np.float64)
    weight_corr = (
        float(np.corrcoef(weights_a, weights_b)[0, 1])
        if len(shared_order) > 1 and weights_a.std() > 0 and weights_b.std() > 0
        else None
    )
    assigned_a, assigned_b = labels_a != "M0", labels_b != "M0"
    assigned_union = assigned_a | assigned_b
    assigned_intersection = assigned_a & assigned_b
    both = assigned_intersection
    return {
        "network_A_edges_abs_threshold": int(len(edges_a)),
        "network_B_edges_abs_threshold": int(len(edges_b)),
        "thresholded_edge_jaccard": float(len(shared) / len(union)) if union else 1.0,
        "shared_thresholded_edges": int(len(shared)),
        "top_edges_k": int(top_k),
        "top_edge_overlap_fraction": float(len(top_a & top_b) / top_k) if top_k else None,
        "shared_edge_weight_pearson_r": weight_corr,
        "shared_edge_sign_concordance": float(np.mean(np.sign(weights_a) == np.sign(weights_b))) if len(shared_order) else None,
        "module_ari_all_genes_m0_as_label": float(adjusted_rand_score(labels_a, labels_b)),
        "module_ari_assigned_in_both": (
            float(adjusted_rand_score(labels_a[both], labels_b[both])) if both.sum() > 1 else None
        ),
        "assigned_gene_jaccard": (
            float(assigned_intersection.sum() / assigned_union.sum()) if assigned_union.any() else 1.0
        ),
        "best_match_module_jaccard_macro": _matched_module_jaccard(labels_a, labels_b),
        "modules_A_size_at_least_10": int((labels_a[labels_a != "M0"].value_counts() > 0).sum()),
        "modules_B_size_at_least_10": int((labels_b[labels_b != "M0"].value_counts() > 0).sum()),
        "assigned_genes_A": int(assigned_a.sum()),
        "assigned_genes_B": int(assigned_b.sum()),
        "assigned_genes_in_both": int(assigned_intersection.sum()),
    }


def _matched_module_jaccard(labels_a: pd.Series, labels_b: pd.Series) -> float:
    modules_a = sorted(set(labels_a) - {"M0"})
    modules_b = sorted(set(labels_b) - {"M0"})
    if not modules_a and not modules_b:
        return 1.0
    if not modules_a or not modules_b:
        return 0.0
    genes_a = {module: set(labels_a.index[labels_a == module]) for module in modules_a}
    genes_b = {module: set(labels_b.index[labels_b == module]) for module in modules_b}
    scores = np.zeros((len(modules_a), len(modules_b)), dtype=np.float64)
    for i, module_a in enumerate(modules_a):
        for j, module_b in enumerate(modules_b):
            union = genes_a[module_a] | genes_b[module_b]
            scores[i, j] = len(genes_a[module_a] & genes_b[module_b]) / len(union) if union else 0.0
    rows, columns = linear_sum_assignment(-scores)
    return float(scores[rows, columns].sum() / max(len(modules_a), len(modules_b)))