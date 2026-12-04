"""Independent recomputation utilities shared by stability verifiers."""

from __future__ import annotations


import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

THRESHOLD = 0.65
RESOLUTION = 1.0
MIN_MODULE_SIZE = 10
SEED = 42
TOP_K = 5_000

def _independent_edges(values: np.ndarray, genes: list[str]) -> pd.DataFrame:
    correlation = np.corrcoef(values)
    if not np.isfinite(correlation).all():
        raise AssertionError("Independent correlation matrix contains non-finite values")
    rows: list[tuple[str, str, float]] = []
    for i, gene_1 in enumerate(genes[:-1]):
        selected = np.flatnonzero(np.abs(correlation[i, i + 1 :]) >= THRESHOLD)
        rows.extend((gene_1, genes[i + 1 + int(j)], float(correlation[i, i + 1 + int(j)])) for j in selected)
    return pd.DataFrame(rows, columns=["gene_1", "gene_2", "r"])


def _independent_labels(genes: list[str], edges: pd.DataFrame) -> pd.Series:
    graph = nx.Graph()
    graph.add_nodes_from(genes)
    graph.add_edges_from(
        (str(row.gene_1), str(row.gene_2), {"weight": float(row.r)})
        for row in edges.loc[edges["r"] >= THRESHOLD].itertuples(index=False)
    )
    groups = sorted(
        nx.community.louvain_communities(graph, weight="weight", resolution=RESOLUTION, seed=SEED),
        key=lambda group: (-len(group), min(group)),
    )
    large = [group for group in groups if len(group) >= MIN_MODULE_SIZE]
    large_ids = {frozenset(group): f"M{i:03d}" for i, group in enumerate(large, start=1)}
    mapping = {
        gene: large_ids.get(frozenset(group), "M0")
        for group in groups for gene in group
    }
    return pd.Series(mapping, dtype="string").reindex(genes)


def _independent_metrics(
    edge_a: pd.DataFrame,
    edge_b: pd.DataFrame,
    labels_a: pd.Series,
    labels_b: pd.Series,
    reference: pd.Series,
    full_data_reference_edge_count: int,
) -> dict[str, float | int | None]:
    keys_a, keys_b = _edge_keys(edge_a), _edge_keys(edge_b)
    shared = keys_a & keys_b
    union = keys_a | keys_b
    k = min(TOP_K, len(edge_a), len(edge_b))
    ranked_a = edge_a.assign(_abs=edge_a["r"].abs()).sort_values(
        ["_abs", "gene_1", "gene_2"], ascending=[False, True, True], kind="mergesort"
    ).head(k)
    ranked_b = edge_b.assign(_abs=edge_b["r"].abs()).sort_values(
        ["_abs", "gene_1", "gene_2"], ascending=[False, True, True], kind="mergesort"
    ).head(k)
    top_overlap = len(_edge_keys(ranked_a) & _edge_keys(ranked_b)) / k if k else None
    map_a = edge_a.set_index(["gene_1", "gene_2"])["r"]
    map_b = edge_b.set_index(["gene_1", "gene_2"])["r"]
    common = sorted(shared)
    wa = np.asarray([map_a.loc[key] for key in common], dtype=np.float64)
    wb = np.asarray([map_b.loc[key] for key in common], dtype=np.float64)
    weight_corr = (
        float(np.corrcoef(wa, wb)[0, 1])
        if len(common) > 1 and wa.std() > 0 and wb.std() > 0 else None
    )
    assigned_a, assigned_b = labels_a != "M0", labels_b != "M0"
    union_assigned = assigned_a | assigned_b
    both_assigned = assigned_a & assigned_b
    return {
        "network_A_edges_abs_threshold": len(edge_a),
        "network_B_edges_abs_threshold": len(edge_b),
        "full_data_reference_edges_abs_threshold": full_data_reference_edge_count,
        "thresholded_edge_jaccard": len(shared) / len(union) if union else 1.0,
        "shared_thresholded_edges": len(shared),
        "top_edges_k": k,
        "top_edge_overlap_fraction": top_overlap,
        "shared_edge_weight_pearson_r": weight_corr,
        "shared_edge_sign_concordance": float(np.mean(np.sign(wa) == np.sign(wb))) if len(common) else None,
        "module_ari_all_genes_m0_as_label": float(adjusted_rand_score(labels_a, labels_b)),
        "module_ari_assigned_in_both": float(adjusted_rand_score(labels_a[both_assigned], labels_b[both_assigned])) if both_assigned.sum() > 1 else None,
        "assigned_gene_jaccard": float((both_assigned.sum() / union_assigned.sum()) if union_assigned.any() else 1.0),
        "best_match_module_jaccard_macro": _best_match_jaccard(labels_a, labels_b),
        "modules_A_size_at_least_10": int(labels_a[labels_a != "M0"].nunique()),
        "modules_B_size_at_least_10": int(labels_b[labels_b != "M0"].nunique()),
        "assigned_genes_A": int(assigned_a.sum()),
        "assigned_genes_B": int(assigned_b.sum()),
        "assigned_genes_in_both": int(both_assigned.sum()),
        "reference_module_ari_A": float(adjusted_rand_score(reference, labels_a)),
        "reference_module_ari_B": float(adjusted_rand_score(reference, labels_b)),
    }


def _edge_keys(edges: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(edges["gene_1"].astype(str), edges["gene_2"].astype(str)))


def _best_match_jaccard(a: pd.Series, b: pd.Series) -> float:
    modules_a = sorted(set(a) - {"M0"})
    modules_b = sorted(set(b) - {"M0"})
    if not modules_a and not modules_b:
        return 1.0
    if not modules_a or not modules_b:
        return 0.0
    members_a = {module: set(a.index[a == module]) for module in modules_a}
    members_b = {module: set(b.index[b == module]) for module in modules_b}
    similarity = np.zeros((len(modules_a), len(modules_b)), dtype=np.float64)
    for i, module_a in enumerate(modules_a):
        for j, module_b in enumerate(modules_b):
            union = members_a[module_a] | members_b[module_b]
            similarity[i, j] = len(members_a[module_a] & members_b[module_b]) / len(union)
    row_index, column_index = linear_sum_assignment(-similarity)
    return float(similarity[row_index, column_index].sum() / max(len(modules_a), len(modules_b)))