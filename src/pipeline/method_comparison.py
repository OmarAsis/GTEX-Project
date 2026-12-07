"""Compare Pearson and Spearman networks, modules, stability, and ORA (v2)."""

from __future__ import annotations

import json
import os
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


from pipeline.enrichment_analysis import (
    LIBRARIES,
    MIN_OVERLAP_TO_REPORT,
    _bh_fdr,
    _load_gene_sets,
    _run_ora_for_library,
    _term_matrix,
)
from shared.paths import PROCESSED

os.environ.setdefault("MPLCONFIGDIR", str(PROCESSED / "mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from shared.pipeline_utils import write_json, edge_keys, top_edge_keys

OUTPUT = PROCESSED / "method_comparison"
STABILITY = PROCESSED / "stability"
THRESHOLD = 0.65
RESOLUTION = 1.0
MIN_MODULE_SIZE = 10
RANDOM_STATE = 42
TOP_K = 5_000
TOP_HUBS = 15



def run() -> dict[str, Any]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    expression = pd.read_parquet(PROCESSED / "muscle_logcpm_corrected_top5000.parquet")
    symbols = pd.read_parquet(PROCESSED / "gene_symbols.parquet")["symbol"].reindex(expression.index)
    pearson_edges = pd.read_parquet(PROCESSED / "network_edges_pearson_abs0.65.parquet")
    spearman_edges = pd.read_parquet(PROCESSED / "network_edges_spearman_abs0.65.parquet")
    pearson_membership = pd.read_parquet(PROCESSED / "module_membership_louvain_res1.0.parquet")
    pearson_summary = pd.read_parquet(PROCESSED / "module_summary_louvain_res1.0.parquet")
    if expression.shape != (5_000, 803) or symbols.isna().any() or symbols.duplicated().any():
        raise ValueError("Method comparison inputs do not match the locked unique gene matrix")
    genes = expression.index.astype(str).tolist()
    spearman_membership, spearman_summary, spearman_structure = _partition_modules(genes, spearman_edges)
    spearman_membership.to_parquet(OUTPUT / "module_membership_spearman_abs0.65.parquet", index=False)
    spearman_summary.to_parquet(OUTPUT / "module_summary_spearman_abs0.65.parquet", index=False)

    p_sets, s_sets = edge_keys(pearson_edges), edge_keys(spearman_edges)
    shared = p_sets & s_sets
    union = p_sets | s_sets
    p_index = pearson_edges.set_index(["gene_1", "gene_2"])["r"]
    s_index = spearman_edges.set_index(["gene_1", "gene_2"])["r"]
    common = sorted(shared)
    shared_p = np.asarray([p_index.loc[key] for key in common], dtype=float)
    shared_s = np.asarray([s_index.loc[key] for key in common], dtype=float)
    top_k = min(TOP_K, len(pearson_edges), len(spearman_edges))
    pearson_labels = pearson_membership.set_index("gene_id")["module_id"].astype("string").reindex(genes)
    spearman_labels = spearman_membership.set_index("gene_id")["module_id"].astype("string").reindex(genes)
    module_jaccard, _ = _best_match(pearson_labels, spearman_labels)
    assigned_p, assigned_s = pearson_labels != "M0", spearman_labels != "M0"
    assigned_union = assigned_p | assigned_s
    structural_comparison = {
        "full_network_edge_jaccard": float(len(shared) / len(union)) if union else 1.0,
        "full_network_shared_edges": int(len(shared)),
        "top_edges_k": int(top_k),
        "full_network_top_edge_overlap": float(len(top_edge_keys(pearson_edges, top_k) & top_edge_keys(spearman_edges, top_k)) / top_k) if top_k else None,
        "shared_edge_weight_pearson_r": float(np.corrcoef(shared_p, shared_s)[0, 1]) if len(common) > 1 else None,
        "shared_edge_sign_concordance": float(np.mean(np.sign(shared_p) == np.sign(shared_s))) if common else None,
        "full_partition_ari_all_genes_m0_as_label": float(adjusted_rand_score(pearson_labels, spearman_labels)),
        "full_partition_best_match_module_jaccard_macro": module_jaccard,
        "full_assigned_gene_jaccard": float((assigned_p & assigned_s).sum() / assigned_union.sum()) if assigned_union.any() else 1.0,
    }

    combined_enrichment, enrichment_summary, library_metadata = _enrichment_comparison(
        symbols, {"Pearson": pearson_membership, "Spearman": spearman_membership}
    )
    combined_enrichment.to_parquet(OUTPUT / "module_enrichment_pearson_spearman.parquet", index=False)
    module_hubs = _module_hub_comparison(pearson_membership, spearman_membership)
    module_hubs.to_parquet(OUTPUT / "module_hub_method_overlap.parquet", index=False)

    pearson_repeat = pd.read_parquet(STABILITY / "stability_repeat_metrics.parquet")
    spearman_repeat = pd.read_parquet(STABILITY / "spearman" / "spearman_repeat_metrics.parquet")
    stability = pd.concat([
        pearson_repeat.assign(method="Pearson"), spearman_repeat.assign(method="Spearman")
    ], ignore_index=True)

    structure = []
    for method, edges, membership, module_summary, modules in [
        ("Pearson", pearson_edges, pearson_membership, pearson_summary,
         int(pearson_membership.loc[pearson_membership["module_id"] != "M0", "module_id"].nunique())),
        ("Spearman", spearman_edges, spearman_membership, spearman_summary, int(spearman_structure["module_count_size_at_least_10"])),
    ]:
        go = enrichment_summary[method]
        positive = int(edges["r"].ge(THRESHOLD).sum())
        negative = int(edges["r"].le(-THRESHOLD).sum())
        struct = spearman_structure if method == "Spearman" else json.loads((PROCESSED / "module_analysis.json").read_text())["selected_resolution"]
        structure.append({
            "method": method,
            "threshold_abs_r": THRESHOLD,
            "full_data_edges_abs_threshold": int(len(edges)),
            "positive_edges": positive,
            "negative_edges": negative,
            "modules_size_at_least_10": modules,
            "genes_in_modules": int(membership["module_id"].ne("M0").sum()),
            "median_module_size": float(module_summary["n_genes"].median()),
            "largest_module_size": int(module_summary["n_genes"].max()),
            "modularity_q_positive_graph": float(struct["modularity_q"]),
            "median_split_edge_jaccard": float(stability.loc[stability["method"] == method, "thresholded_edge_jaccard"].median()),
            "median_split_top_edge_overlap": float(stability.loc[stability["method"] == method, "top_edge_overlap_fraction"].median()),
            "median_split_shared_edge_weight_correlation": float(stability.loc[stability["method"] == method, "shared_edge_weight_pearson_r"].median()),
            "median_split_module_ari_all_genes": float(stability.loc[stability["method"] == method, "module_ari_all_genes_m0_as_label"].median()),
            "median_split_module_ari_assigned_in_both": float(stability.loc[stability["method"] == method, "module_ari_assigned_in_both"].median()),
            "median_split_assigned_gene_jaccard": float(stability.loc[stability["method"] == method, "assigned_gene_jaccard"].median()),
            "median_split_best_match_module_jaccard": float(stability.loc[stability["method"] == method, "best_match_module_jaccard_macro"].median()),
            "GO_BP_global_fdr_terms_across_both_methods": go["global_fdr_GO_BP_hits"],
            "modules_with_GO_BP_global_fdr_hit": go["modules_with_global_GO_BP_hit"],
            "fraction_modules_with_GO_BP_global_fdr_hit": go["fraction_modules_with_global_GO_BP_hit"],
            "global_fdr_hits_all_libraries_across_both_methods": go["global_fdr_hits_all_libraries"],
        })
    structure_df = pd.DataFrame(structure)
    structure_df.to_csv(OUTPUT / "method_comparison_results.csv", index=False)

    figures = _plot_comparison(stability, structure_df, module_hubs, combined_enrichment)
    report = {
        "status": "PASS",
        "design": {
            "methods": ["Pearson", "Spearman"], "threshold_abs_r": THRESHOLD,
            "sample_splits": 100, "split_seed": RANDOM_STATE,
            "split_stratification": "DTHHRDY including Missing",
            "genes": 5_000, "samples": 803,
            "module_rule": "positive correlation edges; weighted Louvain; resolution 1.0; seed 42; minimum reported size 10",
            "enrichment_background": "all 5,000 unique selected gene symbols",
            "enrichment_family": "global Benjamini-Hochberg correction across all Pearson and Spearman module × library × term tests",
            "minimum_reported_overlap": MIN_OVERLAP_TO_REPORT,
            "threshold_status": "provisional pending final scientific lock",
        },
        "full_network_and_module_comparison": structural_comparison,
        "methods": {row["method"]: row for row in structure},
        "enrichment": enrichment_summary,
        "enrichment_library_snapshots": library_metadata,
        "module_hub_overlap": {
            "matched_modules": int(len(module_hubs)),
            "median_module_gene_jaccard": float(module_hubs["module_gene_jaccard"].median()) if len(module_hubs) else None,
            "median_top_hub_jaccard": float(module_hubs["top_hub_jaccard"].median()) if len(module_hubs) else None,
            "per_module_table": "module_hub_method_overlap.parquet",
        },
        "outputs": {
            "spearman_membership": "module_membership_spearman_abs0.65.parquet",
            "spearman_module_summary": "module_summary_spearman_abs0.65.parquet",
            "combined_enrichment": "module_enrichment_pearson_spearman.parquet",
            "method_results_table": "method_comparison_results.csv",
            "figures": figures,
        },
    }
    write_json(OUTPUT / "method_comparison.json", report, allow_nan=False)
    print(json.dumps({
        "status": report["status"],
        "full_network_and_module_comparison": report["full_network_and_module_comparison"],
        "results_table": structure_df.to_dict(orient="records"),
        "enrichment": {method: {key: value for key, value in summary.items() if key != "top_GO_BP_terms"}
                       for method, summary in enrichment_summary.items()},
        "module_hub_overlap": report["module_hub_overlap"],
        "outputs": report["outputs"],
    }, indent=2, allow_nan=False), flush=True)
    return report


def _partition_modules(genes: list[str], edges: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    graph = nx.Graph()
    graph.add_nodes_from(genes)
    positive = edges.loc[edges["r"] >= THRESHOLD]
    graph.add_edges_from(
        (str(row.gene_1), str(row.gene_2), {"weight": float(row.r)})
        for row in positive.itertuples(index=False)
    )
    communities = list(nx.community.louvain_communities(
        graph, weight="weight", resolution=RESOLUTION, seed=RANDOM_STATE
    ))
    ordered = sorted(communities, key=lambda group: (-len(group), min(group)))
    eligible = [group for group in ordered if len(group) >= MIN_MODULE_SIZE]
    eligible_position = {frozenset(group): f"M{i:03d}" for i, group in enumerate(eligible, start=1)}
    membership_by_gene: dict[str, dict[str, Any]] = {}
    for position, group in enumerate(ordered, start=1):
        community_id = f"C{position:04d}"
        module_id = eligible_position.get(frozenset(group), "M0")
        for gene in group:
            membership_by_gene[gene] = {
                "gene_id": gene,
                "community_id": community_id,
                "module_id": module_id,
                "community_size": len(group),
            }
    membership = pd.DataFrame([membership_by_gene[gene] for gene in genes])
    module_by_gene = membership.set_index("gene_id")["module_id"]
    within_degree: dict[str, int] = {gene: 0 for gene in genes}
    within_strength: dict[str, float] = {gene: 0.0 for gene in genes}
    internal_weights: dict[str, list[float]] = {module: [] for module in eligible_position.values()}
    for edge in positive.itertuples(index=False):
        gene_a, gene_b = str(edge.gene_1), str(edge.gene_2)
        module_a, module_b = module_by_gene.loc[gene_a], module_by_gene.loc[gene_b]
        if module_a == module_b and module_a != "M0":
            within_degree[gene_a] += 1
            within_degree[gene_b] += 1
            within_strength[gene_a] += float(edge.r)
            within_strength[gene_b] += float(edge.r)
            internal_weights[module_a].append(float(edge.r))
    membership["within_module_degree"] = membership["gene_id"].map(within_degree).astype(int)
    membership["within_module_strength"] = membership["gene_id"].map(within_strength).astype(float)

    module_rows = []
    for module in eligible_position.values():
        selected = membership.loc[membership["module_id"] == module]
        size = int(len(selected))
        weights = internal_weights[module]
        top = selected.sort_values(
            ["within_module_degree", "within_module_strength", "gene_id"],
            ascending=[False, False, True], kind="mergesort",
        ).head(3)
        module_rows.append({
            "module_id": module,
            "n_genes": size,
            "n_internal_edges": int(len(weights)),
            "internal_density": float(len(weights) / (size * (size - 1) / 2)),
            "mean_intramodule_degree": float(selected["within_module_degree"].mean()),
            "mean_intramodule_strength": float(selected["within_module_strength"].mean()),
            "mean_r_within_module": float(np.mean(weights)) if weights else None,
            "top_hubs": top[["gene_id", "within_module_degree"]].to_dict(orient="records"),
        })
    modularity = float(nx.community.modularity(graph, communities, weight="weight", resolution=RESOLUTION))
    summary = {
        "module_count_size_at_least_10": int(len(module_rows)),
        "assigned_genes": int(membership["module_id"].ne("M0").sum()),
        "m0_genes": int(membership["module_id"].eq("M0").sum()),
        "largest_module": int(max((row["n_genes"] for row in module_rows), default=0)),
        "median_module_size": float(np.median([row["n_genes"] for row in module_rows])) if module_rows else None,
        "modularity_q": modularity,
        "communities_all_sizes": int(len(communities)),
    }
    return membership, pd.DataFrame(module_rows), summary


def _best_match(reference: pd.Series, other: pd.Series) -> tuple[float, dict[str, str]]:
    modules_a = sorted(set(reference) - {"M0"})
    modules_b = sorted(set(other) - {"M0"})
    if not modules_a or not modules_b:
        return (0.0, {})
    sets_a = {module: set(reference.index[reference == module]) for module in modules_a}
    sets_b = {module: set(other.index[other == module]) for module in modules_b}
    scores = np.zeros((len(modules_a), len(modules_b)), dtype=np.float64)
    for i, module_a in enumerate(modules_a):
        for j, module_b in enumerate(modules_b):
            union = sets_a[module_a] | sets_b[module_b]
            scores[i, j] = len(sets_a[module_a] & sets_b[module_b]) / len(union) if union else 0.0
    rows, cols = linear_sum_assignment(-scores)
    mapping = {modules_a[row]: modules_b[col] for row, col in zip(rows, cols)}
    return float(scores[rows, cols].sum() / max(len(modules_a), len(modules_b))), mapping


def _enrichment_comparison(
    symbols: pd.Series,
    membership_by_method: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    background = sorted(symbols.astype(str).unique().tolist())
    if len(background) != 5_000 or symbols.duplicated().any():
        raise ValueError("Enrichment comparison requires the same 5,000 unique gene symbols")
    source_report = json.loads((PROCESSED / "enrichment" / "enrichment_analysis.json").read_text())
    pearson_raw = pd.read_parquet(PROCESSED / "enrichment" / "module_enrichment_all_tests.parquet")
    pearson_raw = pearson_raw.assign(method="Pearson")
    gene_to_symbol = symbols.astype(str).to_dict()
    spearman_membership = membership_by_method["Spearman"]
    spearman_modules = sorted(
        spearman_membership.loc[spearman_membership["module_id"] != "M0", "module_id"].unique(),
        key=lambda value: int(value[1:]),
    )
    module_symbols = {
        module: sorted({gene_to_symbol[gene] for gene in spearman_membership.loc[
            spearman_membership["module_id"] == module, "gene_id"
        ]})
        for module in spearman_modules
    }
    if any(len(values) < MIN_MODULE_SIZE for values in module_symbols.values()):
        raise AssertionError("A Spearman module is below the locked minimum size")
    library_metadata: dict[str, Any] = {}
    spearman_rows = []
    for library, config in LIBRARIES.items():
        gene_sets, metadata = _load_gene_sets(config["name"])
        expected_hash = source_report["libraries"][library]["source_file_sha256"]
        if metadata["source_file_sha256"] != expected_hash:
            raise AssertionError(f"{library} library snapshot differs from the saved enrichment input")
        terms, matrix, term_sizes, term_genes = _term_matrix(gene_sets, background)
        result = _run_ora_for_library(
            library, terms, matrix, term_sizes, term_genes, background, module_symbols
        )
        spearman_rows.append(result)
        library_metadata[library] = {
            **metadata,
            "source": config["source"],
            "terms_tested_per_module": int(len(terms)),
        }
    spearman_raw = pd.concat(spearman_rows, ignore_index=True).assign(method="Spearman")
    combined = pd.concat([pearson_raw, spearman_raw], ignore_index=True, sort=False)
    combined["fdr_global_both_methods"] = _bh_fdr(combined["p_value"].to_numpy(dtype=np.float64))
    combined["reported_overlap"] = combined["overlap"] >= MIN_OVERLAP_TO_REPORT
    combined["significant_global_both_methods"] = combined["reported_overlap"] & (combined["fdr_global_both_methods"] < 0.05)
    comparison = {}
    for method in ["Pearson", "Spearman"]:
        selected = combined.loc[combined["method"] == method]
        bp = selected.loc[selected["library"] == "GO_BP"]
        hits = bp.loc[bp["significant_global_both_methods"]]
        module_ids = sorted(selected["module_id"].unique(), key=lambda value: int(value[1:]))
        per_module = hits.groupby("module_id").size()
        comparison[method] = {
            "tests_across_all_libraries": int(len(selected)),
            "global_fdr_hits_all_libraries": int(selected["significant_global_both_methods"].sum()),
            "global_fdr_GO_BP_hits": int(len(hits)),
            "modules_tested": len(module_ids),
            "modules_with_global_GO_BP_hit": int(per_module.size),
            "fraction_modules_with_global_GO_BP_hit": float(per_module.size / len(module_ids)) if module_ids else 0.0,
            "modules_with_global_GO_BP_hit_ids": per_module.index.tolist(),
            "top_GO_BP_terms": hits.sort_values("fdr_global_both_methods").head(25)[
                ["module_id", "term", "overlap", "fdr_global_both_methods", "overlap_genes"]
            ].to_dict(orient="records"),
        }
    return combined, comparison, library_metadata


def _module_hub_comparison(
    pearson_membership: pd.DataFrame,
    spearman_membership: pd.DataFrame,
) -> pd.DataFrame:
    pearson_labels = pearson_membership.set_index("gene_id")["module_id"]
    spearman_labels = spearman_membership.set_index("gene_id")["module_id"]
    _, mapping = _best_match(pearson_labels, spearman_labels)
    pearson_index = pearson_membership.set_index("gene_id")
    spearman_index = spearman_membership.set_index("gene_id")
    rows = []
    for pearson_module, spearman_module in mapping.items():
        p_genes = set(pearson_index.index[pearson_index["module_id"] == pearson_module])
        s_genes = set(spearman_index.index[spearman_index["module_id"] == spearman_module])
        p_hubs = set(pearson_index.loc[list(p_genes)].sort_values(
            ["within_module_degree", "within_module_strength", "gene_id"],
            ascending=[False, False, True], kind="mergesort"
        ).head(TOP_HUBS).index)
        s_hubs = set(spearman_index.loc[list(s_genes)].sort_values(
            ["within_module_degree", "within_module_strength", "gene_id"],
            ascending=[False, False, True], kind="mergesort"
        ).head(TOP_HUBS).index)
        union = p_hubs | s_hubs
        intersection = p_hubs & s_hubs
        rows.append({
            "pearson_module_id": pearson_module,
            "spearman_module_id": spearman_module,
            "module_gene_jaccard": len(p_genes & s_genes) / len(p_genes | s_genes),
            "pearson_top_hub_count": len(p_hubs),
            "spearman_top_hub_count": len(s_hubs),
            "shared_top_hub_count": len(intersection),
            "top_hub_jaccard": len(intersection) / len(union) if union else 1.0,
            "pearson_top_hubs": ";".join(sorted(p_hubs)),
            "spearman_top_hubs": ";".join(sorted(s_hubs)),
        })
    return pd.DataFrame(rows)


def _plot_comparison(stability: pd.DataFrame, structure: pd.DataFrame,
                     module_table: pd.DataFrame, enrichment: pd.DataFrame) -> list[str]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figures = []
    metrics = [
        ("thresholded_edge_jaccard", "Half-split edge Jaccard"),
        ("top_edge_overlap_fraction", "Top-5,000 edge overlap"),
        ("module_ari_all_genes_m0_as_label", "All-gene module ARI"),
        ("best_match_module_jaccard_macro", "Best-match module Jaccard"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        values = [stability.loc[stability["method"] == method, metric].dropna().to_numpy(dtype=float)
                  for method in ["Pearson", "Spearman"]]
        boxes = ax.boxplot(
            values, tick_labels=["Pearson", "Spearman"], showfliers=False, patch_artist=True
        )
        for box, color in zip(boxes["boxes"], ["#4778a8", "#d57a45"]):
            box.set_facecolor(color)
            box.set_alpha(0.75)
        for median in boxes["medians"]:
            median.set_color("black")
        ax.set(title=title, ylabel="Score", ylim=(0, 1))
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Method stability on the same 100 stratified sample splits", y=1.01)
    fig.tight_layout()
    name = "method_stability_distributions.png"
    fig.savefig(OUTPUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures.append(name)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7))
    for ax, column, title in [
        (axes[0], "full_data_edges_abs_threshold", "Full-data |r| ≥ 0.65 edges"),
        (axes[1], "modules_size_at_least_10", "Modules (size ≥ 10)"),
        (axes[2], "modules_with_GO_BP_global_fdr_hit", "Modules with global-FDR GO BP hits"),
    ]:
        bars = ax.bar(structure["method"], structure[column], color=["#4778a8", "#d57a45"])
        ax.set(title=title, ylabel="Count")
        ax.bar_label(bars, padding=2, fontsize=8)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Network size, module structure, and enrichment yield", y=1.02)
    fig.tight_layout()
    name = "method_structure_enrichment.png"
    fig.savefig(OUTPUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures.append(name)

    assigned = module_table.loc[module_table["pearson_module_id"].notna()].copy()
    if not assigned.empty:
        modules = assigned.sort_values("pearson_module_id", key=lambda s: s.map(lambda x: int(str(x)[1:])))
        y = np.arange(len(modules))
        fig, ax = plt.subplots(figsize=(9, max(7, 0.33 * len(modules))))
        ax.scatter(modules["module_gene_jaccard"], y - 0.12, label="Module membership", color="#4778a8")
        ax.scatter(modules["top_hub_jaccard"], y + 0.12, label="Top-15 hubs", color="#d57a45")
        ax.set_yticks(y, modules["pearson_module_id"])
        ax.set_xlim(0, 1)
        ax.set(xlabel="Jaccard overlap with matched Spearman module/hubs", ylabel="Pearson module",
               title="Module and hub overlap between methods")
        ax.grid(axis="x", alpha=0.2)
        ax.legend(frameon=False)
        fig.tight_layout()
        name = "method_module_hub_overlap.png"
        fig.savefig(OUTPUT / name, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figures.append(name)

    hits = enrichment.loc[
        enrichment["significant_global_both_methods"] & (enrichment["library"] == "GO_BP")
    ].copy()
    if not hits.empty:
        selected_rows = []
        for (method, module), group in hits.groupby(["method", "module_id"], sort=False):
            selected_rows.append(group.sort_values("fdr_global_both_methods").head(1))
        top = pd.concat(selected_rows, ignore_index=True)
        top["label"] = top.apply(lambda row: f"{row.method} {row.module_id}: {row.term}", axis=1)
        top = top.sort_values(["method", "fdr_global_both_methods"], ascending=[True, True], kind="mergesort")
        fig, ax = plt.subplots(figsize=(15, max(7, 0.28 * len(top))))
        positions = np.arange(len(top))
        dots = ax.scatter(
            -np.log10(np.maximum(top["fdr_global_both_methods"], np.finfo(float).tiny)),
            positions,
            s=35 + 10 * np.sqrt(top["overlap"].to_numpy(dtype=float)),
            c=(top["method"] == "Spearman").astype(int), cmap="coolwarm", vmin=0, vmax=1,
            edgecolors="white", linewidths=0.4,
        )
        ax.set_yticks(positions, top["label"], fontsize=7.5)
        ax.set(xlabel="−log10(FDR adjusted across both methods)", ylabel="Top global-FDR GO BP term per module",
               title="Biological coherence comparison (one top GO BP term per enriched module)")
        ax.grid(axis="x", alpha=0.2)
        colorbar = fig.colorbar(dots, ax=ax, ticks=[0, 1], label="Method")
        colorbar.set_ticklabels(["Pearson", "Spearman"])
        fig.tight_layout()
        name = "method_go_bp_enrichment.png"
        fig.savefig(OUTPUT / name, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figures.append(name)
    return figures

if __name__ == "__main__":
    run()
