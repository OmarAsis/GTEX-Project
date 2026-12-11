"""Build the seven locked scientific figures used for the final project report."""

from __future__ import annotations

import json
import os
import shutil
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from shared.paths import PROCESSED

OUTPUT = PROCESSED / "final_figures"
PCA_SOURCE = PROCESSED / "eda_figures/pca_before_after_correction.png"
GO_BP_SOURCE = PROCESSED / "method_comparison/method_go_bp_enrichment.png"
STABILITY_SOURCE = PROCESSED / "method_comparison/method_stability_distributions.png"
os.environ.setdefault("MPLCONFIGDIR", str(PROCESSED / "mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

from shared.pipeline_utils import sha256, write_json

THRESHOLD = 0.65
CORRELATION_BINS = np.linspace(-1.0, 1.0, 161)
CORRELATION_BLOCK_SIZE = 96
LOCAL_NETWORK_CENTER = "ENSG00000100029"  # PES1, M001 hub rank 1
LOCAL_NETWORK_TOP_N = 15



def run() -> dict[str, Any]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PCA_SOURCE, OUTPUT / "01_dataset_pca.png")
    shutil.copy2(GO_BP_SOURCE, OUTPUT / "06_joint_fdr_go_bp.png")
    shutil.copy2(STABILITY_SOURCE, OUTPUT / "07_method_stability.png")

    qc = _preprocessing_qc_figure()
    expression = pd.read_parquet(PROCESSED / "muscle_logcpm_corrected_top5000.parquet")
    correlation = _pairwise_correlation_histograms(expression)
    network = _local_network_figure()
    modules = _module_overview_figure()

    figure_specs = [
        ("01_dataset_pca.png", "Dataset PCA before and after covariate correction", "GTEx v8 skeletal-muscle samples"),
        ("02_preprocessing_qc.png", "Expression and sample-correlation checks", "Filtered log1p(CPM); sample correlations use the locked final 5,000 × 803 matrix"),
        ("03_gene_correlation_distribution.png", "Pearson and Spearman pairwise gene-correlation distributions", "All unordered gene pairs; dashed lines mark the locked |r| = 0.65 cutoff"),
        ("04_local_network_ego.png", "PES1 local network", "15 strongest of 114 signed Pearson edges; edge labels report r"),
        ("05_module_overview.png", "Module sizes and eigengene relationships", "21 Pearson modules from the positive-edge Louvain graph"),
        ("06_joint_fdr_go_bp.png", "GO Biological Process enrichment comparison", "Top term per module; global BH correction across Pearson and Spearman tests"),
        ("07_method_stability.png", "Pearson/Spearman stability comparison", "100 shared stratified half-splits; distributions show repeated-split metrics"),
    ]
    figures = []
    for filename, title, note in figure_specs:
        path = OUTPUT / filename
        if not path.is_file():
            raise AssertionError(f"Final figure is missing: {filename}")
        figures.append({
            "filename": filename,
            "title": title,
            "note": note,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })

    lock = json.loads((PROCESSED / "final_scientific_results.json").read_text())
    if lock.get("status") != "LOCKED":
        raise ValueError("Final figures require the locked scientific results")
    manifest = {
        "status": "PASS",
        "analysis": "GTEx v8 skeletal muscle; Pearson primary; Spearman sensitivity; |r| ≥ 0.65",
        "figure_count": len(figures),
        "figures": figures,
        "recomputed_summaries": {
            "preprocessing_qc": qc,
            "pairwise_gene_correlations": correlation,
            "local_network": network,
            "module_overview": modules,
        },
        "sources": {
            "final_expression_matrix": "muscle_logcpm_corrected_top5000.parquet",
            "pearson_edges": "network_edges_pearson_abs0.65.parquet",
            "joint_go_bp_figure": "method_comparison/method_go_bp_enrichment.png",
            "method_stability_figure": "method_comparison/method_stability_distributions.png",
            "pca_figure": "eda_figures/pca_before_after_correction.png",
        },
    }
    write_json(OUTPUT / "final_figures.json", manifest, allow_nan=False)
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def _preprocessing_qc_figure() -> dict[str, Any]:
    filtered = pd.read_parquet(PROCESSED / "muscle_logcpm_filtered.parquet")
    final_expression = pd.read_parquet(PROCESSED / "muscle_logcpm_corrected_top5000.parquet")
    if final_expression.shape != (5_000, 803):
        raise ValueError(f"Unexpected locked expression shape: {final_expression.shape}")
    observations = filtered.to_numpy(dtype=np.float64, copy=False).ravel()
    sample_means = filtered.mean(axis=0).to_numpy(dtype=np.float64)
    sample_medians = filtered.median(axis=0).to_numpy(dtype=np.float64)
    sample_correlation = np.corrcoef(final_expression.to_numpy(dtype=np.float64, copy=False).T)
    sample_pairs = sample_correlation[np.triu_indices(sample_correlation.shape[0], k=1)]
    if not np.isfinite(sample_pairs).all():
        raise ValueError("Final-matrix sample correlations contain non-finite values")
    corr_quantiles = np.quantile(sample_pairs, [0.05, 0.5, 0.95])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    axes[0].hist(observations, bins=90, color="#4778a8", edgecolor="white", linewidth=0.2)
    axes[0].set(xlabel="log1p(CPM)", ylabel="Gene-sample observations", title="Filtered expression")
    axes[0].text(0.97, 0.96, f"{filtered.shape[0]:,} genes\n{filtered.shape[1]} samples",
                 transform=axes[0].transAxes, ha="right", va="top", fontsize=9)
    axes[1].hist(sample_means, bins=28, alpha=0.82, color="#4778a8", label="Mean")
    axes[1].hist(sample_medians, bins=28, alpha=0.70, color="#d47a3b", label="Median")
    axes[1].set(xlabel="log1p(CPM) per sample", ylabel="Samples", title="Sample expression summaries")
    axes[1].legend(frameon=False, fontsize=9)
    axes[2].hist(sample_pairs, bins=45, color="#498c78", edgecolor="white", linewidth=0.2)
    axes[2].axvline(corr_quantiles[1], color="#a74444", linestyle="--", linewidth=1.4,
                    label=f"Median {corr_quantiles[1]:.3f}")
    axes[2].set(xlabel="Pearson r across final selected genes", ylabel="Sample pairs",
                title="Sample correlation after correction")
    axes[2].legend(frameon=False, fontsize=9)
    fig.suptitle("Preprocessing and quality checks for the GTEx skeletal-muscle matrix", y=1.02, fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT / "02_preprocessing_qc.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return {
        "filtered_expression_shape_genes_by_samples": list(filtered.shape),
        "final_analysis_shape_genes_by_samples": list(final_expression.shape),
        "final_sample_pair_count": int(len(sample_pairs)),
        "final_sample_correlation_quantiles_05_median_95": corr_quantiles.tolist(),
    }


def _pairwise_correlation_histograms(expression: pd.DataFrame) -> dict[str, Any]:
    values = expression.to_numpy(dtype=np.float64, copy=False)
    pearson_z = _standardize_rows(values)
    ranked = rankdata(values, axis=1, method="average")
    spearman_z = _standardize_rows(np.asarray(ranked, dtype=np.float64))
    bins = CORRELATION_BINS
    pearson_hist = np.zeros(len(bins) - 1, dtype=np.int64)
    spearman_hist = np.zeros(len(bins) - 1, dtype=np.int64)
    pearson_edges = 0
    spearman_edges = 0
    gene_count, sample_count = values.shape
    pair_count = gene_count * (gene_count - 1) // 2

    for start in range(0, gene_count, CORRELATION_BLOCK_SIZE):
        stop = min(start + CORRELATION_BLOCK_SIZE, gene_count)
        pearson_block = pearson_z[start:stop] @ pearson_z.T / (sample_count - 1)
        spearman_block = spearman_z[start:stop] @ spearman_z.T / (sample_count - 1)
        np.clip(pearson_block, -1.0, 1.0, out=pearson_block)
        np.clip(spearman_block, -1.0, 1.0, out=spearman_block)
        for local_index, gene_index in enumerate(range(start, stop)):
            if gene_index + 1 >= gene_count:
                continue
            p_values = pearson_block[local_index, gene_index + 1:]
            s_values = spearman_block[local_index, gene_index + 1:]
            pearson_hist += np.histogram(p_values, bins=bins)[0]
            spearman_hist += np.histogram(s_values, bins=bins)[0]
            pearson_edges += int(np.count_nonzero(np.abs(p_values) >= THRESHOLD))
            spearman_edges += int(np.count_nonzero(np.abs(s_values) >= THRESHOLD))

    if int(pearson_hist.sum()) != pair_count or int(spearman_hist.sum()) != pair_count:
        raise AssertionError("Correlation histograms do not cover every unordered gene pair")
    if pearson_edges != 23_751 or spearman_edges != 14_687:
        raise AssertionError(
            f"Correlation tails differ from locked edge counts: Pearson={pearson_edges}, "
            f"Spearman={spearman_edges}"
        )

    centers = (bins[:-1] + bins[1:]) / 2
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.step(centers, pearson_hist, where="mid", color="#336fa3", linewidth=1.8, label="Pearson")
    ax.step(centers, spearman_hist, where="mid", color="#d47a3b", linewidth=1.8, label="Spearman")
    for threshold in (-THRESHOLD, THRESHOLD):
        ax.axvline(threshold, color="#4b5563", linestyle="--", linewidth=1.1)
    ax.set_yscale("log")
    ax.set(
        xlabel="Gene–gene correlation across 803 samples",
        ylabel="Unordered gene pairs per bin (log scale)",
        title="Full pairwise correlation distribution: Pearson and Spearman",
        xlim=(-1, 1),
    )
    ax.text(
        0.02, 0.96,
        f"{pair_count:,} gene pairs\n|r| ≥ {THRESHOLD:.2f}: Pearson {pearson_edges:,} · Spearman {spearman_edges:,}",
        transform=ax.transAxes, va="top", ha="left", fontsize=10,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#d9e0e8", "alpha": 0.94},
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", which="both", alpha=0.18)
    fig.tight_layout()
    destination = OUTPUT / "03_gene_correlation_distribution.png"
    fig.savefig(destination, dpi=220)
    plt.close(fig)
    return {
        "pairs": pair_count,
        "pearson_edges_abs_threshold": pearson_edges,
        "spearman_edges_abs_threshold": spearman_edges,
        "bins": len(bins) - 1,
    }


def _standardize_rows(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=1, keepdims=True)
    standard_deviation = centered.std(axis=1, ddof=1, keepdims=True)
    if not np.isfinite(standard_deviation).all() or (standard_deviation == 0).any():
        raise ValueError("A gene has zero or invalid sample variance")
    return centered / standard_deviation


def _local_network_figure() -> dict[str, Any]:
    edges = pd.read_parquet(PROCESSED / "network_edges_pearson_abs0.65.parquet")
    membership = pd.read_parquet(PROCESSED / "module_membership_louvain_res1.0.parquet").set_index("gene_id")
    hubs = pd.read_parquet(PROCESSED / "network_hubs_pearson_abs0.65.parquet").set_index("gene_id")
    # gene_symbols stores Ensembl IDs directly in its named index.
    symbol_series = pd.read_parquet(PROCESSED / "gene_symbols.parquet")["symbol"]
    center = LOCAL_NETWORK_CENTER
    center_symbol = str(symbol_series.loc[center])
    local_edges = edges.loc[(edges["gene_1"].eq(center)) | (edges["gene_2"].eq(center))].copy()
    if len(local_edges) != int(hubs.loc[center, "degree"]):
        raise ValueError("PES1 signed degree does not match its locked edge-list incidence count")
    local_edges["neighbor_id"] = np.where(local_edges["gene_1"].eq(center), local_edges["gene_2"], local_edges["gene_1"])
    local_edges = local_edges.sort_values(
        ["r"], key=lambda values: values.abs(), ascending=False, kind="mergesort"
    ).head(LOCAL_NETWORK_TOP_N)
    if len(local_edges) != LOCAL_NETWORK_TOP_N:
        raise ValueError("PES1 does not have the expected number of threshold-passing ego edges")

    neighbors = local_edges["neighbor_id"].astype(str).tolist()
    graph = nx.Graph()
    graph.add_node(center)
    for row in local_edges.itertuples(index=False):
        graph.add_edge(center, str(row.neighbor_id), r=float(row.r), weight=abs(float(row.r)))

    positions = {center: np.array([0.0, 0.0])}
    for index, gene_id in enumerate(neighbors):
        angle = -np.pi / 2 + 2 * np.pi * index / len(neighbors)
        positions[gene_id] = np.array([np.cos(angle), np.sin(angle)])

    fig, ax = plt.subplots(figsize=(11, 9))
    for row in local_edges.itertuples(index=False):
        neighbor = str(row.neighbor_id)
        value = float(row.r)
        start, end = positions[center], positions[neighbor]
        color = "#28866d" if value >= 0 else "#bf5c60"
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color,
                linewidth=1.0 + 3.0 * (abs(value) - THRESHOLD) / (1 - THRESHOLD),
                alpha=0.80, zorder=1, linestyle="-" if value >= 0 else "--")
        midpoint = start * 0.62 + end * 0.38
        tangent = np.array([-end[1], end[0]])
        ax.text(midpoint[0] + tangent[0] * 0.025, midpoint[1] + tangent[1] * 0.025,
                f"{value:+.2f}", fontsize=7, ha="center", va="center", color="#465466",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}, zorder=2)

    module_by_gene = membership["module_id"].astype(str).to_dict()
    degree_by_gene = hubs["degree"].astype(int).to_dict()
    node_ids = [center, *neighbors]
    node_colors = []
    node_sizes = []
    for gene_id in node_ids:
        if gene_id == center:
            node_colors.append("#e4a548")
            node_sizes.append(570)
        else:
            module_id = module_by_gene.get(gene_id, "M0")
            node_colors.append("#4778a8" if module_id == "M001" else "#8b9aad" if module_id == "M0" else "#d47a3b")
            node_sizes.append(220 + 5 * np.sqrt(degree_by_gene.get(gene_id, 0)))
    node_collection = nx.draw_networkx_nodes(
        graph, positions, nodelist=node_ids, node_color=node_colors,
        node_size=node_sizes, edgecolors="white", linewidths=1.4, ax=ax,
    )
    node_collection.set_zorder(3)
    labels = {gene_id: str(symbol_series.loc[gene_id]) for gene_id in node_ids}
    label_artists = nx.draw_networkx_labels(
        graph, positions, labels=labels, font_size=8.3,
        font_weight="bold", ax=ax,
    )
    for label_artist in label_artists.values():
        label_artist.set_zorder(4)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#e4a548", markeredgecolor="white", label="Selected hub PES1", markersize=10),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4778a8", markeredgecolor="white", label="M001 member", markersize=9),
        Line2D([0], [0], color="#28866d", label="Positive correlation"),
        Line2D([0], [0], color="#bf5c60", linestyle="--", label="Negative correlation"),
    ], frameon=False, loc="upper right")
    ax.set_title(f"PES1 local network · 15 strongest of {int(hubs.loc[center, 'degree'])} locked edges\nPearson across 803 samples · |r| ≥ {THRESHOLD:.2f}", pad=18)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.28, 1.28)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT / "04_local_network_ego.png", dpi=240)
    plt.close(fig)
    return {
        "center_symbol": center_symbol,
        "center_module": module_by_gene[center],
        "center_full_degree": int(hubs.loc[center, "degree"]),
        "displayed_direct_edges": int(len(local_edges)),
        "neighbors": [str(symbol_series.loc[gene_id]) for gene_id in neighbors],
    }


def _module_overview_figure() -> dict[str, Any]:
    summary = pd.read_parquet(PROCESSED / "module_summary_louvain_res1.0.parquet")
    ordered = summary.sort_values(["n_genes", "module_id"], ascending=[False, True], kind="mergesort")
    module_ids = ordered["module_id"].astype(str).tolist()
    # The correlation parquet already carries module IDs on rows and columns.
    similarity = pd.read_parquet(PROCESSED / "module_eigengene_correlations_louvain_res1.0.parquet")
    similarity = similarity.reindex(index=module_ids, columns=module_ids)
    if similarity.shape != (21, 21) or not np.isfinite(similarity.to_numpy(dtype=float)).all():
        raise ValueError("Module eigengene-correlation matrix does not match 21 reportable modules")

    fig, (ax_size, ax_corr) = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={"width_ratios": [1.05, 1]})
    bars = ax_size.barh(ordered["module_id"], ordered["n_genes"], color="#4778a8")
    ax_size.invert_yaxis()
    ax_size.set(xlabel="Genes assigned", ylabel="Pearson module", title="Reported module sizes")
    ax_size.grid(axis="x", alpha=0.2)
    ax_size.bar_label(bars, labels=[f"{value:,}" for value in ordered["n_genes"]], padding=3, fontsize=8)
    image = ax_corr.imshow(similarity.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1,
                           interpolation="nearest", aspect="equal")
    ax_corr.set_xticks(range(len(module_ids)), module_ids, rotation=90, fontsize=7)
    ax_corr.set_yticks(range(len(module_ids)), module_ids, fontsize=7)
    ax_corr.set(title="Module eigengene correlation", xlabel="Module", ylabel="Module")
    fig.colorbar(image, ax=ax_corr, label="Pearson r", shrink=0.78, pad=0.02)
    fig.suptitle("Locked Pearson modules at positive r ≥ 0.65", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT / "05_module_overview.png", dpi=230)
    plt.close(fig)
    return {
        "modules": len(summary),
        "genes_assigned": int(summary["n_genes"].sum()),
        "largest_module": str(ordered.iloc[0]["module_id"]),
        "largest_module_genes": int(ordered.iloc[0]["n_genes"]),
        "module_order_for_heatmap": module_ids,
    }

if __name__ == "__main__":
    run()
