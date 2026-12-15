"""Data and gene-search services for the interactive co-expression explorer."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Any

import numpy as np
import pandas as pd


from shared.paths import PROCESSED, SRC_ROOT

ROOT = SRC_ROOT
MATRIX_PATH = PROCESSED / "muscle_logcpm_corrected_top5000.parquet"
SYMBOL_PATH = PROCESSED / "gene_symbols.parquet"
MEMBERSHIP_PATH = PROCESSED / "module_membership_louvain_res1.0.parquet"
MODULE_SUMMARY_PATH = PROCESSED / "module_summary_louvain_res1.0.parquet"
PRIMARY_EDGES_PATH = PROCESSED / "network_edges_pearson_abs0.65.parquet"
PRIMARY_HUBS_PATH = PROCESSED / "network_hubs_pearson_abs0.65.parquet"
JOINT_ENRICHMENT_PATH = PROCESSED / "method_comparison/module_enrichment_pearson_spearman.parquet"
LOCK_PATH = PROCESSED / "final_scientific_results.json"
MAX_NEIGHBORS = 100
DEFAULT_NEIGHBORS = 20
MAX_LOCAL_NETWORK_NEIGHBORS = 50
MAX_MODULE_VISUALIZATION_NODES = 30
DEFAULT_MODULE_TOP_GENES = 15
ENRICHMENT_LIBRARIES = {
    "GO_BP": "GO Biological Process",
    "GO_MF": "GO Molecular Function",
    "GO_CC": "GO Cellular Component",
    "KEGG": "KEGG pathways",
    "Reactome": "Reactome pathways",
    "Hallmark": "MSigDB Hallmark",
}
GENE_QUERY_MAX_LENGTH = 64
_ENSEMBL_RE = re.compile(r"^ENSG\d{11}$", flags=re.IGNORECASE)


@dataclass(frozen=True)
class ExplorerData:
    genes: tuple[str, ...]
    symbols: tuple[str, ...]
    symbols_upper: tuple[str, ...]
    normalized_expression: np.ndarray
    gene_positions: dict[str, int]
    symbol_to_gene: dict[str, str]
    membership: pd.DataFrame
    module_summaries: dict[str, dict[str, Any]]
    primary_edges: pd.DataFrame
    signed_network_degree: dict[str, int]
    signed_network_weighted_degree: dict[str, float]
    module_ids: tuple[str, ...]
    hub_ranks: dict[str, int]
    enrichment_hits: pd.DataFrame
    threshold: float


def _safe_number(value: Any) -> float | int | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    number = float(value)
    return number if np.isfinite(number) else None


@lru_cache(maxsize=1)
def load_explorer_data() -> ExplorerData:
    """Load the locked analysis assets once and prepare normalized rows for Pearson search."""
    if not LOCK_PATH.is_file():
        raise FileNotFoundError("Final scientific lock is missing; run src/pipeline/final_scientific_lock.py first")
    import json

    lock = json.loads(LOCK_PATH.read_text())
    if lock.get("status") != "LOCKED":
        raise ValueError("Gene explorer requires a LOCKED scientific analysis")
    if lock["locked_analysis"]["primary_method"] != "Pearson":
        raise ValueError("Gene explorer primary method differs from the scientific lock")

    expression = pd.read_parquet(MATRIX_PATH)
    symbols = pd.read_parquet(SYMBOL_PATH)["symbol"].reindex(expression.index)
    membership = pd.read_parquet(MEMBERSHIP_PATH).set_index("gene_id").reindex(expression.index)
    expected_shape = tuple(lock["preprocessing"]["final_matrix_shape_genes_by_samples"])
    if expression.shape != expected_shape:
        raise ValueError(f"Expected locked gene × sample matrix {expected_shape}, got {expression.shape}")
    if not expression.index.is_unique or not expression.columns.is_unique:
        raise ValueError("The expression matrix has duplicate gene or sample identifiers")
    if symbols.isna().any() or symbols.duplicated().any():
        raise ValueError("The selected gene-symbol mapping is incomplete or ambiguous")
    if not membership.index.astype(str).equals(expression.index.astype(str)):
        raise ValueError("Module assignments do not align to the locked expression matrix")

    values = expression.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("The locked expression matrix contains missing or non-finite values")
    centered = values - values.mean(axis=1, keepdims=True)
    standard_deviation = centered.std(axis=1, ddof=1, keepdims=True)
    if (standard_deviation == 0).any() or not np.isfinite(standard_deviation).all():
        raise ValueError("At least one gene has zero or invalid sample variance")
    normalized = centered / standard_deviation
    normalized.setflags(write=False)

    genes = tuple(expression.index.astype(str))
    symbol_values = tuple(symbols.astype(str))
    symbol_values_upper = tuple(value.upper() for value in symbol_values)
    member_records = membership.copy()
    member_records.index = member_records.index.astype(str)
    primary_edges = pd.read_parquet(PRIMARY_EDGES_PATH)
    known_genes = set(genes)
    if not set(primary_edges["gene_1"].astype(str)).issubset(known_genes) or not set(
        primary_edges["gene_2"].astype(str)
    ).issubset(known_genes):
        raise ValueError("Primary network edge table contains genes outside the analysis universe")
    gene_index = pd.Index(genes)
    edge_left = gene_index.get_indexer(primary_edges["gene_1"].astype(str))
    edge_right = gene_index.get_indexer(primary_edges["gene_2"].astype(str))
    if (edge_left < 0).any() or (edge_right < 0).any():
        raise ValueError("Primary network edge table contains unindexed genes")
    endpoints = np.concatenate([edge_left, edge_right])
    degree_values = np.bincount(endpoints, minlength=len(genes))
    edge_weights = primary_edges["weight"].to_numpy(dtype=np.float64)
    weighted_degree_values = np.bincount(
        endpoints, weights=np.concatenate([edge_weights, edge_weights]), minlength=len(genes)
    )
    saved_hubs = pd.read_parquet(PRIMARY_HUBS_PATH).set_index("gene_id").reindex(genes)
    if saved_hubs["degree"].isna().any() or not np.array_equal(
        degree_values, saved_hubs["degree"].to_numpy(dtype=np.int64)
    ):
        raise ValueError("Signed network degrees disagree with the locked hub table")
    if not np.allclose(
        weighted_degree_values, saved_hubs["weighted_degree"].to_numpy(dtype=np.float64),
        rtol=0, atol=1e-10,
    ):
        raise ValueError("Signed weighted degrees disagree with the locked hub table")
    signed_network_degree = dict(zip(genes, degree_values.astype(int).tolist()))
    signed_network_weighted_degree = dict(zip(genes, weighted_degree_values.astype(float).tolist()))
    summary_frame = pd.read_parquet(MODULE_SUMMARY_PATH)
    module_summaries = {
        str(row.module_id): {
            "module_id": str(row.module_id),
            "n_genes": int(row.n_genes),
            "n_internal_edges": int(row.n_internal_edges),
            "internal_density": float(row.internal_density),
            "mean_intramodule_degree": float(row.mean_intramodule_degree),
            "mean_intramodule_strength": float(row.mean_intramodule_strength),
        }
        for row in summary_frame.itertuples(index=False)
    }
    module_ids = tuple(sorted(module_summaries, key=lambda value: int(value[1:])))
    hub_ranks: dict[str, int] = {}
    for module_id in module_ids:
        ranked = member_records.loc[member_records["module_id"] == module_id].copy()
        ranked["gene_id_for_sort"] = ranked.index.astype(str)
        ranked = ranked.sort_values(
            ["within_module_degree", "within_module_strength", "gene_id_for_sort"],
            ascending=[False, False, True], kind="mergesort",
        )
        hub_ranks.update({str(gene_id): rank for rank, gene_id in enumerate(ranked.index[:3], start=1)})
    joint_enrichment = pd.read_parquet(
        JOINT_ENRICHMENT_PATH,
        columns=[
            "module_id", "method", "library", "library_name", "term", "overlap",
            "fold_enrichment", "fdr_global_both_methods", "significant_global_both_methods",
            "overlap_genes",
        ],
    )
    if len(joint_enrichment) != 195_720 or set(joint_enrichment["method"].unique()) != {"Pearson", "Spearman"}:
        raise ValueError("Joint enrichment table does not match the locked 195,720 Pearson/Spearman tests")
    if not set(joint_enrichment["library"].unique()).issubset(ENRICHMENT_LIBRARIES):
        raise ValueError("Joint enrichment table contains an unrecognized library")
    enrichment_hits = joint_enrichment.loc[
        joint_enrichment["method"].eq("Pearson")
        & joint_enrichment["significant_global_both_methods"].astype(bool)
    ].copy()
    enrichment_hits = enrichment_hits.sort_values(
        ["module_id", "fdr_global_both_methods", "library", "term"],
        ascending=[True, True, True, True], kind="mergesort",
    )
    return ExplorerData(
        genes=genes,
        symbols=symbol_values,
        symbols_upper=symbol_values_upper,
        normalized_expression=normalized,
        gene_positions={gene: i for i, gene in enumerate(genes)},
        symbol_to_gene={symbol.upper(): gene for symbol, gene in zip(symbol_values, genes)},
        membership=member_records,
        module_summaries=module_summaries,
        primary_edges=primary_edges,
        signed_network_degree=signed_network_degree,
        signed_network_weighted_degree=signed_network_weighted_degree,
        module_ids=module_ids,
        hub_ranks=hub_ranks,
        enrichment_hits=enrichment_hits,
        threshold=float(lock["locked_analysis"]["primary_abs_correlation_threshold"]),
    )


def _suggestions(query: str, data: ExplorerData, limit: int = 8) -> list[dict[str, str]]:
    cleaned = query.strip().upper()
    if not cleaned or len(cleaned) > GENE_QUERY_MAX_LENGTH:
        return []
    matching_positions = [
        i for i, symbol in enumerate(data.symbols_upper)
        if symbol.startswith(cleaned) or cleaned in symbol
    ]
    matching_positions.sort(
        key=lambda i: (not data.symbols_upper[i].startswith(cleaned), data.symbols_upper[i])
    )
    return [
        {"symbol": data.symbols[i], "gene_id": data.genes[i]}
        for i in matching_positions[:limit]
    ]


def module_enrichment_terms(
    module_id: str,
    gene_symbol: str | None = None,
    per_library: int = 5,
) -> list[dict[str, Any]]:
    """Return Pearson module terms significant under the frozen joint-method BH correction."""
    data = load_explorer_data()
    module_id = module_id.strip().upper()
    if module_id not in data.module_summaries:
        return []
    if not 1 <= per_library <= 5:
        raise ValueError("Return between one and five enrichment terms per library")
    rows = data.enrichment_hits.loc[data.enrichment_hits["module_id"].astype(str).eq(module_id)]
    result: list[dict[str, Any]] = []
    for library in ENRICHMENT_LIBRARIES:
        selected = rows.loc[rows["library"].eq(library)].head(per_library)
        for row in selected.itertuples(index=False):
            overlap_genes = [
                value for value in str(row.overlap_genes or "").split(";") if value
            ]
            result.append({
                "library": library,
                "library_label": ENRICHMENT_LIBRARIES[library],
                "library_name": str(row.library_name),
                "term": str(row.term),
                "overlap": int(row.overlap),
                "fold_enrichment": float(row.fold_enrichment),
                "joint_fdr": float(row.fdr_global_both_methods),
                "overlap_genes": overlap_genes[:12],
                "overlap_gene_count": len(overlap_genes),
                "gene_in_overlap": (
                    gene_symbol is not None
                    and gene_symbol.upper() in {symbol.upper() for symbol in overlap_genes}
                ),
            })
    return sorted(result, key=lambda term: (term["joint_fdr"], term["library"], term["term"]))
    matching_positions.sort(key=lambda i: (not data.symbols_upper[i].startswith(cleaned), data.symbols_upper[i]))
    return [
        {"symbol": data.symbols[i], "gene_id": data.genes[i]}
        for i in matching_positions[:limit]
    ]


def search_gene(query: str, network_threshold: float | None = None) -> dict[str, Any]:
    """Resolve an exact symbol or Ensembl gene ID, returning suggestions when unmatched."""
    if not isinstance(query, str):
        return {"status": "invalid", "message": "Enter a gene symbol or Ensembl gene ID.", "suggestions": []}
    cleaned = query.strip()
    if not cleaned:
        return {"status": "invalid", "message": "Enter a gene symbol or Ensembl gene ID.", "suggestions": []}
    if len(cleaned) > GENE_QUERY_MAX_LENGTH:
        return {"status": "invalid", "message": "Gene input is too long.", "suggestions": []}
    data = load_explorer_data()
    try:
        display_threshold = data.threshold if network_threshold is None else float(network_threshold)
    except (TypeError, ValueError):
        return {
            "status": "invalid",
            "message": "Network threshold must be a number between the locked minimum and 1.00.",
            "suggestions": [],
        }
    if not np.isfinite(display_threshold) or not data.threshold <= display_threshold <= 1.0:
        return {
            "status": "invalid",
            "message": f"Network threshold must be between {data.threshold:.2f} and 1.00.",
            "suggestions": [],
        }
    normalized = cleaned.upper()
    if normalized in data.symbol_to_gene:
        gene_id = data.symbol_to_gene[normalized]
    elif _ENSEMBL_RE.fullmatch(normalized) and normalized in data.gene_positions:
        gene_id = normalized
    else:
        suggestions = _suggestions(cleaned, data)
        return {
            "status": "not_found",
            "query": cleaned,
            "message": "That identifier is not in the selected 5,000-gene analysis matrix.",
            "suggestions": suggestions,
        }

    position = data.gene_positions[gene_id]
    symbol = data.symbols[position]
    row = data.membership.loc[gene_id]
    module_id = str(row["module_id"])
    module = data.module_summaries.get(module_id)
    within_degree = int(row["within_module_degree"])
    within_strength = float(row["within_module_strength"])
    hub_rank = data.hub_ranks.get(gene_id)

    correlations = data.normalized_expression @ data.normalized_expression[position]
    correlations = correlations / (data.normalized_expression.shape[1] - 1)
    np.clip(correlations, -1.0, 1.0, out=correlations)
    correlations[position] = 0.0
    # Absolute correlation first, then symbol and stable Ensembl ID tie breakers.
    candidate_positions = np.concatenate((np.arange(position), np.arange(position + 1, len(data.genes))))
    order = np.lexsort((
        np.asarray(data.genes)[candidate_positions],
        np.asarray(data.symbols_upper)[candidate_positions],
        -np.abs(correlations[candidate_positions]),
    ))
    top_positions = candidate_positions[order[: min(MAX_NEIGHBORS, len(order))]].tolist()
    selected_nearest = top_positions

    threshold_positions = [
        i for i in candidate_positions
        if abs(float(correlations[i])) >= display_threshold
    ]
    threshold_positions.sort(
        key=lambda i: (-abs(float(correlations[i])), data.symbols_upper[i], data.genes[i])
    )
    shown_network_positions = threshold_positions[:MAX_LOCAL_NETWORK_NEIGHBORS]

    neighbors = []
    for neighbor_position in selected_nearest[:DEFAULT_NEIGHBORS]:
        neighbor_id = data.genes[neighbor_position]
        neighbor_row = data.membership.loc[neighbor_id]
        r_value = float(correlations[neighbor_position])
        neighbors.append({
            "symbol": data.symbols[neighbor_position],
            "gene_id": neighbor_id,
            "pearson_r": r_value,
            "absolute_r": abs(r_value),
            "direction": "positive" if r_value >= 0 else "negative",
            "passes_primary_threshold": bool(abs(r_value) >= data.threshold),
            "module_id": str(neighbor_row["module_id"]),
        })

    network_positions = [position, *shown_network_positions]
    local_matrix = (
        data.normalized_expression[network_positions]
        @ data.normalized_expression[network_positions].T
        / (data.normalized_expression.shape[1] - 1)
    )
    np.clip(local_matrix, -1.0, 1.0, out=local_matrix)
    network_nodes = []
    for node_position in network_positions:
        node_id = data.genes[node_position]
        node_membership = data.membership.loc[node_id]
        rank = data.hub_ranks.get(node_id)
        network_nodes.append({
            "symbol": data.symbols[node_position],
            "gene_id": node_id,
            "module_id": str(node_membership["module_id"]),
            "is_selected": node_id == gene_id,
            "is_module_hub": rank is not None,
        })
    network_edges = []
    for i, source_position in enumerate(network_positions):
        for j in range(i + 1, len(network_positions)):
            r_value = float(local_matrix[i, j])
            if abs(r_value) >= display_threshold:
                network_edges.append({
                    "source": data.genes[source_position],
                    "target": data.genes[network_positions[j]],
                    "pearson_r": r_value,
                    "absolute_r": abs(r_value),
                    "direction": "positive" if r_value >= 0 else "negative",
                })

    info = {
        "symbol": symbol,
        "gene_id": gene_id,
        "analysis_universe": "Top-5,000 corrected-variance genes",
        "module_id": module_id,
        "module_size": int(module["n_genes"]) if module else None,
        "module_hub_rank": hub_rank if hub_rank is not None and hub_rank <= 3 else None,
        "is_module_hub": bool(hub_rank is not None and hub_rank <= 3),
        "within_module_degree": within_degree,
        "within_module_strength": within_strength,
        "module_kme": _safe_number(row.get("kME")),
        "full_threshold_network_degree": data.signed_network_degree[gene_id],
        "full_threshold_network_weighted_degree": data.signed_network_weighted_degree[gene_id],
        "boundary_gene": bool(row["boundary_gene"]),
        "module_summary": module,
    }
    return {
        "status": "ok",
        "gene": info,
        "method": "Pearson correlation across 803 samples",
        "threshold_abs_r": data.threshold,
        "neighbors_returned": len(neighbors),
        "neighbors": neighbors,
        "module_enrichment": {
            "scope": "Module-level over-representation against the 5,000 selected symbols; Pearson terms with joint Pearson/Spearman BH FDR < 0.05.",
            "terms": module_enrichment_terms(module_id, gene_symbol=symbol, per_library=1),
        },
        "local_network": {
            "threshold_abs_r": display_threshold,
            "all_thresholded_neighbors": len(threshold_positions),
            "displayed_neighbors": len(shown_network_positions),
            "truncated": len(threshold_positions) > len(shown_network_positions),
            "nodes": network_nodes,
            "edges": network_edges,
        },
    }


def search_suggestions(query: str, limit: int = 8) -> list[dict[str, str]]:
    """Return symbol matches for autocomplete without accepting partial IDs as valid genes."""
    if not isinstance(query, str) or len(query.strip()) > GENE_QUERY_MAX_LENGTH:
        return []
    return _suggestions(query, load_explorer_data(), limit=limit)


def list_modules() -> list[dict[str, Any]]:
    """List reportable modules; M0 residual communities are intentionally excluded."""
    data = load_explorer_data()
    return [
        {"module_id": module_id, "n_genes": data.module_summaries[module_id]["n_genes"]}
        for module_id in data.module_ids
    ]


def get_module_explorer(
    module_id: str,
    threshold: float | str | None = None,
    top_genes: int | str = DEFAULT_MODULE_TOP_GENES,
) -> dict[str, Any]:
    """Summarize a reportable module and return an induced top-gene positive-edge graph."""
    data = load_explorer_data()
    if not isinstance(module_id, str):
        raise ValueError("Choose a module from the list")
    module_id = module_id.strip().upper()
    if module_id not in data.module_summaries:
        raise ValueError("Choose one of the 21 reportable modules")
    try:
        selected_threshold = data.threshold if threshold is None else float(threshold)
        top_n = int(top_genes)
    except (TypeError, ValueError):
        raise ValueError("Threshold and top-gene count must be numeric") from None
    if not np.isfinite(selected_threshold) or not data.threshold <= selected_threshold <= 1.0:
        raise ValueError(f"Threshold must be between {data.threshold:.2f} and 1.00")
    if not 5 <= top_n <= 30:
        raise ValueError("Display between 5 and 30 top genes")

    members = data.membership.loc[data.membership["module_id"] == module_id].copy()
    member_ids = set(members.index.astype(str))
    edges = data.primary_edges.loc[
        data.primary_edges["gene_1"].astype(str).isin(member_ids)
        & data.primary_edges["gene_2"].astype(str).isin(member_ids)
        & data.primary_edges["r"].ge(selected_threshold)
    ].copy()
    degree = {gene_id: 0 for gene_id in member_ids}
    strength = {gene_id: 0.0 for gene_id in member_ids}
    for row in edges.itertuples(index=False):
        source, target, weight = str(row.gene_1), str(row.gene_2), float(row.r)
        degree[source] += 1
        degree[target] += 1
        strength[source] += weight
        strength[target] += weight
    members["display_degree"] = members.index.map(degree).astype(int)
    members["display_strength"] = members.index.map(strength).astype(float)
    members["gene_id_for_sort"] = members.index.astype(str)
    members = members.sort_values(
        ["display_degree", "display_strength", "gene_id_for_sort"],
        ascending=[False, False, True], kind="mergesort",
    )
    top = members.head(top_n)
    display_nodes = top.head(MAX_MODULE_VISUALIZATION_NODES)
    display_ids = set(display_nodes.index.astype(str))
    visible_edges = edges.loc[
        edges["gene_1"].astype(str).isin(display_ids)
        & edges["gene_2"].astype(str).isin(display_ids)
    ]
    nodes = []
    for gene_id, row in display_nodes.iterrows():
        nodes.append({
            "gene_id": str(gene_id),
            "symbol": data.symbols[data.gene_positions[str(gene_id)]],
            "module_id": module_id,
            "degree": int(row["display_degree"]),
            "is_module_hub": data.hub_ranks.get(str(gene_id)) is not None,
        })
    graph_edges = [{
        "source": str(row.gene_1),
        "target": str(row.gene_2),
        "pearson_r": float(row.r),
        "absolute_r": abs(float(row.r)),
        "direction": "positive",
    } for row in visible_edges.itertuples(index=False)]
    total_genes = len(member_ids)
    internal_edges = len(edges)
    summary = data.module_summaries[module_id]
    if selected_threshold == data.threshold and internal_edges != summary["n_internal_edges"]:
        raise AssertionError(f"Primary edge count no longer matches locked summary for {module_id}")
    return {
        "module_id": module_id,
        "threshold_abs_r": selected_threshold,
        "n_genes": total_genes,
        "internal_positive_edges": internal_edges,
        "mean_positive_neighbors_per_gene": 2 * internal_edges / total_genes,
        "internal_density_at_threshold": internal_edges / (total_genes * (total_genes - 1) / 2),
        "primary_locked_internal_edges": summary["n_internal_edges"],
        "displayed_top_genes": len(nodes),
        "top_genes": [{
            "gene_id": str(gene_id),
            "symbol": data.symbols[data.gene_positions[str(gene_id)]],
            "within_module_neighbors_at_threshold": int(row["display_degree"]),
            "within_module_strength_at_threshold": float(row["display_strength"]),
            "primary_within_module_degree": int(row["within_module_degree"]),
            "is_module_hub": data.hub_ranks.get(str(gene_id)) is not None,
        } for gene_id, row in top.iterrows()],
        "nodes": nodes,
        "edges": graph_edges,
        "enrichment": {
            "scope": "Module-level over-representation against the 5,000 selected symbols; Pearson terms with joint Pearson/Spearman BH FDR < 0.05.",
            "terms": module_enrichment_terms(module_id, per_library=5),
        },
    }
