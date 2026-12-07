"""Independent checks for the locked Pearson/Spearman comparison."""

from __future__ import annotations

import json
import os
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import hypergeom, rankdata
from sklearn.metrics import adjusted_rand_score

from shared.pipeline_utils import sha256, write_json

from shared.paths import PROCESSED

OUTPUT = PROCESSED / "method_comparison"
THRESHOLD = 0.65
SEED = 42
MIN_MODULE_SIZE = 10
MIN_TERM_SIZE = 5
MAX_TERM_SIZE = 500
MIN_OVERLAP = 3
CHECKS = 0


def check(condition: bool, message: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(message)


def bh(values: np.ndarray) -> np.ndarray:
    p = np.asarray(values, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    adjusted = p[order] * len(p) / np.arange(1, len(p) + 1, dtype=np.float64)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty(len(p), dtype=np.float64)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def rebuild_correlation(values: np.ndarray, method: str) -> np.ndarray:
    work = np.array(values, dtype=np.float64, copy=True)
    if method == "Spearman":
        work = rankdata(work, axis=1, method="average")
    work -= work.mean(axis=1, keepdims=True)
    work /= work.std(axis=1, ddof=1, keepdims=True)
    corr = work @ work.T / (work.shape[1] - 1)
    np.clip(corr, -1.0, 1.0, out=corr)
    np.fill_diagonal(corr, 1.0)
    return corr


def edge_keys(edges: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(edges["gene_1"].astype(str), edges["gene_2"].astype(str)))


def partition(genes: list[str], edges: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    graph = nx.Graph()
    graph.add_nodes_from(genes)
    positive = edges.loc[edges["r"] >= THRESHOLD]
    graph.add_edges_from(
        (str(row.gene_1), str(row.gene_2), {"weight": float(row.r)})
        for row in positive.itertuples(index=False)
    )
    communities = list(nx.community.louvain_communities(
        graph, weight="weight", resolution=1.0, seed=SEED
    ))
    ordered = sorted(communities, key=lambda group: (-len(group), min(group)))
    eligible = [group for group in ordered if len(group) >= MIN_MODULE_SIZE]
    ids = {frozenset(group): f"M{i:03d}" for i, group in enumerate(eligible, start=1)}
    by_gene: dict[str, tuple[str, str, int]] = {}
    for position, group in enumerate(ordered, start=1):
        community_id = f"C{position:04d}"
        module_id = ids.get(frozenset(group), "M0")
        for gene in group:
            by_gene[gene] = (community_id, module_id, len(group))
    labels = {gene: by_gene[gene][1] for gene in genes}
    degree = {gene: 0 for gene in genes}
    strength = {gene: 0.0 for gene in genes}
    for row in positive.itertuples(index=False):
        gene_a, gene_b = str(row.gene_1), str(row.gene_2)
        if labels[gene_a] == labels[gene_b] and labels[gene_a] != "M0":
            degree[gene_a] += 1
            degree[gene_b] += 1
            strength[gene_a] += float(row.r)
            strength[gene_b] += float(row.r)
    rows = [{
        "gene_id": gene,
        "community_id": by_gene[gene][0],
        "module_id": by_gene[gene][1],
        "community_size": by_gene[gene][2],
        "within_module_degree": degree[gene],
        "within_module_strength": strength[gene],
    } for gene in genes]
    q = float(nx.community.modularity(graph, communities, weight="weight", resolution=1.0))
    return pd.DataFrame(rows), q


def best_match(a: pd.Series, b: pd.Series) -> tuple[float, dict[str, str]]:
    ids_a, ids_b = sorted(set(a) - {"M0"}), sorted(set(b) - {"M0"})
    if not ids_a or not ids_b:
        return (0.0, {})
    sets_a = {key: set(a.index[a == key]) for key in ids_a}
    sets_b = {key: set(b.index[b == key]) for key in ids_b}
    score = np.zeros((len(ids_a), len(ids_b)), dtype=float)
    for i, key_a in enumerate(ids_a):
        for j, key_b in enumerate(ids_b):
            union = sets_a[key_a] | sets_b[key_b]
            score[i, j] = len(sets_a[key_a] & sets_b[key_b]) / len(union) if union else 0.0
    rows, columns = linear_sum_assignment(-score)
    mapping = {ids_a[i]: ids_b[j] for i, j in zip(rows, columns)}
    return float(score[rows, columns].sum() / max(len(ids_a), len(ids_b))), mapping


def top_keys(edges: pd.DataFrame, k: int) -> set[tuple[str, str]]:
    ranked = edges.assign(abs_r=edges["r"].abs()).sort_values(
        ["abs_r", "gene_1", "gene_2"], ascending=[False, True, True], kind="mergesort"
    ).head(k)
    return edge_keys(ranked)


def verify_network_edges(expression: pd.DataFrame, edges_by_method: dict[str, pd.DataFrame]) -> None:
    genes = expression.index.astype(str).tolist()
    values = expression.to_numpy(dtype=np.float64, copy=False)
    upper_i, upper_j = np.triu_indices(len(genes), k=1)
    for method, saved in edges_by_method.items():
        corr = rebuild_correlation(values, method)
        r = corr[upper_i, upper_j]
        chosen = np.abs(r) >= THRESHOLD
        expected = pd.DataFrame({
            "gene_1": np.asarray(genes, dtype=object)[upper_i[chosen]],
            "gene_2": np.asarray(genes, dtype=object)[upper_j[chosen]],
            "r": r[chosen],
        })
        actual_keys, expected_keys = edge_keys(saved), edge_keys(expected)
        check(actual_keys == expected_keys, f"{method} thresholded full-data edge set differs from correlations")
        saved_index = saved.set_index(["gene_1", "gene_2"])["r"]
        expected_index = expected.set_index(["gene_1", "gene_2"])["r"]
        check(np.allclose(saved_index.sort_index(), expected_index.sort_index(), rtol=0, atol=1e-14),
              f"{method} full-data edge weights differ from independent correlations")
        check(np.allclose(saved["weight"].to_numpy(), saved["r"].abs().to_numpy(), rtol=0, atol=1e-15),
              f"{method} edge weights are not absolute correlations")
        check(saved["r"].abs().ge(THRESHOLD).all(), f"{method} includes below-threshold edges")
        del corr
        print(f"Verified full-data {method} correlations: {len(expected):,} threshold edges", flush=True)


def verify_enrichment(
    expression: pd.DataFrame,
    symbols: pd.Series,
    memberships: dict[str, pd.DataFrame],
    combined: pd.DataFrame,
    report: dict,
) -> dict[str, dict]:
    os.environ.setdefault("MPLCONFIGDIR", str(PROCESSED / "mplconfig"))
    import gseapy

    background = sorted(symbols.astype(str).tolist())
    bg_set = set(background)
    check(len(background) == 5_000 and len(bg_set) == 5_000, "Enrichment background is not 5,000 unique symbols")
    symbol_by_gene = symbols.astype(str).to_dict()
    module_symbols = {}
    for method, membership in memberships.items():
        labels = membership.set_index("gene_id")["module_id"]
        module_symbols[method] = {
            module: {symbol_by_gene[gene] for gene in labels.index[labels == module]} & bg_set
            for module in sorted(set(labels) - {"M0"})
        }
    library_terms: dict[str, dict[str, set[str]]] = {}
    for library, metadata in report["enrichment_library_snapshots"].items():
        cache = Path.home() / ".cache" / "gseapy" / f"Enrichr.{metadata['library_name']}.gmt"
        check(cache.is_file(), f"Missing frozen enrichment library {library}")
        digest = sha256(cache)
        check(digest == metadata["source_file_sha256"], f"Enrichment library snapshot changed: {library}")
        gene_sets = gseapy.read_gmt(str(cache))
        terms = {
            str(term): set(map(str, genes)) & bg_set
            for term, genes in gene_sets.items()
            if MIN_TERM_SIZE <= len(set(map(str, genes)) & bg_set) <= MAX_TERM_SIZE
        }
        library_terms[library] = terms
        check(len(terms) == metadata["terms_tested_per_module"], f"Eligible term count differs for {library}")

    check(not combined.duplicated(["method", "module_id", "library", "term"]).any(),
          "Combined enrichment table has duplicate method/module/library/term tests")
    expected_tests = 0
    for method in ["Pearson", "Spearman"]:
        for library, terms in library_terms.items():
            for module, members in module_symbols[method].items():
                subset = combined.loc[(combined["method"] == method) &
                                      (combined["library"] == library) &
                                      (combined["module_id"] == module)]
                check(len(subset) == len(terms), f"Term test count differs: {method}/{module}/{library}")
                indexed = subset.set_index("term")
                check(set(indexed.index) == set(terms), f"Term IDs differ: {method}/{module}/{library}")
                expected_tests += len(terms)
                for term, term_genes in terms.items():
                    row = indexed.loc[term]
                    overlap_genes = sorted(members & term_genes)
                    overlap = len(overlap_genes)
                    p_value = float(hypergeom.sf(overlap - 1, len(bg_set), len(term_genes), len(members)))
                    check(int(row["background_genes"]) == len(bg_set), "Enrichment background count differs")
                    check(int(row["module_genes"]) == len(members), f"Module size differs: {method}/{module}")
                    check(int(row["term_genes_in_background"]) == len(term_genes), f"Term size differs: {library}/{term}")
                    check(int(row["overlap"]) == overlap, f"Overlap count differs: {method}/{module}/{library}/{term}")
                    check((row["overlap_genes"] or "") == ";".join(overlap_genes),
                          f"Overlap gene list differs: {method}/{module}/{library}/{term}")
                    check(np.isclose(float(row["p_value"]), p_value, rtol=1e-12, atol=1e-300),
                          f"Hypergeometric p-value differs: {method}/{module}/{library}/{term}")
    check(expected_tests == len(combined), "Combined enrichment table has missing or extra tests")
    q_values = bh(combined["p_value"].to_numpy(dtype=np.float64))
    check(np.allclose(combined["fdr_global_both_methods"].to_numpy(dtype=float), q_values,
                      rtol=1e-12, atol=1e-14), "Joint Pearson/Spearman BH values differ")
    expected_significance = (combined["overlap"].to_numpy(dtype=int) >= MIN_OVERLAP) & (q_values < 0.05)
    check(np.array_equal(combined["significant_global_both_methods"].to_numpy(dtype=bool), expected_significance),
          "Joint global-FDR significance flags differ")
    summaries = {}
    for method in ["Pearson", "Spearman"]:
        sub = combined.loc[combined["method"] == method]
        bp = sub.loc[sub["library"] == "GO_BP"]
        hits = bp.loc[bp["significant_global_both_methods"]]
        modules_with_hits = int(hits["module_id"].nunique())
        summaries[method] = {
            "tests_across_all_libraries": int(len(sub)),
            "global_fdr_hits_all_libraries": int(sub["significant_global_both_methods"].sum()),
            "global_fdr_GO_BP_hits": int(len(hits)),
            "modules_with_global_GO_BP_hit": modules_with_hits,
            "fraction_modules_with_global_GO_BP_hit": modules_with_hits / len(module_symbols[method]),
        }
        recorded = report["enrichment"][method]
        for key, value in summaries[method].items():
            check(np.isclose(recorded[key], value), f"Enrichment summary differs for {method}/{key}")
    return summaries


def run() -> dict:
    global CHECKS
    CHECKS = 0
    report = json.loads((OUTPUT / "method_comparison.json").read_text())
    expression = pd.read_parquet(PROCESSED / "muscle_logcpm_corrected_top5000.parquet")
    symbols = pd.read_parquet(PROCESSED / "gene_symbols.parquet")["symbol"].reindex(expression.index)
    p_edges = pd.read_parquet(PROCESSED / "network_edges_pearson_abs0.65.parquet")
    s_edges = pd.read_parquet(PROCESSED / "network_edges_spearman_abs0.65.parquet")
    p_membership = pd.read_parquet(PROCESSED / "module_membership_louvain_res1.0.parquet")
    s_membership_saved = pd.read_parquet(OUTPUT / "module_membership_spearman_abs0.65.parquet")
    s_summary_saved = pd.read_parquet(OUTPUT / "module_summary_spearman_abs0.65.parquet")
    combined = pd.read_parquet(OUTPUT / "module_enrichment_pearson_spearman.parquet")
    check(report["status"] == "PASS", "Comparison report is not marked PASS")
    check(expression.shape == (5_000, 803), "Locked matrix dimensions changed")
    check(expression.index.is_unique and expression.columns.is_unique, "Matrix identifiers are not unique")
    check(symbols.notna().all() and symbols.is_unique, "Selected gene symbols are not unique and complete")
    check(expression.isna().sum().sum() == 0 and np.isfinite(expression.to_numpy()).all(), "Expression matrix is not finite")
    check(expression.index.astype(str).tolist() == p_membership["gene_id"].astype(str).tolist(), "Pearson module genes/order differ")

    verify_network_edges(expression, {"Pearson": p_edges, "Spearman": s_edges})
    genes = expression.index.astype(str).tolist()
    s_membership, s_q = partition(genes, s_edges)
    p_rebuilt, p_q = partition(genes, p_edges)
    for method, saved, rebuilt in [
        ("Pearson", p_membership, p_rebuilt), ("Spearman", s_membership_saved, s_membership)
    ]:
        left = saved.set_index("gene_id").sort_index()
        right = rebuilt.set_index("gene_id").sort_index()
        for column in ["community_id", "module_id", "community_size", "within_module_degree"]:
            check(left[column].astype(str).equals(right[column].astype(str)), f"{method} module labels differ: {column}")
        check(np.allclose(left["within_module_strength"], right["within_module_strength"], rtol=0, atol=1e-12),
              f"{method} intramodule strengths differ")
    check(len(s_summary_saved) == int(s_membership.loc[s_membership["module_id"] != "M0", "module_id"].nunique()),
          "Spearman module summary count differs")
    for row in s_summary_saved.itertuples(index=False):
        members = set(s_membership.loc[s_membership["module_id"] == row.module_id, "gene_id"])
        internal = s_edges.loc[(s_edges["gene_1"].isin(members)) & (s_edges["gene_2"].isin(members)) & (s_edges["r"] >= THRESHOLD)]
        check(len(members) == row.n_genes and len(internal) == row.n_internal_edges,
              f"Spearman module summary differs: {row.module_id}")
        check(np.isclose(row.internal_density, len(internal) / (len(members) * (len(members) - 1) / 2)),
              f"Spearman module density differs: {row.module_id}")
        check(np.isclose(row.mean_r_within_module, internal["r"].mean()),
              f"Spearman module mean edge weight differs: {row.module_id}")
    check(np.isclose(p_q, report["methods"]["Pearson"]["modularity_q_positive_graph"]), "Pearson modularity differs")
    check(np.isclose(s_q, report["methods"]["Spearman"]["modularity_q_positive_graph"]), "Spearman modularity differs")

    p_labels = p_membership.set_index("gene_id")["module_id"].reindex(genes)
    s_labels = s_membership.set_index("gene_id")["module_id"].reindex(genes)
    p_set, s_set = edge_keys(p_edges), edge_keys(s_edges)
    shared, union = p_set & s_set, p_set | s_set
    weight_p = p_edges.set_index(["gene_1", "gene_2"])["r"]
    weight_s = s_edges.set_index(["gene_1", "gene_2"])["r"]
    common = sorted(shared)
    expected_full = {
        "full_network_edge_jaccard": len(shared) / len(union),
        "full_network_shared_edges": len(shared),
        "top_edges_k": min(5_000, len(p_edges), len(s_edges)),
        "full_network_top_edge_overlap": len(top_keys(p_edges, min(5_000, len(p_edges), len(s_edges))) &
                                               top_keys(s_edges, min(5_000, len(p_edges), len(s_edges)))) /
                                          min(5_000, len(p_edges), len(s_edges)),
        "shared_edge_weight_pearson_r": float(np.corrcoef([weight_p.loc[key] for key in common],
                                                           [weight_s.loc[key] for key in common])[0, 1]),
        "shared_edge_sign_concordance": float(np.mean([
            np.sign(weight_p.loc[key]) == np.sign(weight_s.loc[key]) for key in common
        ])),
        "full_partition_ari_all_genes_m0_as_label": float(adjusted_rand_score(p_labels, s_labels)),
        "full_partition_best_match_module_jaccard_macro": best_match(p_labels, s_labels)[0],
        "full_assigned_gene_jaccard": float(((p_labels != "M0") & (s_labels != "M0")).sum() /
                                             ((p_labels != "M0") | (s_labels != "M0")).sum()),
    }
    for key, expected in expected_full.items():
        actual = report["full_network_and_module_comparison"][key]
        check(np.isclose(actual, expected, rtol=1e-12, atol=1e-14), f"Full network comparison differs: {key}")

    _, match_map = best_match(p_labels, s_labels)
    p_index = p_membership.set_index("gene_id")
    s_index = s_membership_saved.set_index("gene_id")
    hub_table = pd.read_parquet(OUTPUT / "module_hub_method_overlap.parquet").set_index("pearson_module_id")
    check(set(hub_table.index.astype(str)) == set(match_map), "Matched module/hub comparison has unexpected Pearson modules")
    for p_module, s_module in match_map.items():
        p_genes = p_index.index[p_index["module_id"] == p_module]
        s_genes = s_index.index[s_index["module_id"] == s_module]
        overlap = len(set(p_genes) & set(s_genes)) / len(set(p_genes) | set(s_genes))
        p_hubs = set(p_index.loc[p_genes].sort_values(
            ["within_module_degree", "within_module_strength", "gene_id"],
            ascending=[False, False, True], kind="mergesort",
        ).head(15).index)
        s_hubs = set(s_index.loc[s_genes].sort_values(
            ["within_module_degree", "within_module_strength", "gene_id"],
            ascending=[False, False, True], kind="mergesort",
        ).head(15).index)
        recorded = hub_table.loc[p_module]
        check(str(recorded["spearman_module_id"]) == s_module, f"Matched Spearman module differs for {p_module}")
        check(np.isclose(recorded["module_gene_jaccard"], overlap), f"Module gene overlap differs for {p_module}")
        check(recorded["pearson_top_hubs"] == ";".join(sorted(p_hubs),), f"Pearson hub set differs for {p_module}")
        check(recorded["spearman_top_hubs"] == ";".join(sorted(s_hubs)), f"Spearman hub set differs for {p_module}")
        hub_jaccard = len(p_hubs & s_hubs) / len(p_hubs | s_hubs)
        check(np.isclose(recorded["top_hub_jaccard"], hub_jaccard), f"Top hub overlap differs for {p_module}")

    pearson_verify = json.loads((PROCESSED / "stability" / "stability_experiments_verification.json").read_text())
    spearman_verify = json.loads((PROCESSED / "stability" / "spearman" / "spearman_stability_verification.json").read_text())
    check(pearson_verify["status"] == "PASS" and pearson_verify["repeats_recomputed"] == 100,
          "Pearson 100-split independent verification is missing")
    check(spearman_verify["status"] == "PASS" and spearman_verify["repeats_recomputed"] == 100,
          "Spearman 100-split independent verification is missing")
    stability = pd.concat([
        pd.read_parquet(PROCESSED / "stability" / "stability_repeat_metrics.parquet")
        .assign(method="Pearson"),
        pd.read_parquet(PROCESSED / "stability" / "spearman" / "spearman_repeat_metrics.parquet")
        .assign(method="Spearman"),
    ], ignore_index=True)
    check(len(stability) == 200 and stability.groupby("method").size().to_dict() == {"Pearson": 100, "Spearman": 100},
          "Combined method stability table does not contain 100 repeats per method")
    results = pd.read_csv(OUTPUT / "method_comparison_results.csv").set_index("method")
    for method in ["Pearson", "Spearman"]:
        subset = stability.loc[stability["method"] == method]
        for column, result_column in [
            ("thresholded_edge_jaccard", "median_split_edge_jaccard"),
            ("top_edge_overlap_fraction", "median_split_top_edge_overlap"),
            ("shared_edge_weight_pearson_r", "median_split_shared_edge_weight_correlation"),
            ("module_ari_all_genes_m0_as_label", "median_split_module_ari_all_genes"),
            ("module_ari_assigned_in_both", "median_split_module_ari_assigned_in_both"),
            ("assigned_gene_jaccard", "median_split_assigned_gene_jaccard"),
            ("best_match_module_jaccard_macro", "median_split_best_match_module_jaccard"),
        ]:
            check(np.isclose(results.loc[method, result_column], subset[column].median(), rtol=0, atol=1e-14),
                  f"Stability result table median differs: {method}/{column}")

    enrichment_summary = verify_enrichment(expression, symbols, {
        "Pearson": p_membership, "Spearman": s_membership_saved,
    }, combined, report)
    for method in ["Pearson", "Spearman"]:
        row = results.loc[method]
        summary = enrichment_summary[method]
        method_edges = p_edges if method == "Pearson" else s_edges
        method_labels = p_labels if method == "Pearson" else s_labels
        method_membership = p_membership if method == "Pearson" else s_membership_saved
        method_summary = pd.read_parquet(PROCESSED / "module_summary_louvain_res1.0.parquet") if method == "Pearson" else s_summary_saved
        check(int(row["full_data_edges_abs_threshold"]) == len(method_edges),
              f"Full edge count differs in result table: {method}")
        check(int(row["positive_edges"]) == int(method_edges["r"].ge(THRESHOLD).sum()) and
              int(row["negative_edges"]) == int(method_edges["r"].le(-THRESHOLD).sum()),
              f"Positive/negative edge count differs in result table: {method}")
        check(int(row["modules_size_at_least_10"]) == method_labels.loc[lambda x: x != "M0"].nunique(),
              f"Module count differs in result table: {method}")
        check(int(row["genes_in_modules"]) == int((method_labels != "M0").sum()),
              f"Assigned gene count differs in result table: {method}")
        check(int(row["largest_module_size"]) == int(method_summary["n_genes"].max()),
              f"Largest module size differs in result table: {method}")
        check(np.isclose(row["median_module_size"], method_summary["n_genes"].median()),
              f"Median module size differs in result table: {method}")
        check(int(row["GO_BP_global_fdr_terms_across_both_methods"]) == summary["global_fdr_GO_BP_hits"],
              f"GO BP result count differs: {method}")
        check(int(row["modules_with_GO_BP_global_fdr_hit"]) == summary["modules_with_global_GO_BP_hit"],
              f"GO BP module coverage differs: {method}")

    for filename in report["outputs"]["figures"]:
        figure = OUTPUT / filename
        check(figure.is_file(), f"Comparison figure is missing: {filename}")
    result = {
        "status": "PASS",
        "independent_checks": CHECKS,
        "full_networks_recomputed": ["Pearson", "Spearman"],
        "full_module_partitions_recomputed": ["Pearson", "Spearman"],
        "combined_enrichment_tests_verified": int(len(combined)),
        "split_half_verifications": {"Pearson": pearson_verify["independent_checks"],
                                     "Spearman": spearman_verify["independent_checks"]},
        "figures_verified": report["outputs"]["figures"],
    }
    write_json(OUTPUT / "method_comparison_verification.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run()
