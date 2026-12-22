"""Summarize module stability and compare networks at equal signed edge counts."""

import networkx as nx
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from shared.paths import PROCESSED
from shared.pipeline_utils import edge_keys, read_json, write_json

OUT = PROCESSED / "module_sensitivity"
EDGE_COUNT = 14_687
FLAGGED = ("M012", "M015")
MARKERS = ("PRSS1", "PNLIP", "CLPS", "CELA3A", "CPA1", "GP2", "CTRB2", "KRT4", "KRT13")


def summarize_modules():
    summary = read_json(PROCESSED / "module_analysis.json")["selected_resolution"]["modules"]
    enrich = pd.read_parquet(PROCESSED / "method_comparison/module_enrichment_pearson_spearman.parquet")
    preserve = pd.read_parquet(PROCESSED / "stability/module_preservation_repeats.parquet")
    hubs = pd.read_parquet(PROCESSED / "stability/hub_stability_repeats.parquet")
    significant = enrich.loc[
        (enrich.method == "Pearson") & (enrich.library == "GO_BP")
        & enrich.significant_global_both_methods.astype(bool) & (enrich.overlap >= 3)
    ]
    rows = []
    for module in summary:
        mid = module["module_id"]
        hits = significant.loc[significant.module_id == mid].sort_values(
            ["fdr_global_both_methods", "term"]
        )
        top = hits.iloc[0] if len(hits) else None
        p = preserve.loc[preserve.full_module_id == mid]
        h = hubs.loc[hubs.full_module_id == mid]
        rows.append(dict(
            module=mid,
            genes=module["n_genes"],
            top_hubs="; ".join(hub["symbol"] for hub in module["top_hubs"]),
            top_GO_BP=top.term if top is not None else "No global-FDR GO BP hit",
            GO_BP_FDR=float(top.fdr_global_both_methods) if top is not None else None,
            median_full_vs_half_Jaccard=float(p.jaccard.median()),
            fraction_Jaccard_ge_0_5=float(p.preserved_jaccard_ge_0_5.mean()),
            median_hub_overlap=float(h.top_hub_overlap_fraction.median()),
            median_hub_Jaccard=float(h.top_hub_jaccard.median()),
            half_network_observations=len(p),
        ))
    return pd.DataFrame(rows)


def compare_edges(membership):
    ranked, labels, edge_info = {}, {}, {}
    for method in ("pearson", "spearman"):
        edges = pd.read_parquet(PROCESSED / f"network_edges_{method}_abs0.65.parquet")
        edges = edges.assign(abs_r=edges.r.abs()).sort_values(
            ["abs_r", "gene_1", "gene_2"], ascending=[False, True, True], kind="mergesort"
        ).head(EDGE_COUNT)
        if len(edges) != EDGE_COUNT:
            raise ValueError(f"Need {EDGE_COUNT} edges for {method}")
        edges.to_csv(OUT / f"equal_edges_{method}_top{EDGE_COUNT}.csv", index=False)
        ranked[method] = edge_keys(edges)

        # Rank signed edges first, then use only positive weights for Louvain.
        graph = nx.Graph()
        graph.add_nodes_from(membership.gene_id.astype(str))
        graph.add_weighted_edges_from(
            (str(r.gene_1), str(r.gene_2), float(r.r)) for r in edges.itertuples() if r.r > 0
        )
        communities = nx.community.louvain_communities(graph, weight="weight", resolution=1.0, seed=42)
        eligible = sorted((c for c in communities if len(c) >= 10), key=lambda c: (-len(c), min(c)))
        mapping = {gene: f"M{i:03d}" for i, group in enumerate(eligible, 1) for gene in group}
        labels[method] = [mapping.get(str(gene), "M0") for gene in membership.gene_id]
        edge_info[method] = {
            "edges": len(edges),
            "positive": int((edges.r > 0).sum()),
            "negative": int((edges.r < 0).sum()),
            "minimum_abs_r": float(edges.abs_r.min()),
            "modules": len(eligible),
            "assigned_genes": sum(map(len, eligible)),
            "modularity_positive_graph": float(nx.community.modularity(graph, communities, weight="weight")),
        }
    shared = ranked["pearson"] & ranked["spearman"]
    union = ranked["pearson"] | ranked["spearman"]
    return {
        "scope": "Supplementary full-data comparison; fixed top 14,687 total signed edges, positive-only Louvain; not repeated split analysis or an end-to-end validation.",
        "k": EDGE_COUNT,
        "tie_break": "descending absolute r then ascending gene_1 and gene_2",
        "methods": edge_info,
        "shared_edges": len(shared),
        "edge_overlap_fraction": len(shared) / EDGE_COUNT,
        "edge_jaccard": len(shared) / len(union),
        "all_gene_module_ARI": float(adjusted_rand_score(labels["pearson"], labels["spearman"])),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    membership = pd.read_parquet(PROCESSED / "module_membership_louvain_res1.0.parquet")
    modules = summarize_modules()
    modules.to_csv(OUT / "all_21_modules.csv", index=False)
    screen = []
    for symbol in MARKERS:
        found = membership.loc[membership.symbol == symbol]
        screen.append({
            "symbol": symbol,
            "selected": bool(len(found)),
            "module": ";".join(found.module_id),
            "gene_id": ";".join(found.gene_id),
        })
    pd.DataFrame(screen).to_csv(OUT / "contamination_marker_screen.csv", index=False)
    flagged = membership.loc[membership.module_id.isin(FLAGGED)].sort_values(["module_id", "symbol"])
    flagged.to_csv(OUT / "flagged_module_gene_lists.csv", index=False)
    matched = compare_edges(membership)
    write_json(OUT / "equal_edge_count_comparison.json", matched)
    stability = read_json(PROCESSED / "stability/stability_experiments.json")
    quintiles = stability["edge_frequency"]["strength_quintiles"]
    report = {
        "marker_screen": screen,
        "flagged_modules": {mid: flagged.loc[flagged.module_id == mid, "symbol"].tolist() for mid in FLAGGED},
        "flagged_module_stability": modules.loc[modules.module.isin(FLAGGED)].to_dict("records"),
        "recurrence_quintile_medians": [item["median_frequency"] for item in quintiles],
        "equal_edge_count": matched,
    }
    write_json(OUT / "module_comparison.json", report)
    print(f"Wrote module comparison to {OUT}")


if __name__ == "__main__":
    main()
