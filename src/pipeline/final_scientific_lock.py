"""Lock the completed scientific analysis choices and primary results (v2)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from shared.pipeline_utils import read_json, sha256, write_json

from shared.paths import PROCESSED

OUTPUT = PROCESSED / "final_scientific_results.json"
TABLE_OUTPUT = PROCESSED / "final_method_results.csv"




def build() -> dict[str, Any]:
    preprocessing = read_json(PROCESSED / "preprocessing_params.json")
    eda = read_json(PROCESSED / "eda_summary.json")
    network = read_json(PROCESSED / "network_analysis.json")
    modules = read_json(PROCESSED / "module_analysis.json")
    enrichment = read_json(PROCESSED / "enrichment" / "enrichment_analysis.json")
    enrichment_robustness = read_json(PROCESSED / "enrichment" / "enrichment_robustness.json")
    pearson_stability = read_json(PROCESSED / "stability" / "stability_experiments.json")
    pearson_stability_verification = read_json(
        PROCESSED / "stability" / "stability_experiments_verification.json"
    )
    spearman_stability = read_json(PROCESSED / "stability" / "spearman" / "spearman_stability.json")
    spearman_stability_verification = read_json(
        PROCESSED / "stability" / "spearman" / "spearman_stability_verification.json"
    )
    method_comparison = read_json(PROCESSED / "method_comparison" / "method_comparison.json")
    method_verification = read_json(
        PROCESSED / "method_comparison" / "method_comparison_verification.json"
    )

    required = {
        "module characterization": modules,
        "Pearson enrichment": enrichment,
        "enrichment robustness": enrichment_robustness,
        "Pearson repeated-split analysis": pearson_stability,
        "Pearson repeated-split verification": pearson_stability_verification,
        "Spearman repeated-split analysis": spearman_stability,
        "Spearman repeated-split verification": spearman_stability_verification,
        "matched method comparison": method_comparison,
        "matched method verification": method_verification,
    }
    failed = [name for name, item in required.items() if item.get("status") != "PASS"]
    if failed:
        raise RuntimeError(f"Cannot lock results; unfinished or failed stage(s): {failed}")
    if preprocessing["final_matrix_shape"] != [5_000, 803]:
        raise ValueError("Preprocessing output does not match the verified matrix dimensions")
    if method_comparison["design"]["threshold_abs_r"] != 0.65:
        raise ValueError("The matched method comparison did not use the proposed 0.65 threshold")

    threshold_sensitivity: dict[str, Any] = {}
    for method in ["pearson", "spearman"]:
        sensitivity = {}
        for value in [0.60, 0.65, 0.70]:
            row = next(
                item for item in network["methods"][method]["threshold_metrics"]
                if float(item["threshold"]) == value
            )
            sensitivity[f"{value:.2f}"] = {
                "edges": row["edges"],
                "components": row["components"],
                "largest_component_genes": row["largest_component"],
                "isolated_genes": row["isolated_genes"],
                "five_split_mean_edge_jaccard": row["split_half_jaccard"],
                "permuted_null_edges": row["null_edges"],
                "same_gene_family_edge_enrichment": row["same_family_edge_enrichment"],
            }
        threshold_sensitivity[method.title()] = sensitivity

    comparison_methods = method_comparison["methods"]
    final_table = pd.read_csv(PROCESSED / "method_comparison" / "method_comparison_results.csv")
    final_table["reporting_role"] = final_table["method"].map({
        "Pearson": "Primary analysis",
        "Spearman": "Sensitivity analysis",
    })
    final_table["selection_status"] = "Locked in the final scientific results"
    final_table.to_csv(TABLE_OUTPUT, index=False)

    matrix_path = PROCESSED / "muscle_logcpm_corrected_top5000.parquet"
    symbols_path = PROCESSED / "gene_symbols.parquet"
    analysis = {
        "primary_method": "Pearson",
        "sensitivity_method": "Spearman",
        "primary_abs_correlation_threshold": 0.65,
        "threshold_graph": "Signed Pearson/Spearman edges retained when absolute correlation >= 0.65; positive and negative edges remain in the correlation network.",
        "module_graph": "Positive edges only (r >= 0.65), weighted Louvain, resolution 1.0, seed 42; modules with fewer than 10 genes are labeled M0.",
        "module_resolution": 1.0,
        "random_seed": 42,
        "reported_module_minimum_size": 10,
        "threshold_status": "Locked as a practical connectivity/specificity compromise; not a uniquely optimal or significance-derived cutoff.",
        "threshold_rationale": (
            "The pre-lock sweep showed that 0.60 retained substantially more edges, while 0.70 sharply reduced edges and increased isolated genes. "
            "At 0.65 the networks retain more connected structure than 0.70 while applying a stricter cutoff than 0.60. "
            "No permuted-null edges passed any of these thresholds. The original 0.70 network checkpoint is retained as a stringent sensitivity diagnostic."
        ),
        "threshold_sensitivity": threshold_sensitivity,
        "resolution_rationale": (
            "Resolution 1.0 is the working setting chosen in the notebook; it gives 21 reported Pearson modules covering 2,255 genes. "
            "No unique biological optimum is established."
        ),
    }

    enrichment_summary = {
        method: {
            **{key: value for key, value in summary.items() if key != "top_GO_BP_terms"},
            "top_GO_BP_terms": [
                {key: value for key, value in term.items() if key != "overlap_genes"}
                for term in summary["top_GO_BP_terms"][:10]
            ],
        }
        for method, summary in method_comparison["enrichment"].items()
    }

    result = {
        "status": "LOCKED",
        "scope": "Final scientific results and reproducibility contract for the GTEx skeletal-muscle co-expression analysis.",
        "dataset": {
            "resource": "GTEx v8",
            "tissue": "Muscle - Skeletal",
            "assay": "RNA-seq",
            "input_counts": "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_reads.gct.gz",
            "sample_attributes": "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt",
            "donor_phenotypes": "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt",
            "final_samples": 803,
        },
        "preprocessing": {
            "gene_id_handling": "Trim whitespace; remove Ensembl version suffix; sum raw counts for duplicate canonical IDs.",
            "missing_counts": "Drop genes with any missing counts; do not impute.",
            "normalization": "Counts per million (CPM).",
            "expression_transform": "log1p(CPM).",
            "expression_filter": "CPM >= 1 in at least 10 samples; 17,224 genes remain.",
            "covariate_adjustment": {
                "numeric": ["SMNTRNRT", "SMEXNCRT", "SEX"],
                "categorical": "DTHHRDY, dummy-coded with missing values as a separate level",
                "model": "Joint least-squares covariate fit; standardized covariates; restore gene means.",
            },
            "gene_selection": "Top 5,000 genes by variance after covariate correction.",
            "final_matrix_shape_genes_by_samples": [5_000, 803],
            "eda": {
                "minimum_mean_sample_correlation": min(eda["sample_correlation"]["mean_range"]),
            },
        },
        "locked_analysis": analysis,
        "primary_results": {
            "pearson": comparison_methods["Pearson"],
            "spearman_sensitivity": comparison_methods["Spearman"],
            "full_network_comparison": method_comparison["full_network_and_module_comparison"],
            "matched_module_and_hub_overlap": method_comparison["module_hub_overlap"],
            "enrichment_method": {
                "test": "One-sided hypergeometric over-representation test",
                "background": "All 5,000 unique selected gene symbols",
                "libraries": list(method_comparison["enrichment_library_snapshots"]),
                "term_size_in_background": [5, 500],
                "minimum_reported_overlap": 3,
                "multiple_testing": "Benjamini-Hochberg across all Pearson and Spearman module x library x term tests together; FDR < 0.05.",
                "joint_test_count": method_verification["combined_enrichment_tests_verified"],
                "by_method": enrichment_summary,
                "library_snapshots": method_comparison["enrichment_library_snapshots"],
            },
            "stability_design": {
                "repeats_per_method": 100,
                "half_networks_per_method": 200,
                "split": "50/50 StratifiedShuffleSplit by DTHHRDY including Missing; seed 42.",
                "conditional_scope": "Full-data preprocessing and top-5,000 gene universe are held fixed; resampling varies samples only.",
                "pearson_medians": {
                    key: value["median"] for key, value in pearson_stability["edge_metrics"].items()
                } | {
                    key: value["median"] for key, value in pearson_stability["module_metrics"].items()
                },
                "spearman_medians": {
                    key: value["median"] for key, value in spearman_stability["edge_metrics"].items()
                } | {
                    key: value["median"] for key, value in spearman_stability["module_metrics"].items()
                },
                "independent_verification": {
                    "pearson": pearson_stability_verification,
                    "spearman": spearman_stability_verification,
                    "method_comparison": method_verification,
                },
            },
            "enrichment_robustness": {
                "scope": "Pre-lock Pearson-only robustness analyses; separate from the final joint Pearson/Spearman enrichment correction.",
                "summary": enrichment_robustness["summary"],
            },
        },
        "main_conclusions": [
            "Pearson is selected as the primary method because it had higher median edge Jaccard, top-edge overlap, assigned-gene Jaccard, and best-match module Jaccard in the matched 100-split comparison, with broader global-FDR GO BP module coverage.",
            "Spearman is retained as a sensitivity analysis; it had higher all-gene and assigned-in-both module ARI and higher positive-graph modularity, so the methods do not agree on every stability measure.",
            "The full Pearson and Spearman networks share 14,355 edges (edge Jaccard 0.596); the top-5,000 edge overlap is 0.822 and shared-edge weights correlate at 0.995.",
            "Pearson at |r| >= 0.65 yields 21 reported modules covering 2,255 genes; 18 modules have at least one GO Biological Process term significant after the joint method-wide FDR correction.",
            "The repeated-split metrics quantify conditional sample-sampling stability and do not include uncertainty from preprocessing, gene selection, other tissues, or an independent cohort.",
        ],
        "limitations": [
            "Co-expression is association; correlation does not establish regulation, direction, or causation.",
            "The analysis is specific to GTEx v8 skeletal muscle and 803 post-mortem samples; tissue composition, cell-type mixture, donor structure, and remaining technical or biological confounding may affect correlations.",
            "Stability resampling holds the full-data preprocessing and selected 5,000-gene universe fixed, so it is conditional rather than an end-to-end bootstrap.",
            "Network topology and module membership depend on the selected correlation threshold and Louvain resolution; Spearman comparison documents method sensitivity.",
            "Enrichment depends on the frozen gene-set library snapshots, selected-gene universe, and annotation coverage; over-representation is not experimental validation.",
        ],
        "artifacts": {
            "analysis_matrix": "muscle_logcpm_corrected_top5000.parquet",
            "primary_membership": "module_membership_louvain_res1.0.parquet",
            "spearman_sensitivity_membership": "method_comparison/module_membership_spearman_abs0.65.parquet",
            "joint_method_enrichment": "method_comparison/module_enrichment_pearson_spearman.parquet",
            "method_results_table": "final_method_results.csv",
            "method_comparison_report": "method_comparison/method_comparison.json",
            "verification_report": "method_comparison/method_comparison_verification.json",
            "figures": method_comparison["outputs"]["figures"],
        },
        "provenance_hashes": {
            "analysis_matrix_sha256": sha256(matrix_path),
            "gene_symbol_map_sha256": sha256(symbols_path),
        },
    }
    write_json(OUTPUT, result, allow_nan=False)
    print(json.dumps({
        "status": result["status"],
        "primary_method": result["locked_analysis"]["primary_method"],
        "sensitivity_method": result["locked_analysis"]["sensitivity_method"],
        "threshold": result["locked_analysis"]["primary_abs_correlation_threshold"],
        "modules": result["primary_results"]["pearson"]["modules_size_at_least_10"],
        "joint_fdr_GO_BP_hits": result["primary_results"]["enrichment_method"]["by_method"]["Pearson"]["global_fdr_GO_BP_hits"],
        "verification_checks": method_verification["independent_checks"],
        "outputs": {"lock": str(OUTPUT), "method_table": str(TABLE_OUTPUT)},
    }, indent=2), flush=True)
    return result


if __name__ == "__main__":
    build()
