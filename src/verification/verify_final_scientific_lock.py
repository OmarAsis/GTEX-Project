"""Verify that the final scientific lock matches all completed analyses."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from shared.pipeline_utils import read_json, sha256, write_json

from shared.paths import PROCESSED

LOCK_PATH = PROCESSED / "final_scientific_results.json"
VERIFICATION_PATH = PROCESSED / "final_scientific_lock_verification.json"
CHECKS = 0


def check(condition: bool, message: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(message)




def run() -> dict:
    global CHECKS
    CHECKS = 0
    lock = read_json(LOCK_PATH)
    processed_params = read_json(PROCESSED / "preprocessing_params.json")
    eda = read_json(PROCESSED / "eda_summary.json")
    network = read_json(PROCESSED / "network_analysis.json")
    modules = read_json(PROCESSED / "module_analysis.json")
    enrichment = read_json(PROCESSED / "enrichment" / "enrichment_analysis.json")
    method_report = read_json(PROCESSED / "method_comparison" / "method_comparison.json")
    method_verify = read_json(PROCESSED / "method_comparison" / "method_comparison_verification.json")
    pearson_stability = read_json(PROCESSED / "stability" / "stability_experiments.json")
    spearman_stability = read_json(PROCESSED / "stability" / "spearman" / "spearman_stability.json")

    check(lock["status"] == "LOCKED", "Final results are not marked LOCKED")
    check(lock["locked_analysis"]["primary_method"] == "Pearson", "Primary correlation method differs")
    check(lock["locked_analysis"]["sensitivity_method"] == "Spearman", "Sensitivity correlation method differs")
    threshold = lock["locked_analysis"]["primary_abs_correlation_threshold"]
    check(threshold == 0.65, "Final threshold is not 0.65")
    check(processed_params["final_matrix_shape"] == [5_000, 803], "Processed preprocessing record matrix shape differs")
    check(lock["preprocessing"]["final_matrix_shape_genes_by_samples"] == [5_000, 803],
          "Locked preprocessing dimensions differ")
    check(lock["dataset"]["final_samples"] == 803, "Dataset sample count differs")
    check(np.isclose(lock["preprocessing"]["eda"]["minimum_mean_sample_correlation"],
                     min(eda["sample_correlation"]["mean_range"])),
          "Locked EDA minimum sample correlation differs")

    check(modules["input"]["threshold_r"] == threshold, "Module analysis threshold differs from lock")
    check(modules["method"]["selected_resolution_for_characterization"] == lock["locked_analysis"]["module_resolution"],
          "Module resolution differs from lock")
    check(enrichment["input"]["threshold_r"] == threshold, "Enrichment threshold differs from lock")
    check(enrichment["input"]["module_resolution"] == lock["locked_analysis"]["module_resolution"],
          "Enrichment resolution differs from lock")
    check(method_report["design"]["threshold_abs_r"] == threshold, "Method comparison threshold differs from lock")
    check(method_report["design"]["module_rule"].endswith("minimum reported size 10"),
          "Method comparison module rule differs")
    check(0.7 in network["thresholds_tested"], "0.70 threshold is absent from the sensitivity sweep")
    check("0.70" in lock["locked_analysis"]["threshold_sensitivity"]["Pearson"],
          "0.70 sensitivity reference is absent from the lock")

    for method, key in [("Pearson", "pearson"), ("Spearman", "spearman_sensitivity")]:
        locked = lock["primary_results"][key]
        observed = method_report["methods"][method]
        check(locked["method"] == observed["method"], f"Method identity differs for {method}")
        check(locked["full_data_edges_abs_threshold"] == observed["full_data_edges_abs_threshold"],
              f"Full network edge count differs for {method}")
        check(locked["modules_size_at_least_10"] == observed["modules_size_at_least_10"],
              f"Module count differs for {method}")
        check(locked["median_split_edge_jaccard"] == observed["median_split_edge_jaccard"],
              f"Edge stability differs for {method}")
        check(locked["median_split_module_ari_all_genes"] == observed["median_split_module_ari_all_genes"],
              f"Module stability differs for {method}")
    check(lock["primary_results"]["pearson"]["modules_size_at_least_10"] == 21,
          "Primary module count differs from the locked analysis")
    check(lock["primary_results"]["pearson"]["genes_in_modules"] == 2_255,
          "Primary assigned gene count differs")
    check(lock["primary_results"]["spearman_sensitivity"]["modules_size_at_least_10"] == 19,
          "Spearman sensitivity module count differs")

    joint = lock["primary_results"]["enrichment_method"]
    check(joint["joint_test_count"] == method_verify["combined_enrichment_tests_verified"] == 195_720,
          "Joint enrichment test count differs")
    check("Pearson and Spearman" in joint["multiple_testing"], "Enrichment FDR family does not span both methods")
    check(joint["libraries"] == list(method_report["enrichment_library_snapshots"]),
          "Enrichment library set differs")
    check(pearson_stability["design"]["repeats"] == spearman_stability["design"]["repeats"] == 100,
          "The method stability runs do not both have 100 repeats")
    check(pearson_stability["design"]["threshold_abs_r"] == threshold and
          spearman_stability["design"]["threshold_abs_r"] == threshold,
          "A stability run uses a different threshold")
    verification = lock["primary_results"]["stability_design"]["independent_verification"]
    check(verification["pearson"]["status"] == verification["spearman"]["status"] == "PASS",
          "A split-half verifier did not pass")
    check(verification["method_comparison"]["status"] == "PASS" and
          verification["method_comparison"]["independent_checks"] == method_verify["independent_checks"],
          "Method comparison verifier differs")

    matrix_path = PROCESSED / "muscle_logcpm_corrected_top5000.parquet"
    symbols_path = PROCESSED / "gene_symbols.parquet"
    check(lock["provenance_hashes"]["analysis_matrix_sha256"] == sha256(matrix_path),
          "Locked expression matrix hash differs")
    check(lock["provenance_hashes"]["gene_symbol_map_sha256"] == sha256(symbols_path),
          "Locked gene-symbol map hash differs")
    table = pd.read_csv(PROCESSED / "final_method_results.csv")
    check(table["reporting_role"].tolist() == ["Primary analysis", "Sensitivity analysis"],
          "Final method table roles differ")
    check(table["selection_status"].eq("Locked in the final scientific results").all(),
          "Final result table is not locked")
    artifacts = [
        PROCESSED / "final_method_results.csv",
        PROCESSED / "method_comparison" / "module_enrichment_pearson_spearman.parquet",
        PROCESSED / "method_comparison" / "module_membership_spearman_abs0.65.parquet",
        PROCESSED / "module_membership_louvain_res1.0.parquet",
    ]
    for path in artifacts:
        check(path.is_file() and path.stat().st_size > 0, f"Locked analysis artifact is missing: {path.name}")

    result = {
        "status": "PASS",
        "independent_checks": CHECKS,
        "primary_method": lock["locked_analysis"]["primary_method"],
        "sensitivity_method": lock["locked_analysis"]["sensitivity_method"],
        "threshold_abs_r": threshold,
        "modules": lock["primary_results"]["pearson"]["modules_size_at_least_10"],
        "samples": lock["dataset"]["final_samples"],
        "joint_enrichment_tests": joint["joint_test_count"],
        "matrix_hash_verified": True,
        "gene_symbol_map_hash_verified": True,
    }
    write_json(VERIFICATION_PATH, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run()
