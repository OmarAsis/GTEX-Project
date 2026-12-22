"""Verify the seven report figures against the saved analysis manifest."""

from __future__ import annotations

import json

from shared.paths import PROCESSED
from shared.pipeline_utils import sha256, write_json


def run() -> dict:
    checks = 0

    def check(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    folder = PROCESSED / "final_figures"
    manifest = json.loads((folder / "final_figures.json").read_text())
    check(manifest["status"] == "PASS", "Final figure manifest is not PASS")
    check(manifest["figure_count"] == 7 and len(manifest["figures"]) == 7,
          "The final figure set must contain exactly seven figures")
    actual = []
    for figure in manifest["figures"]:
        path = folder / figure["filename"]
        check(path.is_file(), f"Missing figure: {path.name}")
        check(sha256(path) == figure["sha256"], f"Figure hash changed: {path.name}")
        actual.append(path.name)
    check(actual == [f"{index:02d}_{name}" for index, name in enumerate([
        "dataset_pca.png", "preprocessing_qc.png", "gene_correlation_distribution.png",
        "local_network_ego.png", "module_overview.png", "joint_fdr_go_bp.png",
        "method_stability.png",
    ], start=1)], "Figure files are not in the planned 01–07 sequence")
    summaries = manifest["recomputed_summaries"]
    corr = summaries["pairwise_gene_correlations"]
    check(corr["pairs"] == 12_497_500, "Pairwise plot does not cover all 5,000-gene pairs")
    check(corr["pearson_edges_abs_threshold"] == 23_751,
          "Pairwise Pearson tail differs from the locked network")
    check(corr["spearman_edges_abs_threshold"] == 14_687,
          "Pairwise Spearman tail differs from the locked network")
    check(summaries["local_network"]["center_symbol"] == "PES1"
          and summaries["local_network"]["displayed_direct_edges"] == 15
          and summaries["local_network"]["center_full_degree"] == 114,
          "PES1 local-network figure does not match the locked graph")
    check(summaries["module_overview"]["modules"] == 21,
          "Module overview does not match the 21 reportable modules")
    check(summaries["preprocessing_qc"]["final_analysis_shape_genes_by_samples"] == [5_000, 803],
          "Preprocessing figure does not match the final analysis matrix")
    report = {
        "status": "PASS",
        "independent_checks": checks,
        "figures": {"figure_files": actual, "pairwise_gene_pairs": corr["pairs"]},
    }
    write_json(PROCESSED / "figures_verification.json", report, allow_nan=False)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    run()
