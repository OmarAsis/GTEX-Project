"""Exercise the explorer edge cases and verify the seven-figure report set."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from application.gene_explorer import get_module_explorer, search_gene
from application.gene_explorer_app import ExplorerHandler, MAX_REQUEST_BYTES

from shared.paths import PROCESSED
from shared.pipeline_utils import sha256, write_json

CHECKS = 0


def check(condition: bool, message: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(message)


def request(base: str, path: str, payload: object | None = None,
            raw_body: bytes | None = None, method: str | None = None):
    if raw_body is not None:
        body = raw_body
        verb = method or "POST"
    elif payload is None:
        body = None
        verb = method or "GET"
    else:
        body = json.dumps(payload).encode("utf-8")
        verb = method or "POST"
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = Request(base + path, data=body, headers=headers, method=verb)
    try:
        with urlopen(req, timeout=20) as response:
            result = response.status, response.read()
    except HTTPError as error:
        result = error.code, error.read()
    return result



def _verify_figures() -> dict:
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
    return {"figure_files": actual, "pairwise_gene_pairs": corr["pairs"]}


def run() -> dict:
    global CHECKS
    CHECKS = 0
    figures = _verify_figures()

    # Direct service checks provide exact expected behavior before HTTP wrapping.
    check(search_gene("")["status"] == "invalid", "Empty gene query must be rejected")
    check(search_gene(None)["status"] == "invalid", "Non-string gene query must be rejected")
    check(search_gene("PES1", 1.01)["status"] == "invalid", "Out-of-range threshold must be rejected")
    check(search_gene("NOT_A_REAL_GENE")["status"] == "not_found",
          "Unknown symbol must return not_found")
    pes1_profile = search_gene("PES1", 0.65)
    large = pes1_profile["local_network"]
    check(pes1_profile["gene"]["full_threshold_network_degree"] == 114,
          "PES1 signed-network degree must count its 114 positive and negative edges")
    check(np.isclose(pes1_profile["gene"]["full_threshold_network_weighted_degree"],
                     82.18259515775257, rtol=0, atol=1e-10),
          "PES1 signed weighted degree differs from the locked network-hub table")
    check(large["all_thresholded_neighbors"] == 114 and large["displayed_neighbors"] == 50
          and large["truncated"] is True,
          "Large PES1 neighborhood must be reported as capped at 50")
    check(len(large["nodes"]) == 51 and len(large["edges"]) >= 50,
          "Large-neighborhood graph node/edge payload is incomplete")
    empty = search_gene("ACTN3", 0.99)["local_network"]
    check(empty["all_thresholded_neighbors"] == 0 and empty["displayed_neighbors"] == 0
          and len(empty["nodes"]) == 1 and len(empty["edges"]) == 0,
          "ACTN3 at |r| ≥ 0.99 should render as an isolated selected node")
    try:
        get_module_explorer("M001", threshold=0.64)
    except ValueError:
        check(True, "Below-lock module threshold is rejected")
    else:
        check(False, "Below-lock module threshold was accepted")

    server = ThreadingHTTPServer(("127.0.0.1", 0), ExplorerHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        status, body = request(base, "/api/health")
        health = json.loads(body)
        check(status == 200 and health["genes"] == 5_000 and health["samples"] == 803,
              "Health endpoint does not identify the locked matrix")
        status, body = request(base, "/")
        page = body.decode("utf-8")
        check(status == 200 and "Signed-network degree" in page,
              "Gene profile does not label signed-network degree")
        status, body = request(base, "/api/gene", {"gene": "PES1", "network_threshold": 0.65})
        payload = json.loads(body)
        check(status == 200 and payload["local_network"]["displayed_neighbors"] == 50,
              "PES1 HTTP endpoint failed for a large neighborhood")
        graph = payload["local_network"]
        node_ids = {node["gene_id"] for node in graph["nodes"]}
        check(len(node_ids) == 51 and sum(node["is_selected"] for node in graph["nodes"]) == 1,
              "Local network node identities or selected-gene marker are invalid")
        check(all(edge["source"] in node_ids and edge["target"] in node_ids
                  and np.isfinite(edge["pearson_r"]) and edge["absolute_r"] >= 0.65
                  for edge in graph["edges"]),
              "Local network edges have invalid endpoints or fail the threshold")
        status, body = request(base, "/api/module", {"module_id": "M001", "threshold": 0.65})
        module = json.loads(body)
        check(status == 200 and len(module["nodes"]) <= 30
              and all(edge["direction"] == "positive" for edge in module["edges"]),
              "Module graph is invalid or exceeds its 30-node display limit")

        cases = [
            ({"gene": ""}, 400, "empty gene"),
            ({"gene": []}, 400, "non-string gene"),
            ({"gene": "x" * 130}, 400, "overlong gene"),
            ({"gene": "NOT_A_REAL_GENE"}, 404, "unknown gene"),
            ({"gene": "PES1", "network_threshold": "not numeric"}, 400, "weird threshold"),
            ({"gene": "ACTN3", "network_threshold": 0.99}, 200, "empty neighborhood"),
        ]
        for payload, expected_status, label in cases:
            status, body = request(base, "/api/gene", payload)
            response = json.loads(body)
            check(status == expected_status, f"HTTP status failed for {label}: {status}")
            if label == "empty neighborhood":
                check(len(response["local_network"]["nodes"]) == 1
                      and response["local_network"]["edges"] == [],
                      "Empty neighborhood HTTP graph is not a single selected node")
        status, body = request(base, "/api/gene", raw_body=b"not json")
        check(status == 400, "Malformed JSON request must return 400")
        status, _ = request(base, "/api/gene", raw_body=b"{" + b" " * MAX_REQUEST_BYTES + b"}")
        check(status == 413, "Oversized request must return 413")
        status, body = request(base, "/api/module", {"module_id": "M999"})
        check(status == 400, "Unknown module must return 400")

        status, body = request(base, "/app.js")
        js = body.decode("utf-8")
        check(status == 200 and "renderGraph" in js and "createElementNS" in js,
              "SVG network visualization code did not load")
        check("signed-network degree counts both signs" in js,
              "Gene profile does not explain positive-only module metrics vs. signed degree")
        status, body = request(base, "/styles.css")
        check(status == 200 and ".graph-wrap svg" in body.decode("utf-8"),
              "Network visualization styles did not load")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    report = {
        "status": "PASS",
        "independent_checks": CHECKS,
        "figures": figures,
        "app_cases": ["invalid", "unknown", "malformed JSON", "oversized payload",
                      "large ego network", "empty ego network", "invalid module", "SVG assets"],
    }
    output = PROCESSED / "app_and_figures_verification.json"
    write_json(output, report, allow_nan=False)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    run()
