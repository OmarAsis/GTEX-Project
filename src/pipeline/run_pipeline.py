"""Run the analysis pipeline in dependency order, with optional verification."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SRC = Path(__file__).resolve().parents[1]
STAGES = [
    "pipeline/preprocessing.py",
    "pipeline/finalize_preprocessing.py",
    "verification/verify_preprocessing.py",
    "pipeline/network_analysis.py",
    "pipeline/network_visualizations.py",
    "pipeline/module_analysis.py",
    "pipeline/enrichment_analysis.py",
    "pipeline/enrichment_robustness.py",
    "pipeline/module_visualizations.py",
    "pipeline/stability_experiments.py",
    "verification/verify_stability_experiments.py",
    "pipeline/stability_spearman.py",
    "verification/verify_stability_spearman.py",
    "pipeline/method_comparison.py",
    "verification/verify_method_comparison.py",
    "pipeline/final_scientific_lock.py",
    "verification/verify_final_scientific_lock.py",
    "pipeline/final_figures.py",
    "verification/verify_app_and_figures.py",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-stage",
        choices=STAGES,
        help="Resume at a stage whose prerequisite outputs already exist.",
    )
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="Skip independent verify_*.py checks after rebuilding stages.",
    )
    args = parser.parse_args()
    start = STAGES.index(args.from_stage) if args.from_stage else 0
    for number, stage in enumerate(STAGES[start:], start=start + 1):
        if args.skip_verification and stage.startswith("verification/"):
            print(f"\n[{number}/{len(STAGES)}] skipped {stage}", flush=True)
            continue
        path = SRC / stage
        if not path.is_file():
            raise FileNotFoundError(f"Pipeline stage is missing: {path}")
        print(f"\n[{number}/{len(STAGES)}] {stage}", flush=True)
        subprocess.run(
            [sys.executable, "-m", _module_name(stage)],
            cwd=SRC,
            check=True,
        )
    if args.skip_verification:
        print("\nPipeline stages completed successfully; verification stages were skipped.", flush=True)
    else:
        print("\nPipeline and verification stages completed successfully.", flush=True)


def _module_name(stage: str) -> str:
    return stage.removesuffix(".py").replace("/", ".")

if __name__ == "__main__":
    main()
