# Human skeletal muscle coexpression networks

This code accompanies *Stability of Gene Coexpression Networks in Human Skeletal Muscle and the Influence of Technical Factors* by Omar Asis. The pipeline builds Pearson and Spearman networks from 803 GTEx v8 skeletal-muscle samples and measures their stability over 100 repeated sample splits. See the [methods and results](docs/METHODS_AND_RESULTS.md) and [references](docs/REFERENCES.md).

## Reproduce the analysis

Use Python 3.14 in a new environment. From the repository root, follow the [input and environment guide](docs/REPRODUCIBILITY.md) to obtain the three GTEx files and check enrichment library versions. The count file and intermediate matrices are large. Sample-level and donor-level data are excluded from this release.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/pipeline/run_pipeline.py
```

The pipeline writes the method comparison, verification reports, and seven figures under `src/processed/`. See [the expected results](docs/REPRODUCIBILITY.md#4-check-the-results) before proceeding.

## Additional analyses

The scripts below use the saved pipeline outputs. Keep Python assertions enabled. Before running the covariate analysis, follow the [batch and covariate guide](paper/extended_analysis/README.md) to locate the archived GO Biological Process library.

```sh
PYTHONPATH=src python -m verification.verify_membership
PYTHONPATH=src python -m analysis.module_comparison
PYTHONPATH=src python -m analysis.recurrence_sensitivity
python paper/extended_analysis/covariates.py
python paper/extended_analysis/markers.py
python paper/extended_analysis/verify.py
python paper/analysis/manuscript_figures.py
```

The first three commands write the module recovery, edge comparison, and recurrence results to `src/processed/module_sensitivity/`. The last script draws the figures under `paper/figures/` using Times New Roman or a DejaVu Serif fallback. Review the counts before interpreting a rerun with different library or software versions.

## What to check

| Question | Output | Expected result |
|---|---|---|
| How stable are the two halves? | `src/processed/final_method_results.csv` | Pearson median edge Jaccard 0.533 and top-5,000 overlap 0.704 |
| Which groups matched exactly? | `src/processed/module_sensitivity/exact_membership.csv` | M015 matched exactly in 200 of 200 halves and M012 in 22 halves |
| Did the two flagged modules drive recurrence? | `src/processed/module_sensitivity/recurrence_sensitivity.csv` | Excluding 204 edges left the five medians unchanged |
| Were marker scores associated with batch composition? | `paper/extended_analysis/results/associations.csv` | Adjusted differences of 1.22 for pancreas and 1.21 for esophagus by batch ID |
| Did extra adjustment change the network? | `paper/extended_analysis/results/network.json` | 22,911 shared edges and 4,862 shared top-5,000 pairs |

All 200 half-networks reuse the same cohort. Batch IDs and recorded dates do not establish read origin. The additional covariate analysis holds the 5,000 genes fixed. The scripts generate sample-level files locally. Keep those files out of public releases.
