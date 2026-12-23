# Human skeletal muscle coexpression networks

The pipeline builds Pearson and Spearman networks from 803 GTEx v8 skeletal-muscle samples and measures their stability over 100 repeated sample splits. See the [methods and results](docs/METHODS_AND_RESULTS.md) and [references](docs/REFERENCES.md).

## Reproduce the analysis

Use Python 3.14 in a new environment. From the repository root, follow the [input and environment guide](docs/REPRODUCIBILITY.md) to obtain the three GTEx files and check enrichment library versions. The count file and intermediate matrices are large. Sample-level and donor-level data are excluded from this release.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/pipeline/run_pipeline.py
```

The pipeline writes the method comparison, verification reports, and seven figures under `src/processed/`. See [the expected results](docs/REPRODUCIBILITY.md#4-check-the-results) before proceeding.

## Stability checks

Use `src/processed/final_method_results.csv` to compare the two halves of each sample split. In the reference run, the median Pearson edge Jaccard index was 0.533 and the median overlap among the strongest 5,000 edges was 0.704. All 200 half-networks reuse the same cohort.

## Local data

Keep sample-level inputs and generated results out of version control. The pipeline reads the GTEx files from `data/` and writes to `src/processed/`. Both locations are covered by the repository’s ignore rules for data files.

## Batch and covariate checks

The [batch and covariate guide](docs/BATCH_COVARIATES.md) explains how to reproduce the marker-score associations, refit the network with additional covariates, and verify both analyses. The results go to `src/processed/batch_covariates/`.

| Output | Reference result |
| --- | --- |
| `associations.csv` | Adjusted marker-score differences by batch ID of 1.22 for pancreas and 1.21 for esophagus |
| `network.json` | 22,911 shared edges and 4,862 shared top-5,000 pairs |

Batch associations alone cannot establish the origin of sequencing reads.
