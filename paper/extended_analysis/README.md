# Batch associations and expanded covariate analysis

These scripts reproduce Figures 6 and 7 and Tables S8 and S9 of the manuscript. All analyses read the existing project inputs. They write only under `paper/`. The analysis uses the full muscle cohort and does not rerun the 100 sample splits.

## Reproduction

Run from the repository root using the project's scientific Python environment. The tested environment was Python 3.14.7 with NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1, NetworkX 3.7, scikit-learn 1.9.1, PyArrow 26.0.0, Matplotlib 3.11.2 and Pillow 12.3.0. The versions are pinned in the project’s `requirements.txt`. Keep assertions enabled. The pilot fits both models on 100 genes. It does not replace the full results.

```sh
.venv/bin/python -B paper/extended_analysis/covariates.py --check
.venv/bin/python -B paper/extended_analysis/covariates.py
.venv/bin/python -B paper/extended_analysis/markers.py
.venv/bin/python -B paper/extended_analysis/verify.py
.venv/bin/python -B paper/extended_analysis/figures.py
```

Use the original project directories and the following inputs.

- `data/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt` and `data/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt`. Use the v8 files from the [GTEx Portal](https://gtexportal.org/home/downloads/adult-gtex/).
- Under `src/processed/`, use `muscle_logcpm_filtered.parquet`, `muscle_logcpm_corrected_top5000.parquet`, `network_edges_pearson_abs0.65.parquet`, `module_membership_louvain_res1.0.parquet`, `enrichment/enrichment_analysis.json` and `enrichment/module_enrichment_all_tests.parquet`. See the project's `docs/REPRODUCIBILITY.md` for the original pipeline. No GCT reread is required for these extensions.
- For enrichment, provide the archived `Enrichr.GO_Biological_Process_2023.gmt` under `~/.cache/gseapy/`, or set `GMT_DIR` to the directory containing it. The file is not redistributed. The analysis checks SHA-256 against the original enrichment manifest (e9721c404d0b6b17a3bd59924f410b88689836c094e503becfbad5b170a09632). A changed library will fail this check. The batch analysis is independent of the GMT file.

The code release reproduces the analyses and figures. Page layout files are separate.

## Batch comparison

The [Nieuwenhuis et al. study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7176728/) motivated the panels. For each of the 803 unique donors, average the sample-standardized log1p(CPM) values for PRSS1, CLPS, PNLIP and CELA3A (M015) or KRT4 and KRT13 (M012). Each gene is centered and scaled across muscle samples with sample SD before regression. The panel average is not standardized a second time. Other genes listed in Table S5 are descriptive.

Use RNASEQ rows only. An ID or date match requires at least one annotated pancreas or esophagus sample with that key. A donor match is not required. The primary esophagus comparison includes all three subsites. The mucosa check uses SMTSD. One muscle sample lacks both fields and remains in scoring and both networks. Unknown source keys are ignored, so an unrecorded match is possible. The [v8 dictionary](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/GetListOfAllObjects.cgi?object_type=variable&study_id=phs000424.v8.p2) describes SMGEBTCHD as a batch date. It may differ from sequencing date.

Each primary regression uses 802 observations, a binary sharing indicator, the expanded model covariates, center and recorded year as factors. One missing center has its own level. Each muscle batch maps to one recorded date, and 34 dates contain multiple muscle batches. The CR1 sandwich multiplies the covariance by G/(G-1) × (n-1)/(n-k), with G = 148 dates, n = 802 observations and k fitted coefficients including the intercept. The t reference uses G-1 degrees of freedom. This allows within-date dependence and assumes independent dates. Intervals are pointwise. Only the four primary adjusted P values enter Benjamini–Hochberg correction.

Check sensitivity by adding log total RNASEQ group size, excluding 2012 after observing the imbalance, and restricting esophagus to mucosa. Within-date comparisons average unadjusted mean differences over dates with both types of muscle batch. Only one such date exists for all esophagus, so that contrast has little generalizability. Year imbalance, tissue composition, unmeasured processing and unknown read provenance limit causal interpretation. No sample receives a contamination label.

## Comparing networks

The model regresses each gene's log1p(CPM) on an intercept, SMNTRNRT, SMEXNCRT, SEX (code 1 indicator) and DTHHRDY (missing level for 12 donors). The expanded design adds AGE as six bands, linear SMRIN and linear SMTSISCH, with no missing values for these three fields. Factors drop one reference level. Nonconstant predictors are standardized. Effects are additive with no interactions. Restore the gene mean to each residual vector. Holding the original 5,000 genes fixed isolates sensitivity to adjustment, conditional on the initial selection.

Use absolute Pearson r ≥ 0.65 for the edge set and positive r ≥ 0.65 for weighted Louvain with seed 42 and resolution 1.0. Label groups with fewer than 10 genes M0. All-gene ARI treats M0 as a single label. Also report ARI on genes assigned in both models. Rank edges by absolute r and divide top-k intersection by k. Every tested k is below both edge counts. Independently maximize membership Jaccard per module in each direction, allowing repeated matches. Expanded labels begin with E. Test the 2,755 GO BP terms with 5–500 of the 5,000 background symbols, using one-sided hypergeometric tests. Apply Benjamini–Hochberg across all 118,465 model-module-term combinations before filtering to q < 0.05 and overlap ≥ 3. This test family differs from the manuscript's Pearson versus Spearman analysis.

## Output guide

All tables are under `results/`. The two PNGs go in `paper/figures/`.

| Output | Contents |
|---|---|
| batch_audit.json, markers.csv | Missing keys, sample counts and gene summaries |
| sample_scores.csv | GTEx sample IDs, recorded keys, six log expression values, scores and source match counts. Blank counts indicate an unknown key. This file contains sample-level data. |
| associations.csv | Group counts and summaries, coefficients, date-clustered uncertainty, primary q values and sensitivity estimates |
| group_variation.csv | Descriptive one-way R² and adjusted R² for batch and date |
| calendar.csv, sensitivity.csv | Year balance, exclusion of 2012, and within-date contrasts. Blank inference fields indicate descriptive contrasts. |
| network.json | Design columns, missing values, edge counts, top-k intersections, ARI and enrichment counts |
| edge_union.csv.gz | Signed correlations for retained pairs. A blank means that model did not retain the pair. |
| membership.csv, module_matches.csv | Per-gene labels, module sizes and matches in both directions, leading significant GO terms |
| go_bp_tests.parquet | All tests including zero overlaps, raw P and adjusted q |
| 08_marker_scores.png, 09_module_comparison.png | Empirical score distributions and paired module comparisons |

The original refit must reproduce expression, signed edges and module labels. The separate verification script uses partial regression for the four primary estimates and standard errors, projects the added covariates off the original design to reconstruct every expanded edge, and checks the two flagged memberships, ARI and all 57,855 baseline GO overlaps and P values against saved results. Expected results include 23,429 expanded edges, 22,911 shared edges, 4,862 shared top-5,000 pairs and 22 expanded modules.
