# Methods, results, and discussion

## Summary

This project asks how strongly genes co-vary across GTEx v8 skeletal-muscle samples and whether thresholded co-expression modules remain recognizable when the available samples change. The primary network uses Pearson correlation. Spearman correlation provides a sensitivity analysis. The analysis does not infer causal or regulatory direction.

## Dataset and preprocessing

Gene-level RNA-seq read counts and sample/donor annotations were obtained from GTEx v8. Samples were selected with `SMTSD == "Muscle - Skeletal"` and `SMAFRZE == "RNASEQ"`. The analysis includes 803 samples. The lowest observed mean sample correlation was 0.8784. Sample correlations summarize data quality.

Gene identifiers were trimmed and Ensembl version suffixes removed. Rows that mapped to the same canonical identifier were summed before normalization. Genes with missing count values were dropped without imputation. Counts were converted to counts per million, and `log1p(CPM)` was applied. Genes were retained if CPM was at least 1 in at least 10 samples, leaving 17,224 genes.

The logged matrix was adjusted by a joint least-squares model containing numeric `SMNTRNRT`, `SMEXNCRT`, and donor `SEX`, plus dummy-coded `DTHHRDY` categories with missingness represented as a separate level. Covariates were standardized. Gene means were restored after subtracting the fitted covariate component. The final analysis matrix contains the 5,000 genes with the largest corrected-expression variance across 803 samples.

## Correlation networks

Pearson and Spearman correlations were calculated for all 12,497,500 unordered gene pairs. Signed undirected edges were retained when `|r| ≥ 0.65`. The threshold was selected as a practical compromise. A cutoff of 0.60 retained many more edges, while 0.70 sharply reduced connectivity and increased isolates. No permuted-null edges passed the tested thresholds. This cutoff is not a p-value threshold and was not selected as a uniquely optimal value.

The Pearson network contains 23,751 edges (23,116 positive and 635 negative). The Spearman network contains 14,687 edges (14,413 positive and 274 negative). The two full networks share 14,355 edges (Jaccard 0.596). Their strongest 5,000-edge sets overlap by 0.822, shared-edge weights correlate at 0.995, and shared edge signs agree throughout.

## Modules and enrichment

Modules were detected on the **positive-edge Pearson graph only** (`r ≥ 0.65`), using weighted Louvain with resolution 1.0 and seed 42. Communities smaller than 10 genes were assigned `M0`. The reportable modules contain 2,255 genes in 21 modules. Median module size is 24 genes, the largest module has 431 genes, and positive-graph modularity is 0.617.

For each reportable module, one-sided hypergeometric over-representation tests used all 5,000 selected symbols as the background. The libraries were GO Biological Process, GO Molecular Function, GO Cellular Component, KEGG, Reactome, and MSigDB Hallmark, using the named snapshots recorded in the results lock. Terms with 5–500 background genes were tested. Reported terms required at least 3 overlapping genes. Benjamini–Hochberg correction was applied over the combined 195,720 Pearson and Spearman module × library × term tests. At global FDR < 0.05, the analysis reports 561 Pearson hits and 468 Spearman hits across the six libraries. Pearson has 204 global-FDR GO Biological Process terms, with at least one such term in 18 of 21 reportable modules.

Some module annotations are consistent with contractile and ribosomal programs. Other modules are enriched for interferon response, antigen presentation, immunoglobulins, macrophage activity, keratins, or digestive-enzyme genes. In bulk skeletal-muscle tissue, these results may reflect cell composition, tissue admixture, or other sample-level structure. Enrichment labels summarize gene-set overlap. Module function requires experimental confirmation.

## Stability and method comparison

For each method, 100 repeated 50/50 sample splits were stratified by `DTHHRDY`, including missing values as a stratum, with seed 42. A network and module partition were recomputed within each half. The full-data preprocessing and top-5,000 gene universe were held fixed. The results measure stability conditional on those choices.

| Median metric across 100 splits | Pearson | Spearman |
|---|---:|---:|
| Thresholded edge Jaccard | 0.533 | 0.515 |
| Top-5,000 edge overlap | 0.704 | 0.688 |
| Correlation of shared edge weights | 0.988 | 0.985 |
| Module ARI, all genes (`M0` included) | 0.679 | 0.695 |
| Jaccard of genes assigned in both halves | 0.787 | 0.744 |
| Best-match module Jaccard | 0.558 | 0.472 |

Pearson was selected as primary because it had higher median edge Jaccard, top-edge overlap, assigned-gene Jaccard, best-match module Jaccard, and broader global-FDR GO BP module coverage. Spearman had higher module ARI and higher positive-graph modularity. The evidence supports Pearson as the chosen reporting method under the stated criteria. It does not establish that Pearson is universally superior.

## Discussion and limitations

The analysis identifies reproducible co-expression structure within this GTEx v8 skeletal-muscle dataset. The sample-split metrics show that the most reproducible edges have highly concordant weights and signs, while module membership and thresholded edge sets vary more. The Pearson and Spearman analyses broadly agree on many strong relationships, but method choice changes graph density, module membership, and enrichment coverage.

Interpretation is limited by the bulk, post-mortem, single-tissue dataset and by possible donor, tissue-composition, cell-type, technical, and unmeasured biological effects. Correlation does not establish that one gene regulates another, does not identify causal direction, and does not validate a pathway. Network and module boundaries depend on the correlation threshold and Louvain resolution. The resampling design holds preprocessing and gene selection fixed, and there is no independent cohort or experimental validation. Enrichment results depend on the selected 5,000-gene background, annotation coverage, and the frozen library snapshots. These results should be treated as hypotheses for follow-up.

## Reproducibility pointers

The locked numeric summary, threshold rationale, sensitivity analysis, analysis matrix and symbol map hashes, library versions, and limitations are recorded in `src/processed/final_scientific_results.json`. The seven report figures are in `src/processed/final_figures/`. Rebuild instructions and verification commands are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
