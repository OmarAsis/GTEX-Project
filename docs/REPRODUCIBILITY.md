# Reproduce the GTEx skeletal-muscle analysis

Run the commands below from the repository root in a fresh checkout. The reference run used Python 3.14.7 on macOS. The pipeline writes intermediate files and results to `src/processed/`. Use a separate checkout if you need to preserve an earlier run.

## 1. Prepare the environment

On macOS or Linux, create a virtual environment and install the [pinned dependencies](../requirements.txt).

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python src/pipeline/run_pipeline.py --help
mkdir -p data
```

## 2. Supply the three input files

Download the following files from the [GTEx Portal](https://gtexportal.org/home/downloads/adult-gtex/) and place them directly in `data/`. Select the **v8 gene read counts** and keep the counts file compressed. The pipeline computes CPM from counts, so TPM values would change the analysis.

| File | Purpose |
| --- | --- |
| `GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_reads.gct.gz` | Gene-level read counts |
| `GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt` | Identify skeletal-muscle RNA-seq samples |
| `GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt` | Match donor covariates to samples |

## 3. Run the pipeline

```sh
python src/pipeline/run_pipeline.py
```

The [runner](../src/pipeline/run_pipeline.py) processes the samples, builds Pearson and Spearman networks, identifies modules, tests enrichment, compares stability across repeated sample splits, and generates figures. The resampling stages can take considerable time. The last verification step checks the seven figures and their hashes against the generated manifest. It writes the report to `src/processed/figures_verification.json`.

Keep verification enabled on a fresh run. The [final results stage](../src/pipeline/final_scientific_lock.py) reads verification reports from both stability analyses and the method comparison. Using `--skip-verification` can leave those reports missing or stale.

If a stage fails, correct the cause and use `--from-stage` only when all earlier outputs are current. For example, to resume at enrichment after module analysis succeeds, run `python src/pipeline/run_pipeline.py --from-stage pipeline/enrichment_analysis.py`.

## 4. Check the results

Compare the files under `src/processed/` with these reference values.

| Output | Expected result |
| --- | --- |
| `muscle_logcpm_corrected_top5000.parquet` | 5,000 genes by 803 samples |
| `final_method_results.csv` | Pearson and Spearman results at an absolute correlation cutoff of 0.65 |
| `final_scientific_results.json` | Status `LOCKED`, 23,751 Pearson edges, 14,687 Spearman edges and 21 reportable Pearson modules |
| `final_figures/final_figures.json` | Status `PASS` and seven figures |

## Enrichment library versions

GSEApy reads cached gene sets from `~/.cache/gseapy/` and may need internet access to download missing libraries. Compare the recorded `source_file_sha256` values in `final_scientific_results.json` with the reference hashes below. A different snapshot can change enrichment results even when the library name matches.

| Library snapshot | Locked GMT SHA-256 |
|---|---|
| `GO_Biological_Process_2023` | `e9721c404d0b6b17a3bd59924f410b88689836c094e503becfbad5b170a09632` |
| `GO_Molecular_Function_2023` | `f8c110160add4a4ac546ac762d08e9b0526586014264851115b5a5c470a7ff2f` |
| `GO_Cellular_Component_2023` | `9ee532b7e5f587aac52df3b6190047bf3ed8511473dc564ca1e8757d0928973e` |
| `KEGG_2021_Human` | `566763b3402ee1f06612cc48b57e2a0f3f92a9a9e7d1871cc2da9f940e2d609a` |
| `Reactome_2022` | `49c60ac71b89b5b1ad4095e1b4c5c04f57e5edb93991dc11f06299afe2e0ed3c` |
| `MSigDB_Hallmark_2020` | `c5d03bcbc8fb76555847d96471a4c005ba8ffaaa63ef831c43a91419ce6fbed8` |
