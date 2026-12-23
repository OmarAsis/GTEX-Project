# Data inputs

Download the GTEx v8 files below from the [Adult GTEx v8 downloads page](https://gtexportal.org/home/downloads/adult-gtex/) and place them in this directory:

- `GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_reads.gct.gz` — gene-level read counts.
- `GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt` — sample attributes used to select skeletal-muscle RNA-seq samples.
- `GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt` — donor phenotype data used to align donor sex and death classification.

The v8 gene-count file is large. Raw data and generated intermediate matrices are excluded from Git. The scripts expect these exact file names; see [REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md) for setup and the complete rebuild command.
