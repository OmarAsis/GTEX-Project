# References and data sources

## Dataset

1. GTEx Consortium. The GTEx Consortium atlas of genetic regulatory effects across human tissues. *Science*. 2020;369(6509):1318–1330. [doi:10.1126/science.aaz1776](https://doi.org/10.1126/science.aaz1776). [GTEx v8 download portal](https://gtexportal.org/home/downloads/adult-gtex/). The analysis uses the v8 gene-read-count GCT and v8 sample/donor annotation files listed in `REPRODUCIBILITY.md`.

## Methods and gene-set resources

2. Blondel VD, Guillaume J-L, Lambiotte R, Lefebvre E. Fast unfolding of communities in large networks. *Journal of Statistical Mechanics: Theory and Experiment*. 2008;2008(10):P10008. [doi:10.1088/1742-5468/2008/10/P10008](https://doi.org/10.1088/1742-5468/2008/10/P10008). Louvain community-detection method.
3. Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*. 1995;57(1):289–300. [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
4. Fang Z, Liu X, Peltz G. GSEApy: a comprehensive package for performing gene set enrichment analysis in Python. *Bioinformatics*. 2023;39(1):btac757. [doi:10.1093/bioinformatics/btac757](https://doi.org/10.1093/bioinformatics/btac757). The analysis uses GSEApy 1.3.1 to access Enrichr library snapshots and performs its reported hypergeometric tests and joint multiple-testing correction in project code.
5. Xie Z, Bailey A, Kuleshov MV, et al. Gene set knowledge discovery with Enrichr. *Current Protocols*. 2021;1(3):e90. [doi:10.1002/cpz1.90](https://doi.org/10.1002/cpz1.90). [Enrichr](https://maayanlab.cloud/Enrichr/).
6. The Gene Ontology Consortium. The Gene Ontology knowledgebase in 2023. *Genetics*. 2023;224(1):iyad031. [doi:10.1093/genetics/iyad031](https://doi.org/10.1093/genetics/iyad031). [GO citation policy](https://geneontology.org/docs/go-citation-policy/).
7. Kanehisa M, Furumichi M, Sato Y, Ishiguro-Watanabe M, Tanabe M. KEGG: integrating viruses and cellular organisms. *Nucleic Acids Research*. 2021;49(D1):D545–D551. [doi:10.1093/nar/gkaa970](https://doi.org/10.1093/nar/gkaa970). The used Enrichr snapshot is `KEGG_2021_Human`.
8. Gillespie M, Jassal B, Stephan R, et al. The reactome pathway knowledgebase 2022. *Nucleic Acids Research*. 2022;50(D1):D687–D692. [doi:10.1093/nar/gkab1028](https://doi.org/10.1093/nar/gkab1028). The used Enrichr snapshot is `Reactome_2022`.
9. Liberzon A, Birger C, Thorvaldsdóttir H, Ghandi M, Mesirov JP, Tamayo P. The Molecular Signatures Database (MSigDB) hallmark gene set collection. *Cell Systems*. 2015;1(6):417–425. [doi:10.1016/j.cels.2015.12.004](https://doi.org/10.1016/j.cels.2015.12.004). The used Enrichr snapshot is `MSigDB_Hallmark_2020`.

## Frozen library snapshots

The exact library names, file sizes, and SHA-256 checksums used in the locked analysis are recorded under `primary_results.enrichment_method.library_snapshots` in `src/processed/final_scientific_results.json`. The GMT files are obtained through GSEApy/Enrichr and are not redistributed in this repository. The GO, KEGG, Reactome, and MSigDB sources have their own terms of use. Consult their source pages before redistributing any gene-set data.
