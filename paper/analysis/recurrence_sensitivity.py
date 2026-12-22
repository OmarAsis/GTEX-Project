"""Reproduce the manuscript's Pearson exclusion analysis and check sample diagnostics."""
from pathlib import Path
from sklearn.decomposition import PCA
import numpy as np
import pandas as pd

paper = Path(__file__).resolve().parents[1]
data = paper.parent / "src/processed"
members = pd.read_parquet(data / "module_membership_louvain_res1.0.parquet")
excluded = members.loc[members.module_id.isin(["M012", "M015"]), "gene_id"]
edges = pd.read_parquet(data / "stability/edge_appearance_frequency.parquet")
edges = edges.loc[edges.in_full_data_network].copy()
assert excluded.nunique() == 37 and len(edges) == 23751
assert set(edges.gene_1).union(edges.gene_2) <= set(members.gene_id)
assert np.allclose(edges.appearance_frequency, edges.appearances_in_half_networks / 200)
edges["group"] = pd.qcut(edges.abs_r_full_data.rank(method="first"), 5, labels=list("12345"))
keep = ~(edges.gene_1.isin(excluded) | edges.gene_2.isin(excluded))
rows = []
for name, frame in [("original", edges), ("excluding_M012_M015", edges[keep])]:
    for group, part in [("all",frame), *frame.groupby("group",observed=True)]:
        f = part.appearance_frequency
        rows.append([name,group,len(f),f.mean(),f.median()])
out = pd.DataFrame(rows, columns=["network","original_quintile","edges","mean","median"])
assert out.iloc[1:6]["median"].tolist() == [.6,.815,.96,1,1]
print(out)
(paper / "supplement").mkdir(exist_ok=True)
out.to_csv(paper/"supplement/recurrence_sensitivity.csv",index=False)

meta = pd.read_parquet(data/"muscle_metadata.parquet")
qc = []
for matrix in ["muscle_logcpm_filtered","muscle_logcpm_corrected_top5000"]:
    expr = pd.read_parquet(data/(matrix+".parquet"))
    x = expr.to_numpy(dtype=float)
    corr = np.corrcoef(x.T)
    print(matrix, (corr.sum(axis=1).min()-1)/(len(corr)-1), np.median(corr[np.triu_indices(len(corr),1)]))
    scores = PCA(n_components=10, svd_solver="randomized", random_state=42).fit_transform(x.T)[:,:3]
    scores /= np.linalg.norm(scores,axis=0)
    for field in ["SMCENTER","SMGEBTCHT","SMNABTCHT"]:
        groups = meta.loc[expr.columns,field]
        design = pd.get_dummies(groups,dummy_na=groups.isna().any(),dtype=float).to_numpy()
        n,k = design.shape
        residual = scores - design @ np.linalg.lstsq(design,scores,rcond=None)[0]
        adj = 1 - (residual**2).sum(axis=0)*(n-1)/(n-k)
        qc.append([matrix,field,n,k,*adj])
check = pd.DataFrame(qc, columns=["matrix","field","samples","levels","PC1_adj_R2","PC2_adj_R2","PC3_adj_R2"])
print(check.to_string(index=False))
check.to_csv(paper/"analysis/sample_qc_check.csv",index=False)
