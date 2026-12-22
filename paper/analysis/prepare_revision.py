"""Read project results; write manuscript supplements only inside paper/."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'paper'; BASE=ROOT/'src/processed'
(OUT/'supplement').mkdir(exist_ok=True)
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import adjusted_rand_score

membership=pd.read_parquet(BASE/'module_membership_louvain_res1.0.parquet')
summary=json.loads((BASE/'module_analysis.json').read_text())['selected_resolution']['modules']
enrich=pd.read_parquet(BASE/'method_comparison/module_enrichment_pearson_spearman.parquet')
preserve=pd.read_parquet(BASE/'stability/module_preservation_repeats.parquet')
hubs=pd.read_parquet(BASE/'stability/hub_stability_repeats.parquet')
rows=[]
for m in summary:
 mid=m['module_id']
 hits=enrich.loc[(enrich.method=='Pearson')&(enrich.module_id==mid)&(enrich.library=='GO_BP')&enrich.significant_global_both_methods.astype(bool)&(enrich.overlap>=3)].sort_values(['fdr_global_both_methods','term'])
 top=hits.iloc[0] if len(hits) else None
 p=preserve.loc[preserve.full_module_id==mid]; h=hubs.loc[hubs.full_module_id==mid]
 rows.append(dict(module=mid,genes=m['n_genes'],top_hubs='; '.join(x['symbol'] for x in m['top_hubs']),top_GO_BP=top.term if top is not None else 'No global-FDR GO BP hit',GO_BP_FDR=float(top.fdr_global_both_methods) if top is not None else None,median_full_vs_half_Jaccard=float(p.jaccard.median()),fraction_Jaccard_ge_0_5=float(p.preserved_jaccard_ge_0_5.mean()),median_hub_overlap=float(h.top_hub_overlap_fraction.median()),median_hub_Jaccard=float(h.top_hub_jaccard.median()),half_network_observations=len(p)))
modules=pd.DataFrame(rows);modules.to_csv(OUT/'supplement/all_21_modules.csv',index=False)
markers=['PRSS1','PNLIP','CLPS','CELA3A','CPA1','GP2','CTRB2','KRT4','KRT13']
screen=[]
for symbol in markers:
 found=membership.loc[membership.symbol==symbol]
 screen.append({'symbol':symbol,'selected':bool(len(found)),'module':';'.join(found.module_id),'gene_id':';'.join(found.gene_id)})
pd.DataFrame(screen).to_csv(OUT/'supplement/contamination_marker_screen.csv',index=False)
flagged=membership.loc[membership.module_id.isin(['M012','M015'])].sort_values(['module_id','symbol'])
flagged.to_csv(OUT/'supplement/flagged_module_gene_lists.csv',index=False)

# Equal total signed edge counts. Ranking by |r|, then canonical gene IDs.
k=14687; ranked={}; labels={}; edgeinfo={}
for method in ['pearson','spearman']:
 e=pd.read_parquet(BASE/f'network_edges_{method}_abs0.65.parquet')
 e=e.assign(abs_r=e.r.abs()).sort_values(['abs_r','gene_1','gene_2'],ascending=[False,True,True],kind='mergesort').head(k)
 e.to_csv(OUT/f'supplement/equal_edges_{method}_top14687.csv',index=False)
 ranked[method]=set(zip(e.gene_1,e.gene_2))
 g=nx.Graph();g.add_nodes_from(membership.gene_id.astype(str));g.add_weighted_edges_from((str(r.gene_1),str(r.gene_2),float(r.r)) for r in e.itertuples() if r.r>0)
 communities=nx.community.louvain_communities(g,weight='weight',resolution=1.0,seed=42)
 eligible=sorted([c for c in communities if len(c)>=10],key=lambda c:(-len(c),min(c)))
 mapping={gene:f'M{i:03d}' for i,c in enumerate(eligible,1) for gene in c}
 labels[method]=[mapping.get(str(gene),'M0') for gene in membership.gene_id]
 edgeinfo[method]={'edges':len(e),'positive':int((e.r>0).sum()),'negative':int((e.r<0).sum()),'minimum_abs_r':float(e.abs_r.min()),'modules':len(eligible),'assigned_genes':sum(map(len,eligible)),'modularity_positive_graph':float(nx.community.modularity(g,communities,weight='weight'))}
shared=ranked['pearson']&ranked['spearman'];union=ranked['pearson']|ranked['spearman']
matched={'scope':'Supplementary full-data comparison; fixed top 14,687 total signed edges, positive-only Louvain; not repeated split analysis or an end-to-end validation.','k':k,'tie_break':'descending absolute r then ascending gene_1 and gene_2','methods':edgeinfo,'shared_edges':len(shared),'edge_overlap_fraction':len(shared)/k,'edge_jaccard':len(shared)/len(union),'all_gene_module_ARI':float(adjusted_rand_score(labels['pearson'],labels['spearman']))}
(OUT/'analysis/equal_edge_count_comparison.json').write_text(json.dumps(matched,indent=2)+'\n')

st=json.loads((BASE/'stability/stability_experiments.json').read_text())
q=st['edge_frequency']['strength_quintiles']
report={'marker_screen':screen,'flagged_modules':{mid:flagged.loc[flagged.module_id==mid,'symbol'].tolist() for mid in ['M012','M015']},'flagged_module_stability':modules.loc[modules.module.isin(['M012','M015'])].to_dict('records'),'recurrence_quintile_medians':[x['median_frequency'] for x in q],'equal_edge_count':matched}
(OUT/'analysis/manuscript_revision_results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
