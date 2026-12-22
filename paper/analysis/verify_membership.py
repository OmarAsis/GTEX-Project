"""Count exact recoveries directly from the 200 Pearson partitions."""
from pathlib import Path
import pandas as pd

paper = Path(__file__).resolve().parents[1]
d = paper.parent / 'src/processed'
members = pd.read_parquet(d/'module_membership_louvain_res1.0.parquet').set_index('gene_id').module_id
half = pd.read_parquet(d/'stability/gene_module_assignments_repeats.parquet')
pres = pd.read_parquet(d/'stability/module_preservation_repeats.parquet')
assert len(members)==5000 and members.index.is_unique
ref = {label:frozenset(g.index) for label,g in members.groupby(members) if label!='M0'}
assert len(ref)==21 and len(ref['M015'])==15
assert half.groupby('repeat').split.nunique().eq(2).all() and half.repeat.nunique()==100
rows=[]
for (repeat,split),part in half.groupby(['repeat','split']):
    assert len(part)==5000 and set(part.gene_id)==set(members.index)
    seen={frozenset(x.gene_id) for key,x in part.groupby('module_id') if key!='M0'}
    rows.extend((repeat,split,k,v in seen) for k,v in ref.items())
checks=pd.DataFrame(rows,columns=['repeat','split','full_module_id','exact'])
paired=checks.merge(pres,on=['repeat','split','full_module_id'],validate='1:1')
assert len(paired)==4200 and paired.exact.eq(paired.jaccard.eq(1)).all()
stats=checks.groupby('full_module_id').exact.agg(exact_matches='sum',networks='size')
stats.insert(0,'genes',[len(ref[m]) for m in stats.index])
assert stats.loc['M015','exact_matches']==200 and stats.loc['M012','exact_matches']==22
(paper/'supplement').mkdir(exist_ok=True)
stats.to_csv(paper/'supplement/exact_membership.csv')
print(stats)
