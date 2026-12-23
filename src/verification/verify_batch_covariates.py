"""Cross-check exported results by alternative calculations from project inputs."""
import json
import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn.metrics import adjusted_rand_score

from analysis.batch_common import BATCH, DATE, OUT, design, load
from shared.paths import PROCESSED


def check_scores(raw, members, meta, ann):
    table = pd.read_csv(OUT/'sample_scores.csv',index_col=0)
    assert table.index.equals(raw.columns)
    assoc = pd.read_csv(OUT/'associations.csv').dropna(subset=['q'])
    assert len(assoc)==4
    for r in assoc.itertuples():
        names = ['CLPS','CELA3A','PNLIP','PRSS1'] if r.module=='M015' else ['KRT4','KRT13']
        y = zscore(raw.loc[members.symbol.isin(names)].to_numpy(),axis=1,ddof=1).mean(0)
        np.testing.assert_allclose(y,table[r.module],atol=1e-12)
        d = meta.dropna(subset=[BATCH,DATE]).copy()
        y = table.loc[d.index,r.module].to_numpy()
        exposure = d[r.field].isin(set(ann.loc[ann.SMTS==r.tissue,r.field].dropna()))
        assert exposure.sum()==r.n_yes and (~exposure).sum()==r.n_no
        assert np.isclose(y[exposure].mean(),r.mean_yes) and np.isclose(y[~exposure].mean(),r.mean_no)
        # Partial regression with unscaled controls and a separate cluster score calculation.
        factors = pd.get_dummies(d.assign(year=d[DATE].dt.year)[['DTHHRDY','AGE','SMCENTER','year']]
                                 .astype('string').fillna('missing'),drop_first=True,dtype=float)
        x = np.column_stack([np.ones(len(d)),factors,d[['SMNTRNRT','SMEXNCRT','SEX','SMRIN','SMTSISCH']]])
        q = np.linalg.qr(x)[0]
        e = exposure.to_numpy(float)
        e -= q @ (q.T @ e)
        beta = e@y/(e@e)
        resid = y-q@(q.T@y)-e*beta
        sums = pd.Series(e*resid,index=d.index).groupby(d[DATE]).sum()
        n,g = len(d),len(sums)
        se = np.linalg.norm(sums)/(e@e)*np.sqrt(g/(g-1)*(n-1)/(n-x.shape[1]-1))
        np.testing.assert_allclose([beta,se],[r.beta,r.se],rtol=1e-8)


def check_network(raw, locked, members, meta):
    s = json.loads((OUT/'network.json').read_text())
    m = pd.read_csv(OUT/'membership.csv',index_col=0)
    assert m.original.equals(members.module_id)
    assert np.isclose(s['ari'],adjusted_rand_score(m.original,m.expanded))
    for key in ['M012','M015']:
        label = m.loc[m.original==key,'expanded'].unique()
        assert len(label)==1 and (m.expanded==label[0]).equals(m.original==key)
    union = pd.read_csv(OUT/'edge_union.csv.gz').set_index(['gene_1','gene_2'])
    assert np.isclose(s['jaccard'],len(union.dropna())/len(union))
    # Remove only the new effects after projecting them off the original controls.
    q = np.linalg.qr(design(meta,False))[0]
    extra = design(meta).drop(columns=design(meta,False).columns).to_numpy()
    u = np.linalg.qr(extra-q@(q.T@extra))[0]
    y = locked.to_numpy().T
    z = zscore(y-u@(u.T@y),axis=0)
    r = z.T@z/len(meta)
    i,j = np.nonzero(np.triu(abs(r)>=.65,1))
    edges = union.expanded_r.dropna()
    assert len(i)==len(edges)==s['expanded_edges']
    np.testing.assert_allclose(edges.loc[list(zip(raw.index[i],raw.index[j]))],r[i,j],atol=1e-10)
    go = pd.read_parquet(OUT/'go_bp_tests.parquet')
    saved = pd.read_parquet(PROCESSED/'enrichment/module_enrichment_all_tests.parquet')
    ref = saved.query('library=="GO_BP"').set_index(['module_id','term']).sort_index()
    calc = go.query('model=="original"').set_index(['module','term']).sort_index()
    assert list(ref.index)==list(calc.index) and (ref.overlap.to_numpy()==calc.overlap.to_numpy()).all()
    np.testing.assert_allclose(ref.p_value,calc.p,rtol=1e-9)
    print('Verified primary scores and cluster estimates, expanded edges, ARI, flagged memberships,',
          len(ref),'original GO BP tests and',len(go),'total GO BP tests.')


if __name__=='__main__':
    raw, locked, members, meta, ann = load()
    check_scores(raw,members,meta,ann)
    check_network(raw,locked,members,meta)
