"""Associations with recorded batch metadata, using muscle as the outcome tissue."""
import json
import numpy as np
import pandas as pd
from scipy.stats import t, false_discovery_control

from analysis.batch_common import BATCH, DATE, OUT, design, load

PANELS = {'M015':['PRSS1','CLPS','PNLIP','CELA3A'], 'M012':['KRT4','KRT13']}
SOURCES = [('Pancreas','M015'),('Esophagus','M012'),('Esophagus - Mucosa','M012')]


def fit(y, exposed, z, date):
    """OLS, date-clustered sandwich with CR1 correction and G-1 reference df."""
    x = np.column_stack([exposed,z]).astype(float)
    n,k = x.shape
    assert np.linalg.matrix_rank(x)==k
    projection = np.linalg.pinv(x)
    beta = projection @ y
    residual = y - x @ beta
    ids, days = pd.factorize(date)
    g = len(days)
    assert ids.min() >= 0
    influence = np.bincount(ids, weights=projection[0]*residual)
    se = np.sqrt(influence @ influence * g/(g-1)*(n-1)/(n-k))
    delta = t.ppf(.975,g-1)*se
    return dict(beta=beta[0],se=se,low=beta[0]-delta,high=beta[0]+delta,
                p=2*t.sf(abs(beta[0]/se),g-1),dates=g,rank=k)


def summarize(y, key):
    # One-way categorical models, descriptive only.
    means = y.groupby(key).transform('mean')
    n, k = len(y), key.nunique()
    r2 = 1-((y-means)**2).sum()/((y-y.mean())**2).sum()
    return dict(field=key.name,n=n,groups=k,r2=r2,adjusted_r2=1-(1-r2)*(n-1)/(n-k))


def main():
    raw, _, members, meta, ann = load()
    sample = meta[[BATCH,DATE]].copy()
    genes = []
    for module,panel in PANELS.items():
        ids = members[members.module_id==module].reset_index().set_index('symbol').loc[panel,'gene_id']
        expr = raw.loc[ids].T.set_axis(panel,axis=1)
        sample[panel] = expr
        sample[module] = ((expr-expr.mean())/expr.std()).mean(axis=1)
        for gene in panel:
            genes.append(dict(module=module,gene=gene,gene_id=ids[gene],nonzero=int((expr[gene]>0).sum()),
                              mean=expr[gene].mean(),sd=expr[gene].std(),median=expr[gene].median(),
                              score_correlation=expr[gene].corr(sample[module])))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(genes).to_csv(OUT/'markers.csv',index=False)
    d = meta.dropna(subset=[BATCH,DATE]).copy()
    assert d.groupby(BATCH)[DATE].nunique().max()==1
    d['year'] = d[DATE].dt.year.astype(str)
    z = pd.concat([design(d),pd.get_dummies(d[['SMCENTER','year']].fillna('Missing'),
                                             drop_first=True,dtype=float)],axis=1)
    groups = []
    audit = {'sample_n':len(meta),'complete_n':len(d),'missing':meta[[BATCH,DATE,'SMCENTER']].isna().sum().to_dict(),
             'batches':d[BATCH].nunique(),'dates':d[DATE].nunique(),
             'multiple_batch_dates':int((d.groupby(DATE)[BATCH].nunique()>1).sum()),
             'rna_seq_rows':len(ann),'sources':{}}
    for field in [BATCH,DATE]:
        for module in PANELS:
            groups.append(dict(module=module,**summarize(sample.loc[d.index,module],d[field])))
    pd.DataFrame(groups).to_csv(OUT/'group_variation.csv',index=False)
    rows, sensitivity, calendar = [], [], []
    for tissue,module in SOURCES:
        src = ann[(ann.SMTS==tissue)|(ann.SMTSD==tissue)]
        audit['sources'][tissue] = dict(n=len(src),missing=src[[BATCH,DATE]].isna().sum().to_dict())
        for field in [BATCH,DATE]:
            # Drop unknown keys on each side. Missing never matches missing.
            count = d[field].map(src[field].value_counts()).fillna(0).astype(int)
            size = d[field].map(ann[field].value_counts())
            sample[tissue+'_'+field+'_n'] = count
            yes = count>0
            score = sample.loc[d.index,module]
            for year, frame in d.groupby('year'):
                exposed = yes.loc[frame.index]
                calendar.append(dict(tissue=tissue,field=field,year=year,
                                     yes=int(exposed.sum()),no=int((~exposed).sum())))
            # Influence of calendar imbalance. Refit the same model without 2012.
            keep = d.year!='2012'
            z_sub = pd.concat([design(d.loc[keep]), pd.get_dummies(d.loc[keep,['SMCENTER','year']].fillna('Missing'),drop_first=True,dtype=float)],axis=1)
            sensitivity.append(dict(tissue=tissue,field=field,check='exclude_2012',
                                    n=int(keep.sum()),n_yes=int(yes[keep].sum()),
                                    **fit(score[keep].to_numpy(),yes[keep],z_sub,d.loc[keep,DATE])))
            if field == BATCH:
                # Give each informative date equal weight, regardless of muscle sample count.
                means = score.groupby([d[DATE],yes]).mean().unstack().dropna()
                diff = means[True]-means[False]
                sensitivity.append(dict(tissue=tissue,field=field,check='within_date',
                                        dates=len(diff),beta=diff.mean()))
            extra = z.assign(log_size=np.log(size))
            for model,controls in [('crude',np.ones(len(d))),('adjusted',z),('size_adjusted',extra)]:
                result = fit(score.to_numpy(),yes,controls,d[DATE])
                rows.append(dict(module=module,tissue=tissue,field=field,model=model,
                                 n_yes=int(yes.sum()),n_no=int((~yes).sum()),
                                 groups_yes=d.loc[yes,field].nunique(),groups_no=d.loc[~yes,field].nunique(),
                                 dates_yes=d.loc[yes,DATE].nunique(),dates_no=d.loc[~yes,DATE].nunique(),
                                 mean_yes=score[yes].mean(),mean_no=score[~yes].mean(),
                                 median_yes=score[yes].median(),median_no=score[~yes].median(),
                                 **result))
    pd.DataFrame(sensitivity).to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(calendar).to_csv(OUT/'calendar.csv',index=False)
    results = pd.DataFrame(rows)
    primary = (results.model=='adjusted') & (results.tissue!='Esophagus - Mucosa')
    results.loc[primary,'q'] = false_discovery_control(results.loc[primary,'p'])
    results.to_csv(OUT/'associations.csv',index=False)
    sample.to_csv(OUT/'sample_scores.csv',index_label='SAMPID')
    (OUT/'batch_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)
    print(pd.DataFrame(groups))
    print(results.drop(columns=['dates','rank','se','module']).round(5).to_string(index=False))


if __name__=='__main__':
    main()
