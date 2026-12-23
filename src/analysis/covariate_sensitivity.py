"""Full-sample fixed-gene sensitivity analysis. Use --check for a 100-gene pilot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, false_discovery_control
from sklearn.metrics import adjusted_rand_score

from analysis.batch_common import BASE, EXTRA, OUT, design, load
from shared.paths import PROCESSED


def adjust(raw, design_matrix):
    y = raw.to_numpy().T
    x = design_matrix.to_numpy()
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    assert np.max(np.abs(x.T @ residual)) < 1e-7
    return (residual + y.mean(0)).T


def network(values, genes, prefix):
    r = np.corrcoef(values)
    assert np.isfinite(r).all()
    i, j = np.where(np.triu(np.abs(r) >= .65, k=1))
    edges = pd.DataFrame(dict(gene_1=genes[i], gene_2=genes[j], r=r[i,j]))
    graph = nx.Graph()
    graph.add_nodes_from(genes)
    graph.add_weighted_edges_from(edges[edges.r >= .65].itertuples(index=False, name=None))
    groups = nx.community.louvain_communities(graph, weight='weight', resolution=1., seed=42)
    groups = sorted(groups, key=lambda g: (-len(g), min(g)))
    labels = {g: f'{prefix}{k:03d}' if len(group)>=10 else 'M0'
              for k, group in enumerate(groups, 1) for g in group}
    return edges.set_index(['gene_1','gene_2']).r, pd.Series(labels).loc[genes]


def top(edges, k):
    assert len(edges) > k
    ranked = edges.abs().sort_values(ascending=False, kind='stable')
    assert ranked.iloc[k-1] > ranked.iloc[k]
    return set(ranked.index[:k])


def enrich(m):
    info = json.loads((PROCESSED/'enrichment/enrichment_analysis.json').read_text())['libraries']['GO_BP']
    directory = Path(os.environ.get('GMT_DIR', Path.home()/'.cache/gseapy'))
    path = directory / ('Enrichr.' + info['library_name'] + '.gmt')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['source_file_sha256']
    terms = {}
    set_symbols = set(m.symbol)
    for line in path.read_text().splitlines():
        term, _, *genes = line.split('\t')
        selected = set(genes).intersection(set_symbols)
        if 5 <= len(selected) <= 500:
            terms[term] = selected
    assert len(terms) == info['terms_tested_per_module']
    rows = []
    for model in ['original','expanded']:
        for label, frame in m[m[model]!='M0'].groupby(model):
            group = set(frame.symbol)
            for term, genes in terms.items():
                hits = group & genes
                rows.append((model,label,len(group),term,len(genes),len(hits),';'.join(sorted(hits))))
    tests = pd.DataFrame(rows, columns=['model','module','size','term','term_size','overlap','genes'])
    tests['p'] = hypergeom.sf(tests.overlap-1,len(m),tests.term_size,tests['size'])
    tests['q'] = false_discovery_control(tests.p)
    tests.to_parquet(OUT/'go_bp_tests.parquet',index=False)
    hits = tests.query('q < .05 and overlap >= 3').sort_values(['q','term'])
    return hits.drop_duplicates('module').set_index('module')


def main(pilot):
    raw, locked, members, meta, _ = load()
    if pilot:
        raw, locked = raw.iloc[:100], locked.iloc[:100]
    x0, x1 = design(meta, False), design(meta)
    y0, y1 = adjust(raw,x0), adjust(raw,x1)
    error = np.abs(y0-locked.to_numpy()).max()
    assert error < 1e-9, error
    old, a = network(y0,raw.index,'M')
    new, b = network(y1,raw.index,'E')
    if pilot:
        print('100 genes, max original expression error', error, 'edge counts', len(old),len(new))
        return
    saved = pd.read_parquet(PROCESSED/'network_edges_pearson_abs0.65.parquet').set_index(['gene_1','gene_2']).r
    assert old.index.equals(saved.index) and np.allclose(old,saved,atol=1e-10,rtol=0)
    assert (a == members.module_id).all()
    m = pd.DataFrame(dict(symbol=members.symbol,original=a,expanded=b))
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT/'membership.csv',index_label='gene_id')
    edges = pd.concat([old.rename('original_r'),new.rename('expanded_r')],axis=1)
    edges.to_csv(OUT/'edge_union.csv.gz',compression={'method':'gzip','mtime':0})
    common = edges.dropna()
    both = (a!='M0') & (b!='M0')
    stats = dict(samples=len(meta),genes=len(m),max_original_error=float(error),
                 missing=meta[BASE+['DTHHRDY','AGE']+EXTRA].isna().sum().to_dict(),
                 original_design=list(x0),expanded_design=list(x1),
                 original_edges=len(old),expanded_edges=len(new),shared=len(common),
                 original_only=len(old)-len(common),expanded_only=len(new)-len(common),
                 original_negative=int((old<0).sum()),expanded_negative=int((new<0).sum()),
                 jaccard=len(common)/len(edges),ari=adjusted_rand_score(a,b),
                 assigned_both=int(both.sum()),ari_both=adjusted_rand_score(a[both],b[both]))
    for k in [100,1000,5000,10000]:
        stats[f'top_{k}_shared'] = len(top(old,k) & top(new,k))
    go = enrich(m)
    rows = []
    for model,other in [('original','expanded'),('expanded','original')]:
        groups = {key:set(df.index) for key,df in m.groupby(other) if key!='M0'}
        for label,frame in m[m[model]!='M0'].groupby(model):
            genes = set(frame.index)
            scores = {key:len(genes & g)/len(genes | g) for key,g in groups.items()}
            match = max(scores,key=scores.get)
            rows.append((model,label,len(genes),match,len(groups[match]),len(genes & groups[match]),
                         scores[match],int((frame[other]=='M0').sum())))
        stats[model+'_modules'] = int(m[model].nunique()-1)
        stats[model+'_assigned'] = int((m[model]!='M0').sum())
        stats[model+'_go_hits'] = int((go.model==model).sum())
    matches = pd.DataFrame(rows,columns=['model','module','size','best','best_size','shared','jaccard','to_M0'])
    matches = matches.join(go[['term','q','overlap']],on='module')
    matches.to_csv(OUT/'module_matches.csv',index=False)
    (OUT/'network.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
    print(matches.to_string(index=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    main(parser.parse_args().check)
