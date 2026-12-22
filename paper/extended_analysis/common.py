"""Read-only access to locked data. All paths are relative to this file."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROCESSED = ROOT / 'src/processed'
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
BATCH, DATE = 'SMGEBTCH', 'SMGEBTCHD'
BASE = ['SMNTRNRT', 'SMEXNCRT', 'SEX']
EXTRA = ['SMRIN', 'SMTSISCH']


def load():
    locked = pd.read_parquet(PROCESSED / 'muscle_logcpm_corrected_top5000.parquet')
    raw = pd.read_parquet(PROCESSED / 'muscle_logcpm_filtered.parquet').loc[locked.index]
    members = pd.read_parquet(PROCESSED / 'module_membership_louvain_res1.0.parquet').set_index('gene_id')
    assert locked.shape == (5000, 803) and raw.columns.equals(locked.columns)
    assert members.index.equals(locked.index) and members.symbol.nunique() == 5000
    prefix = ROOT / 'data/GTEx_Analysis_v8_Annotations'
    ann = pd.read_csv(f'{prefix}_SampleAttributesDS.txt', sep='\t', index_col='SAMPID',
                      usecols=['SAMPID','SMTS','SMTSD','SMAFRZE','SMCENTER',BATCH,DATE]+BASE[:2]+EXTRA)
    ann = ann.loc[ann.SMAFRZE == 'RNASEQ'].copy()
    ann[DATE] = pd.to_datetime(ann[DATE], format='%m/%d/%Y')
    assert ann.index.is_unique and set(ann.index[ann.SMTSD == 'Muscle - Skeletal']) == set(raw.columns)
    meta = ann.loc[raw.columns].copy()
    donor = meta.index.str.extract(r'^(GTEX-[^-]+)', expand=False)
    assert donor.nunique() == len(meta)
    subjects = pd.read_csv(f'{prefix}_SubjectPhenotypesDS.txt', sep='\t', index_col='SUBJID')
    meta = meta.join(subjects, on=donor, validate='one_to_one')
    assert meta.SEX.isin([1,2]).all()
    meta['SEX'] = (meta.SEX == 1).astype(float)
    assert not meta[BASE+EXTRA+['AGE']].isna().any().any()
    return raw, locked, members, meta, ann


def design(meta, expanded=True):
    numeric = BASE + (EXTRA if expanded else [])
    categories = ['DTHHRDY'] + (['AGE'] if expanded else [])
    factors = pd.get_dummies(meta[categories].astype('string').fillna('Missing'),
                             drop_first=True, dtype=float)
    x = pd.concat([meta[numeric], factors], axis=1)
    x = (x-x.mean())/x.std()
    x.insert(0, 'intercept', 1.)
    assert np.linalg.matrix_rank(x) == x.shape[1]
    return x
