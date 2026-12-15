#!/usr/bin/env python3
"""Pool the five OOF folds per repeat, then report mean and SD across repeats."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from data import sha,table

KEYS=['Trait','Auxiliary','Model','Window']
METRICS=['PCC','RMSE','MAE']


def metrics(y,p):
    return dict(PCC=float(np.corrcoef(y,p)[0,1]) if np.std(y)>0 and np.std(p)>0 else np.nan,
                RMSE=float(np.sqrt(np.mean((p-y)**2))),MAE=float(np.mean(np.abs(p-y))))


def evaluate(manifest,phenotypes,folds,out):
    manifest_path=Path(manifest).resolve()
    manifest=pd.read_csv(manifest_path,sep='\t',keep_default_na=False)
    ph=pd.read_csv(phenotypes,sep='\t',dtype={'IID':str}).set_index('IID')
    fs=pd.read_csv(folds,sep='\t',dtype={'IID':str,'Trait':str})
    if not ph.index.is_unique: raise ValueError('Duplicate phenotype IID')
    if manifest.duplicated(KEYS+['Rep','Fold']).any(): raise ValueError('Duplicate model/fold record')
    detail=[]; repeats=[]
    for keys,g in manifest.groupby(KEYS,dropna=False,sort=False):
        info=dict(zip(KEYS,keys)); trait=info['Trait']; reference_population=None
        if set(g.Rep)!=set(range(1,6)): raise ValueError('Expected five complete repeats')
        for rep,r in g.groupby('Rep'):
            if len(r)!=5 or set(r.Fold)!=set(range(1,6)): raise ValueError('Expected five folds per repeat')
            pools=[]
            for row in r.sort_values('Fold').itertuples(index=False):
                path=Path(row.File)
                if not path.is_absolute(): path=manifest_path.parent/path
                if sha(path)!=row.SHA256: raise ValueError('Frozen prediction hash mismatch: '+str(path))
                p=pd.read_csv(path,sep='\t',dtype={'IID':str})
                expected=fs.loc[(fs.Trait==trait)&(fs.Rep==rep)&(fs.Fold==row.Fold),'IID']
                if not p.IID.is_unique or not expected.is_unique or set(p.IID)!=set(expected): raise ValueError('OOF fold IID mismatch')
                p['observed']=ph.loc[p.IID,trait].to_numpy(float)
                if not np.isfinite(p[['observed','prediction']].to_numpy()).all(): raise ValueError('Invalid evaluation values')
                detail.append(dict(**info,Rep=int(rep),Fold=int(row.Fold),N=len(p),**metrics(p.observed.to_numpy(),p.prediction.to_numpy())))
                pools.append(p)
            pool=pd.concat(pools,ignore_index=True)
            if not pool.IID.is_unique: raise ValueError('Repeated OOF individual within a repeat')
            population=set(pool.IID)
            if reference_population is None: reference_population=population
            elif population!=reference_population: raise ValueError('Population differs between repeats')
            repeats.append(dict(**info,Rep=int(rep),N=len(pool),**metrics(pool.observed.to_numpy(),pool.prediction.to_numpy())))
    rr=pd.DataFrame(repeats); summary=[]
    for keys,g in rr.groupby(KEYS,dropna=False,sort=False):
        row=dict(zip(KEYS,keys)); row['N']=int(g.N.iloc[0])
        for metric in METRICS:
            row[metric+'_MEAN']=float(g[metric].mean()); row[metric+'_SD']=float(g[metric].std(ddof=1))
        summary.append(row)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    table(pd.DataFrame(detail),out/'FOLD_METRICS.tsv'); table(rr,out/'REPEAT5_METRICS.tsv')
    table(pd.DataFrame(summary),out/'MODEL_SUMMARY_REPEAT5.tsv')
    return rr,pd.DataFrame(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    inp=p.add_mutually_exclusive_group(required=True)
    inp.add_argument('--manifest'); inp.add_argument('--root',help='One target/direction output directory containing 25 fold manifests')
    p.add_argument('--phenotypes',required=True)
    p.add_argument('--folds',required=True); p.add_argument('--out',required=True)
    a=p.parse_args()
    if a.root:
        files=sorted(Path(a.root).glob('rep*/fold*/PREDICTION_MANIFEST.tsv'))
        if len(files)!=25: p.error('Expected 25 completed fold manifests')
        combined=pd.concat([pd.read_csv(f,sep='\t',keep_default_na=False) for f in files],ignore_index=True)
        Path(a.out).mkdir(parents=True,exist_ok=True)
        a.manifest=Path(a.out)/'PREDICTION_MANIFEST.tsv'; table(combined,a.manifest)
    evaluate(a.manifest,a.phenotypes,a.folds,a.out)
