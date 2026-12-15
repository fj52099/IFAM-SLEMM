#!/usr/bin/env python3
"""Run one frozen target fold. Use --all to run the 25 folds sequentially."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))


def load_config(path):
    path=Path(path).resolve(); c=json.loads(path.read_text(encoding='utf-8-sig'))
    def resolve(value):
        p=Path(value).expanduser()
        return str((path.parent/p).resolve()) if not p.is_absolute() else str(p)
    for key in ['bfile','phenotypes','folds','output']: c[key]=resolve(c[key])
    c['annotations']={k:resolve(v) for k,v in c['annotations'].items()}
    c['software']={k:resolve(v) for k,v in c['software'].items()}
    c['gwas_results']={k:resolve(v) for k,v in c.get('gwas_results',{}).items()}
    return c


def run(c,rep,fold):
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from data import prepare,normalize,record,sha,table
    from ifam_math import decode
    from single import gwas,window_fit,ifam_fit
    from kernels import build_kernels
    from bivariate import fit,predict
    target=c['target']; auxiliary=c.get('auxiliary'); windows=c.get('windows',[500,1000])
    output=Path(c['output']); tag=Path(f'rep{rep:02d}')/f'fold{fold:02d}'
    out=output/(target if not auxiliary else target+'__'+auxiliary)/tag
    out.mkdir(parents=True,exist_ok=True)
    ph=pd.read_csv(c['phenotypes'],sep='\t',dtype={'IID':str})
    fs=pd.read_csv(c['folds'],sep='\t',dtype={'IID':str,'Trait':str})
    if not ph.IID.is_unique: raise ValueError('Phenotype IIDs must be unique')
    fam=[r.split()[1] for r in Path(c['bfile']+'.fam').read_text().splitlines()]
    if len(set(fam))!=len(fam): raise ValueError('Genotype IIDs must be unique')
    ph=ph.set_index('IID').reindex(fam)
    eligible=ph.index[np.isfinite(pd.to_numeric(ph[target],errors='coerce'))]
    assignment=fs.loc[(fs.Trait==target)&(fs.Rep==rep)]
    if not assignment.IID.is_unique or set(assignment.IID)!=set(eligible) or set(assignment.Fold)!=set(range(1,6)):
        raise ValueError('Each repeat must assign every eligible target individual once to five folds')
    test=assignment.loc[assignment.Fold==fold,'IID'].tolist()
    if not test: raise ValueError('Empty validation fold')
    train=[i for i in eligible if i not in set(test)]
    traits=[target] if not auxiliary else [target,auxiliary]
    if len(set(traits))!=len(traits): raise ValueError('Two distinct traits are required')
    contract=dict(config=c,rep=rep,fold=fold,phenotypes_sha256=sha(c['phenotypes']),folds_sha256=sha(c['folds']),
                  bim_sha256=sha(c['bfile']+'.bim'),fam_sha256=sha(c['bfile']+'.fam'),
                  bed_size=Path(c['bfile']+'.bed').stat().st_size,bed_mtime_ns=Path(c['bfile']+'.bed').stat().st_mtime_ns,
                  annotation_sha256={t:sha(c['annotations'][t]) for t in traits},
                  software_sha256={k:sha(v) for k,v in c['software'].items()})
    signature=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    stamp=out/'INPUT.json'
    if stamp.exists() and json.loads(stamp.read_text())['signature']!=signature:
        raise ValueError('Inputs/configuration changed; use a new output directory')
    record(stamp,dict(signature=signature,**contract))
    started=time.monotonic(); prepared={}; weights={}
    for trait in traits:
        aux=trait!=target
        ids=([i for i in fam if i not in set(test) and np.isfinite(pd.to_numeric(ph.loc[i,trait],errors='coerce'))]
             if aux else train)
        folder=out/trait; data=folder/'data'; folder.mkdir(exist_ok=True)
        tr=pd.DataFrame({'IID':ids,'phenotype':ph.loc[ids,trait].to_numpy(float)})
        markers,means,order,ordered_test,y=prepare(c['bfile'],tr,test,data)
        prepared[trait]=(data,markers,means,order,ordered_test,y)
        selected=None
        if c.get('include_gwas',True):
            existing=c.get('gwas_results',{}).get(trait)
            # A supplied association file must correspond to THIS training set.
            # For auxiliary training sets, use {target}/{auxiliary}/{rep}/{fold} if needed.
            if existing: existing=existing.format(target=target,auxiliary=auxiliary or '',rep=rep,fold=fold)
            selected=gwas(c['bfile'],order,y,markers[1].to_numpy(),folder/'GWAS',c['software'],c['threads'],existing)
        for w in windows:
            print(trait,'W'+str(w),'SLEMM',flush=True)
            win=folder/f'W{w}'/'SLEMM'
            s=window_fit(data,win,w,c['software'],markers,means,ordered_test,c['threads'])
            print(trait,'W'+str(w),'IFAM',flush=True)
            q=ifam_fit(data,folder/f'W{w}'/'IFAM_SLEMM',win,w,c['software'],c['annotations'][trait],
                       selected,markers,means,order,ordered_test,y,c['threads'],auxiliary=aux)
            weights[trait,w]={'SLEMM':s,'IFAM_SLEMM':q}
    if auxiliary:
        d1,bim1,mu1,order1,test,y1=prepared[target]
        d2,bim2,mu2,order2,test2,y2=prepared[auxiliary]
        if not bim1.equals(bim2) or test!=test2: raise ValueError('Trait marker/test alignment differs')
        _,_,D1=decode(d1/'train'); _,_,D2=decode(d2/'train'); _,_,Dt=decode(d1/'test')
        D1-=mu1; D2-=mu2; Dt-=mu1
        h1,h2=mu1*(2-mu1)/2,mu2*(2-mu2)/2
        ym1,ys1,ym2,ys2=y1.mean(),y1.std(ddof=1),y2.mean(),y2.std(ddof=1)
        y1,y2=(y1-ym1)/ys1,(y2-ym2)/ys2
        ix2={iid:i for i,iid in enumerate(order2)}
        rows=[i for i,iid in enumerate(order1) if iid in ix2]; cols=[ix2[order1[i]] for i in rows]
        E=sparse.coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(order1),len(order2)))
        for w in windows:
            for model in ['SLEMM','IFAM_SLEMM']:
                dest=out/'bivariate'/f'W{w}'/model; dest.mkdir(parents=True,exist_ok=True)
                if (dest/'COMPLETE.json').exists(): continue
                print('BIVARIATE',w,model,flush=True); before=time.monotonic()
                kernels=build_kernels(D1,D2,Dt,h1,h2,normalize(weights[target,w][model]),normalize(weights[auxiliary,w][model]))
                with (dest/'REML_EVALUATIONS.jsonl').open('w') as log:
                    def progress(row): log.write(json.dumps(row)+'\n'); log.flush()
                    result=fit(y1,y2,*kernels[:3],E,progress=progress)
                record(dest/'FIT_STATUS.json',result['status'])
                record(dest/'COVARIANCES.json',dict(standardized=result['covariances'],train_mean=[ym1,ym2],train_sd=[ys1,ys2]))
                if not result['status']['success']: raise RuntimeError('Bivariate optimizer failed; see '+str(dest))
                prediction=ym1+ys1*predict(result,*kernels[3:])
                table(pd.DataFrame({'IID':test,'prediction':prediction}),dest/'predictions.tsv')
                np.savez_compressed(dest/'FIT_ARRAYS.npz',alpha1=result['alpha1'],alpha2=result['alpha2'],beta=result['beta'],theta=result['theta'])
                record(dest/'COMPLETE.json',dict(seconds=time.monotonic()-before,prediction_sha256=sha(dest/'predictions.tsv')))
    manifest=[]
    for w in windows:
        for model in ['SLEMM','IFAM_SLEMM']:
            p=out/target/f'W{w}'/model/'predictions.tsv'
            manifest.append(dict(Trait=target,Auxiliary='',Model='ST_'+model,Window=w,Rep=rep,Fold=fold,File=str(p.resolve()),SHA256=sha(p)))
            if auxiliary:
                p=out/'bivariate'/f'W{w}'/model/'predictions.tsv'
                manifest.append(dict(Trait=target,Auxiliary=auxiliary,Model='MT_'+model,Window=w,Rep=rep,Fold=fold,File=str(p.resolve()),SHA256=sha(p)))
    table(pd.DataFrame(manifest),out/'PREDICTION_MANIFEST.tsv')
    record(out/'COMPLETE.json',dict(seconds=time.monotonic()-started,rep=rep,fold=fold))
    print('DONE',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config'); p.add_argument('--rep',type=int,choices=range(1,6)); p.add_argument('--fold',type=int,choices=range(1,6))
    p.add_argument('--all',action='store_true')
    args=p.parse_args(); config=load_config(args.config); config.setdefault('threads',8)
    if config['threads']<1: p.error('threads must be positive')
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[key]=str(config['threads'])
    os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
    if args.all:
        for r in range(1,6):
            for f in range(1,6): run(config,r,f)
    elif args.rep and args.fold: run(config,args.rep,args.fold)
    else: p.error('Provide --rep and --fold, or --all')
