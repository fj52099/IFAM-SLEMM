"""Formal SLEMM window -> IFAM AI-REML -> fixed-weight SLEMM sequence."""
from pathlib import Path
import json
import re
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
from data import command, normalize, record, sha, table
from ifam_math import decode, gram, parse_hiblup_vars
from kernels import merge_groups, prior, group_kernel


def slemm_args(executable, data, prefix, window, threads):
    return [executable,'--reml','--window_size',window,'--phenotype_file',data/'phenotype.csv',
            '--trait','phenotype','--covariate_file',data/'covariate.csv','--covariate_names','Intercept',
            '--bfile',data/'train','--seed',20261008,'--num_threads',threads,
            '--min_maf',0,'--min_hwe_pval',0,'--out',prefix]


def slemm_status(log, window=False):
    text=log.read_text()
    finished=('Window-weighted GREML completed.' if window else 'Completed Lanczos MC-REML.') in text
    warnings=[line for line in text.splitlines() if re.search(r'not converged|failed to converge|error:',line,re.I)]
    record(log.parent/'FIT_STATUS.json',dict(completed=finished,warnings=warnings,
           guard_messages=[line for line in text.splitlines() if 'CAI_GUARDED_ROOT' in line]))
    if not finished or warnings: raise RuntimeError('SLEMM did not complete normally: '+str(log))


def predict_native(executable,data,prefix,out,markers,means,test):
    effects=Path(str(prefix)+'.reml.snp.csv')
    e=pd.read_csv(effects,dtype={'SNP':str,'Allele1':str,'Allele2':str})
    if not np.array_equal(e.SNP,markers[1]): raise ValueError('Effect SNP order mismatch')
    a,b=markers[4].to_numpy(),markers[5].to_numpy(); same=e.Allele1.to_numpy()==a
    if not np.all((same&(e.Allele2==b))|((e.Allele1==b)&(e.Allele2==a))):
        raise ValueError('Effect alleles mismatch')
    offset=np.dot(e.Effect,np.where(same,means,2-means))
    intercept=float(pd.read_csv(str(prefix)+'.reml.blue.csv').blue.iloc[0])
    command([executable,'--pred','--bfile',data/'test','--snp_estimate',effects,'--out',out/'raw.csv'],out/'predict.log')
    p=pd.read_csv(out/'raw.csv',dtype={'IID':str}).set_index('IID')
    if not p.index.is_unique or set(p.index)!=set(test): raise ValueError('Prediction IID mismatch')
    values=p.loc[test,'GEBV'].to_numpy()-offset+intercept
    if not np.isfinite(values).all(): raise ValueError('Nonfinite predictions')
    path=out/'predictions.tsv'; table(pd.DataFrame({'IID':test,'prediction':values}),path)
    record(out/'PREDICTION.json',dict(sha256=sha(path),n=len(test)))


def window_fit(data,out,window,software,markers,means,test,threads):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists(): return np.load(out/'WINDOW_Q.npy')
    started=time.monotonic(); prefix=out/'model'
    args=slemm_args(software['slemm_window'],data,prefix,window,threads)
    command(args+['--iter_weighting','--snp_info_file',data/'snp_info.csv'],out/'reml.log')
    slemm_status(out/'reml.log',window=True)
    q=np.fromfile(str(prefix)+'.Q_SECONDFIT.SOLVER_Q.f32',dtype='<f4').astype(float)
    if len(q)!=len(markers): raise ValueError('Window solver SNP count mismatch')
    normalize(q)  # Validate, but retain the actual solver scale for the background.
    np.save(out/'WINDOW_Q.npy',q)
    predict_native(software['slemm_predict'],data,prefix,out,markers,means,test)
    record(out/'COMPLETE.json',dict(seconds=time.monotonic()-started,window=window))
    return q


def fit_ai(out,stage,kernels,train,data,software,threads):
    dest=out/stage; dest.mkdir(parents=True,exist_ok=True)
    if (dest/'FIT_STATUS.json').exists() and json.loads((dest/'FIT_STATUS.json').read_text())['converged']:
        _,v,ve=parse_hiblup_vars(dest/'model.vars',list(kernels)); return v,ve
    started=time.monotonic()
    with tempfile.TemporaryDirectory(dir=data) as scratch:
        prefixes=[]
        for name,K in kernels.items():
            prefix=Path(scratch)/name
            prefix.with_suffix('.id').write_text(''.join(i+'\n' for i in train))
            with prefix.with_suffix('.bin').open('wb') as f:
                for i,row in enumerate(K): np.asarray(row[:i+1],dtype='<f4').tofile(f)
            prefixes.append(str(prefix))
        command([software['hiblup'],'--single-trait','--pheno',out/'train.phe','--pheno-pos',2,
                 '--xrm',','.join(prefixes),'--vc-method','AI','--ai-maxit',100,'--threads',threads,
                 '--out',dest/'model'],dest/'stdout.log')
    converged=bool(re.search(r'\[Converged\?\]\s+Yes!',(dest/'stdout.log').read_text()))
    record(dest/'FIT_STATUS.json',dict(converged=converged,seconds=time.monotonic()-started))
    if not converged: raise RuntimeError('AI-REML did not converge: '+str(dest))
    rows,v,ve=parse_hiblup_vars(dest/'model.vars',list(kernels))
    if ve<=0 or any(not np.isfinite(x) or x<0 for x in v.values()): raise ValueError('Invalid AI variances')
    table(rows,dest/'VARIANCE_COMPONENTS.tsv'); return v,ve


def gwas(master,train,y,snp_ids,out,software,threads,existing=None):
    """Raw training BED for GEMMA; no additional default SNP filtering."""
    snp_ids=np.asarray(snp_ids,dtype=str)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'GWAS.npz').exists():
        with np.load(out/'GWAS.npz') as z:
            ix=z['IX']; selected=z['SNP']
        if not np.array_equal(selected,snp_ids[ix]): raise ValueError('Cached GWAS SNP mismatch')
        return ix
    started=time.monotonic()
    if existing:
        f=pd.read_csv(existing,sep=r'\s+',dtype={'rs':str})
    else:
        fam=pd.read_csv(str(master)+'.fam',sep=r'\s+',header=None,dtype=str)
        fam=fam.set_index(1,drop=False).loc[train]
        fam[[0,1]].to_csv(out/'keep.ids',sep='\t',header=False,index=False)
        command([software['plink'],'--bfile',master,'--keep',out/'keep.ids','--chr-set',28,'no-xy',
                 '--allow-no-sex','--keep-allele-order','--make-bed','--threads',threads,'--out',out/'train'],out/'plink.log')
        order=[r.split()[1] for r in (out/'train.fam').read_text().splitlines()]
        if order!=train: raise ValueError('GWAS TRAIN order mismatch')
        np.savetxt(out/'train.pheno',y,fmt='%.17g')
        common=[software['gemma'],'-bfile',out/'train','-p',out/'train.pheno','-miss',1,'-maf',0,'-hwe',0,'-r2',1]
        command(common+['-gk',1,'-o','kinship','-outdir',out],out/'kinship.log')
        command(common+['-k',out/'kinship.cXX.txt','-lmm',1,'-o','association','-outdir',out],out/'association.log')
        f=pd.read_csv(out/'association.assoc.txt',sep=r'\s+',dtype={'rs':str})
    if not {'rs','p_wald'}.issubset(f.columns) or not f.rs.is_unique or not set(f.rs)<=set(snp_ids):
        raise ValueError('Expected GEMMA rs/p_wald with matching SNP IDs')
    p=pd.to_numeric(f.p_wald,errors='coerce')
    selected=f.loc[np.isfinite(p)&(p>=0)&(p<.001),'rs']
    ix=np.flatnonzero(np.isin(snp_ids,selected))
    np.savez_compressed(out/'GWAS.npz',SNP=snp_ids[ix],IX=ix)
    record(out/'COMPLETE.json',dict(seconds=time.monotonic()-started,n_selected=len(ix),p_threshold=.001,expansion_bp=0))
    return ix


def ifam_fit(data,out,window_dir,window,software,annotations,gw,markers,means,train,test,y,
             threads,auxiliary=False):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists(): return np.load(out/'FINAL_PRIOR.npz')['Q']
    started=time.monotonic()
    order,_,D=decode(data/'train')
    if order!=train: raise ValueError('IFAM training order mismatch')
    D-=means; h=means*(2-means)/2
    with np.load(annotations,allow_pickle=False) as z:
        snps=z['SNP']; features=z['FEATURES'].tolist(); A=z['M']
    if not np.array_equal(snps,markers[1]) or A.shape!=(len(markers),len(features)) or not np.isin(A,[0,1]).all():
        raise ValueError('Annotation SNP order, shape or binary coding mismatch')
    if len(features)!=len(set(features)) or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',x) or x=='BG' for x in features):
        raise ValueError('Annotation names must be unique safe component identifiers')
    sets={} if gw is None else {'GWAS_P1E3':gw}
    sets.update({name:np.flatnonzero(A[:,j]) for j,name in enumerate(features)})
    if auxiliary:
        distinct={}; aliases={}
        for name,ix in sets.items():
            if not len(ix): aliases[name]='EMPTY'; continue
            alias=next((k for k,old in distinct.items() if np.array_equal(old,ix)),None)
            aliases[name]=alias or name
            if alias is None: distinct[name]=ix
        sets=distinct; record(out/'KERNEL_ALIAS_MAP.json',aliases)
    kernels={name:group_kernel(D,h,ix) for name,ix in sets.items() if len(ix)}
    table(pd.DataFrame({'ID':train,'phenotype':y.astype('f4').astype(float)}),out/'train.phe')
    s=np.load(window_dir/'WINDOW_Q.npy'); bg=gram(D,s/h)/len(s)
    initial,ei=fit_ai(out,'INITIAL_AI',{'BG':bg,**kernels},train,data,software,threads)
    assignment,merged,members=merge_groups(sets,initial)
    table(assignment,out/'TENX_ASSIGNMENT.tsv')
    record(out/'MERGED_GROUPS.json',{g:dict(members=members[g],n_snps=len(ix)) for g,ix in merged.items()})
    finalK={'BG':bg,**{g:(kernels[members[g][0]] if len(members[g])==1 else group_kernel(D,h,ix)) for g,ix in merged.items()}}
    if merged: final,ef=fit_ai(out,'FINAL_AI',finalK,train,data,software,threads)
    else: final,ef={'BG':initial['BG']},ei
    q,scale=prior(h,s,final,merged)
    np.savez_compressed(out/'FINAL_PRIOR.npz',SNP=snps,Q=q,S=s,H=h)
    record(out/'VARIANCE_SUMMARY.json',dict(initial=initial,initial_residual=ei,final=final,final_residual=ef,weighted_kernel_scale=scale))
    if not auxiliary:
        carrier=window_dir/'model.cai.carrier.csv'; fixed=out/'FINAL_CARRIER.csv'
        if any(final[g]>0 for g in merged):
            c=pd.read_csv(carrier,dtype={'SNP':str})
            if not np.array_equal(c.SNP,snps): raise ValueError('Carrier SNP mismatch')
            pd.DataFrame({'SNP':snps,'W_CARRIER':q*c.W_CARRIER.mean()}).to_csv(fixed,index=False,float_format='%.17g')
        else: shutil.copyfile(carrier,fixed)
        fit=out/'FIXED_SLEMM'; fit.mkdir(exist_ok=True); prefix=fit/'model'
        command(slemm_args(software['slemm_fixed'],data,prefix,window,threads)+['--snp_info_file',fixed,'--snp_weight_name','W_CARRIER'],fit/'reml.log')
        slemm_status(fit/'reml.log')
        predict_native(software['slemm_predict'],data,prefix,out,markers,means,test)
    record(out/'COMPLETE.json',dict(seconds=time.monotonic()-started,weights_only=auxiliary))
    return q
