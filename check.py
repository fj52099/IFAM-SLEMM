"""Small numerical regression check; does not require external executables."""
from pathlib import Path
import json,sys,tempfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from data import sha,table,prepare
from ifam_math import decode,assign_ifam_groups,gram
from kernels import prior,group_kernel,build_kernels,merge_groups
from bivariate import selfcheck
from evaluate import evaluate,metrics
from examples.make_example import generate
from single import gwas


def main():
    rng=np.random.default_rng(9)
    m=100; D=rng.normal(size=(25,m)); h=rng.uniform(.1,.5,m); s=rng.uniform(.2,2,m)
    sets={'A':np.arange(30),'B':np.arange(20,50),'C':np.arange(80,100)}
    initial={'BG':.7,'A':1.,'B':.11,'C':.01,'D':0.}
    sets['D']=np.arange(60,80)
    assignment,merged,members=merge_groups(sets,initial)
    assert members=={'GROUP_1':['A','B'],'GROUP_3':['C']}
    assert len(merged['GROUP_1'])==50
    # The strict lower bound reproduces the original 10x boundary behavior.
    status=assign_ifam_groups({'a':1,'b':1e-5,'c':1e-6})
    assert status.loc[status.annotation=='b','status'].iloc[0]=='DROPPED_LOW_VARIANCE'
    v={'BG':.7,'GROUP_1':.2,'GROUP_3':.1}; q,scale=prior(h,s,v,merged)
    actual=v['BG']*gram(D,s/h)/m
    for name,ix in merged.items(): actual+=v[name]*group_kernel(D,h,ix)
    converted=scale*gram(D,q/h)/m
    error=float(np.linalg.norm(converted-actual)/np.linalg.norm(actual)); assert error<1e-12
    D2=rng.normal(size=(22,m)); Dt=rng.normal(size=(3,m)); h2=rng.uniform(.1,.5,m); q2=rng.uniform(.2,2,m)
    K11,K22,K12,C11,C12=build_kernels(D,D2,Dt,h,h2,q,q2)
    F1=D*np.sqrt(q/(m*h)); F2=D2*np.sqrt(q2/(m*h2))
    assert np.allclose(K12,F1@F2.T) and np.allclose(C12,(Dt*np.sqrt(q/(m*h)))@F2.T)
    assert np.linalg.eigvalsh(np.block([[K11,K12],[K12.T,K22]])).min()>-1e-10
    selfcheck()
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp); generate(p/'input')
        ph=pd.read_csv(p/'input/phenotypes.tsv',sep='\t'); valid=ph.dropna(subset=['TARGET'])
        tr=valid.iloc[:-20][['IID','TARGET']].rename(columns={'TARGET':'phenotype'})
        markers,mu,train,test,y=prepare(p/'input/genotypes',tr,valid.IID.iloc[-20:].tolist(),p/'prepared')
        order,_,raw=decode(p/'prepared/train'); assert order==train and np.array_equal(raw.mean(0),mu)
        association=p/'association.tsv'
        table(pd.DataFrame({'rs':['s0','s1','s2'],'p_wald':[.0001,.01,.0005]}),association)
        snp_ids=np.array(['s0','s1','s2'],dtype=object)
        first=gwas(None,[],[],snp_ids,p/'GWAS',{},1,existing=association)
        resumed=gwas(None,[],[],snp_ids,p/'GWAS',{},1,existing=association)
        assert np.array_equal(first,[0,2]) and np.array_equal(first,resumed)
        # Unequal fold sizes make a fold mean differ from pooled OOF.
        ids=np.array([f't{i}' for i in range(13)]); truth=np.arange(13,dtype=float)
        table(pd.DataFrame({'IID':ids,'T':truth}),p/'phenotype.tsv')
        assignments=[]; manifests=[]; expected=[]
        for rep in range(1,6):
            pred=truth+np.sin(truth+rep)*.8; expected.append(metrics(truth,pred))
            for fold,ix in enumerate(np.array_split(np.arange(13),5),1):
                fp=p/f'r{rep}f{fold}.tsv'; table(pd.DataFrame({'IID':ids[ix],'prediction':pred[ix]}),fp)
                manifests.append(dict(Trait='T',Auxiliary='',Model='M',Window=500,Rep=rep,Fold=fold,File=fp.name,SHA256=sha(fp)))
                assignments.extend(dict(Trait='T',Rep=rep,Fold=fold,IID=i) for i in ids[ix])
        table(pd.DataFrame(assignments),p/'folds.tsv'); table(pd.DataFrame(manifests),p/'manifest.tsv')
        repeats,summary=evaluate(p/'manifest.tsv',p/'phenotype.tsv',p/'folds.tsv',p/'results')
        for name in ['PCC','RMSE','MAE']:
            values=np.array([r[name] for r in expected])
            assert np.allclose(repeats[name],values,atol=1e-12)
            assert np.isclose(summary[name+'_MEAN'].iloc[0],values.mean(),atol=1e-12)
            assert np.isclose(summary[name+'_SD'].iloc[0],values.std(ddof=1),atol=1e-12)
    print(json.dumps(dict(status='PASS',kernel_conversion_relative_error=error,
                         checks=['10x boundaries and overlap union','variance-to-weight covariance',
                                 'cross-trait kernels','REML gradient and prediction','PLINK preparation',
                                 'GWAS cache without pickle','five pooled OOF repeats and SD'])))


if __name__=='__main__': main()
