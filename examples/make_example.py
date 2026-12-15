"""Generate synthetic data only: no study individuals or study genotypes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd


def generate(out):
    out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261016); n,m=400,1600
    dosage=rng.binomial(2,rng.uniform(.10,.45,m),size=(n,m)).astype('u1')
    ids=np.array([f'sim{i:04d}' for i in range(n)])
    snps=np.array([f'simSNP{j:05d}' for j in range(m)])
    markers=pd.DataFrame({0:1,1:snps,2:0,3:np.arange(m)*100+1,4:'A',5:'C'})
    markers.to_csv(out/'genotypes.bim',sep='\t',header=False,index=False)
    (out/'genotypes.fam').write_text(''.join(f'0 {i} 0 0 0 -9\n' for i in ids))
    code=np.array([0,2,3],dtype='u1')[dosage.T]
    packed=np.bitwise_or.reduce(code.reshape(m,-1,4)<<np.array([0,2,4,6],dtype='u1'),axis=2)
    (out/'genotypes.bed').write_bytes(b'\x6c\x1b\x01'+packed.tobytes())
    features=np.array(['FAANG_PROMOTER','FAANG_TSS_PROXIMAL','FAANG_ENHANCER','FAANG_ACCESSIBLE',
                       'SIGCIS_UNION','VEP_FUNCTIONAL_UNION','CONSERVED_ELEMENTS'])
    A=np.zeros((m,7),dtype='u1')
    for j in range(7): A[(np.arange(m)>=j*140)&(np.arange(m)<j*140+240),j]=1
    np.savez_compressed(out/'annotations.npz',SNP=snps,FEATURES=features,M=A)
    Z=dosage.astype(float)-dosage.mean(0); h=dosage.mean(0)*(2-dosage.mean(0))/2
    b=rng.normal(size=m)/np.sqrt(m)
    b[A[:,0]==1]*=3
    genetic=(Z/np.sqrt(h))@b
    g2=.8*genetic+.6*(Z/np.sqrt(h))@rng.normal(size=m)/np.sqrt(m)
    y1=100+10*(genetic+rng.normal(0,.8,n)); y2=50+5*(g2+rng.normal(0,.8,n))
    y1[-40:]=np.nan; y2[:20]=np.nan
    ph=pd.DataFrame({'IID':ids,'TARGET':y1,'AUXILIARY':y2})
    ph.to_csv(out/'phenotypes.tsv',sep='\t',index=False,float_format='%.17g')
    folds=[]
    for trait in ['TARGET','AUXILIARY']:
        valid=ids[ph[trait].notna()]
        for rep in range(1,6):
            order=rng.permutation(valid)
            for j,iid in enumerate(order): folds.append(dict(Trait=trait,Rep=rep,Fold=j%5+1,IID=iid))
    pd.DataFrame(folds).to_csv(out/'folds.tsv',sep='\t',index=False)
    software={x:'../../../runtime_linux/'+x for x in ['slemm_window','slemm_fixed','slemm_predict','hiblup','plink','gemma']}
    config=dict(bfile='genotypes',phenotypes='phenotypes.tsv',folds='folds.tsv',output='results',
                annotations={'TARGET':'annotations.npz','AUXILIARY':'annotations.npz'},
                software=software,target='TARGET',auxiliary='AUXILIARY',windows=[500,1000],threads=2,include_gwas=True)
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('Synthetic example:',out,'400 individuals, 1600 SNPs, seven overlapping annotations')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(Path(__file__).resolve().parent/'data'))
    generate(p.parse_args().out)
