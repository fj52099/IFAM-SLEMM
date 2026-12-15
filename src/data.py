"""PLINK preparation with the formal pipeline's TRAIN-mode imputation."""
from pathlib import Path
from contextlib import ExitStack
import hashlib
import json
import subprocess
import numpy as np
import pandas as pd


def table(frame, path):
    frame.to_csv(path, sep='\t', index=False, float_format='%.17g')


def record(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def command(args, log):
    with Path(log).open('w', encoding='utf-8') as f:
        f.write(json.dumps(list(map(str,args)))+'\n'); f.flush()
        subprocess.run(list(map(str,args)), stdout=f, stderr=subprocess.STDOUT, check=True)


def normalize(q):
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any(q<0) or q.mean()<=0:
        raise ValueError('Weights must be finite, nonnegative and have positive mean')
    return q/q.mean()


def prepare(master, train_table, test_ids, dest):
    """Keep BIM/FAM order. Count the BIM A2 allele, as in the formal code."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    fam = [r.split() for r in Path(str(master)+'.fam').read_text().splitlines()]
    markers = pd.read_csv(str(master)+'.bim', sep=r'\s+', header=None, dtype=str)
    if not markers[1].is_unique or len({r[1] for r in fam}) != len(fam):
        raise ValueError('Unique SNP IDs and individual IIDs are required')
    if not train_table.IID.is_unique or len(set(test_ids)) != len(test_ids):
        raise ValueError('Duplicate training/test IID')
    sets = [set(train_table.IID),set(test_ids)]
    idx = [np.array([i for i,r in enumerate(fam) if r[1] in s]) for s in sets]
    if [len(x) for x in idx] != [len(train_table),len(test_ids)] or not sets[0].isdisjoint(sets[1]):
        raise ValueError('Missing genotype or TRAIN/TEST overlap')
    orders = [[fam[i][1] for i in sub] for sub in idx]
    y = train_table.set_index('IID').loc[orders[0],'phenotype'].to_numpy(float)
    if len(y)<3 or not np.isfinite(y).all() or y.std(ddof=1)<=0:
        raise ValueError('Finite, variable training phenotypes are required')
    pd.DataFrame({'IID':orders[0], 'phenotype':y}).to_csv(dest/'phenotype.csv', index=False,float_format='%.17g')
    pd.DataFrame({'IID':orders[0], 'Intercept':1}).to_csv(dest/'covariate.csv', index=False)
    pd.DataFrame({'SNP':markers[1]}).to_csv(dest/'snp_info.csv',index=False)
    bed = Path(str(master)+'.bed'); m=len(markers); stride=(len(fam)+3)//4
    with bed.open('rb') as f:
        if f.read(3)!=b'\x6c\x1b\x01' or bed.stat().st_size!=3+m*stride:
            raise ValueError('Expected valid SNP-major PLINK BED')
    packed = np.memmap(bed,mode='r',dtype='u1',offset=3,shape=(m,stride))
    means=np.empty(m)
    with ExitStack() as stack:
        streams=[]
        for name,sub in zip(('train','test'),idx):
            markers.to_csv(dest/(name+'.bim'),sep='\t',index=False,header=False)
            (dest/(name+'.fam')).write_text(''.join('\t'.join(fam[i][:5]+['-9'])+'\n' for i in sub))
            f=stack.enter_context((dest/(name+'.bed')).open('wb')); f.write(b'\x6c\x1b\x01'); streams.append(f)
        for start in range(0,m,1024):
            block=packed[start:start+1024]
            for role,sub in enumerate(idx):
                x=(block[:,sub//4]>>(2*(sub%4)).astype('u1'))&3
                if role==0:
                    counts=np.stack([(x==v).sum(1) for v in (0,2,3)],axis=1)
                    if np.any(counts.sum(1)==0): raise ValueError('All TRAIN genotypes missing at a marker')
                    mode=np.array([0,2,3],dtype='u1')[counts.argmax(1)]
                x=np.where(x==1,mode[:,None],x)
                if role==0: means[start:start+len(x)]=np.array([0,0,1,2],dtype='u1')[x].mean(1)
                padded=np.pad(x,((0,0),(0,(-len(sub))%4)))
                encoded=np.bitwise_or.reduce(padded.reshape(len(x),-1,4)<<np.array([0,2,4,6],dtype='u1'),axis=2)
                streams[role].write(encoded.tobytes())
    h=means*(2-means)/2
    if np.any(h<=0): raise ValueError('TRAIN-monomorphic SNP; no silent SNP filtering is performed')
    np.save(dest/'MEANS.npy',means)
    return markers,means,orders[0],orders[1],y
