from __future__ import annotations
from typing import Mapping, Sequence
from pathlib import Path
import numpy as np
import pandas as pd

def parse_hiblup_vars(path: Path, names: Sequence[str]) -> tuple[pd.DataFrame, dict[str, float], float]:
    frame = pd.read_csv(path, sep=r"\s+", engine="python")
    if not {"Item", "Var"}.issubset(frame.columns):
        raise ValueError(f"bad HIBLUP .vars header: {list(frame.columns)}")
    frame["Item"] = frame["Item"].astype(str)
    frame["Var"] = pd.to_numeric(frame["Var"], errors="coerce")
    if not np.isfinite(frame["Var"]).all():
        raise ValueError("non-finite HIBLUP variance")
    residual_mask = frame["Item"].str.fullmatch(r"(?:e|.*_e|.*:e|.*\.e)", case=False, na=False)
    if int(residual_mask.sum()) != 1:
        raise ValueError("cannot uniquely identify HIBLUP residual")
    residual = float(frame.loc[residual_mask, "Var"].iloc[0])
    genetic = frame.loc[~residual_mask].copy()
    if len(genetic) != len(names):
        raise ValueError(f"expected {len(names)} genetic variance rows, got {len(genetic)}")
    remaining = list(genetic.index)
    values, rows = {}, []
    for name in names:
        matches = [index for index in remaining if name.lower() in frame.loc[index, "Item"].lower()]
        if len(matches) == 1:
            index, mode = matches[0], "NAME_MATCH"
        elif not matches:
            index, mode = remaining[0], "ORDER_FALLBACK"
        else:
            raise ValueError(f"ambiguous HIBLUP component name: {name}")
        variance = float(frame.loc[index, "Var"])
        values[name] = variance
        rows.append({
            "annotation": name,
            "HIBLUP_item": frame.loc[index, "Item"],
            "variance": variance,
            "boundary_status": "BOUNDARY" if variance <= 0 else "INTERIOR",
            "parser_mode": mode,
        })
        remaining.remove(index)
    rows.append({
        "annotation": "RESIDUAL",
        "HIBLUP_item": frame.loc[residual_mask, "Item"].iloc[0],
        "variance": residual,
        "boundary_status": "BOUNDARY" if residual <= 0 else "INTERIOR",
        "parser_mode": "RESIDUAL",
    })
    return pd.DataFrame(rows), values, residual

def assign_ifam_groups(variance_by_annotation: Mapping[str, float], random_max: int = 5) -> pd.DataFrame:
    if not variance_by_annotation:
        raise ValueError("no variance components")
    values = {str(name): float(value) for name, value in variance_by_annotation.items()}
    finite_positive = [value for value in values.values() if np.isfinite(value) and value > 0]
    if not finite_positive:
        raise ValueError("no finite positive variance component")
    vmax = max(finite_positive)
    rows = []
    for annotation, variance in values.items():
        group = None
        if np.isfinite(variance) and variance > vmax / (10**random_max):
            for candidate in range(1, random_max + 1):
                if variance <= vmax / (10 ** (candidate - 1)) and variance > vmax / (10**candidate):
                    group = candidate
                    break
        rows.append({
            "annotation": annotation,
            "variance": variance,
            "variance_ratio_to_max": variance / vmax if np.isfinite(variance) else np.nan,
            "10X_group": f"GROUP_{group}" if group else "",
            "status": "RETAINED" if group else "DROPPED_LOW_VARIANCE",
        })
    return pd.DataFrame(rows)

def decode(prefix):
 fam=[s.split()[1] for s in Path(str(prefix)+'.fam').read_text().splitlines()]
 bim=[s.split() for s in Path(str(prefix)+'.bim').read_text().splitlines()];n,m=len(fam),len(bim);stride=(n+3)//4
 p=Path(str(prefix)+'.bed')
 with p.open('rb') as f:assert f.read(3)==b'\x6c\x1b\x01'
 assert p.stat().st_size==3+m*stride and len(set(fam))==n
 packed=np.memmap(p,dtype='u1',offset=3,shape=(m,stride));D=np.empty((n,m),dtype='float64',order='F');lut=np.array([0.,np.nan,1.,2.])
 for j in range(0,m,2048):
  codes=((packed[j:j+2048,:,None]>>np.array([0,2,4,6],dtype='u1'))&3).reshape(-1,stride*4)[:,:n]
  D[:,j:j+len(codes)]=lut[codes].T
 assert np.isfinite(D).all(),'UNEXPECTED_MISSING_STOP_NO_SNP_FILTER'
 return fam,bim,D

def gram(D,c):
 K=np.zeros((len(D),len(D)))
 for j in range(0,D.shape[1],2048):
  z=D[:,j:j+2048];K+=(z*c[j:j+2048])@z.T
 return K
