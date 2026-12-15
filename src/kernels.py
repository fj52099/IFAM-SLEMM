"""Unchanged IFAM formulas and cross-kernel construction from the formal analysis."""
import numpy as np
import pandas as pd
from ifam_math import assign_ifam_groups

def merge_groups(sets,initial):
    variances={k:v for k,v in initial.items() if k!="BG"}
    if any(v>0 for v in variances.values()):
        assignment=assign_ifam_groups(variances,5)
    else:
        assignment=pd.DataFrame([(k,v,"","DROPPED_ALL_ZERO") for k,v in variances.items()],
                                columns=["annotation","variance","10X_group","status"])
    merged={}
    members={}
    for group,rows in assignment[assignment.status=="RETAINED"].groupby("10X_group",sort=True):
        members[group]=rows.annotation.tolist()
        merged[group]=np.unique(np.concatenate([sets[k] for k in members[group]]))
    return assignment,merged,members

def prior(h,s,final,merged):
    assert np.all(h>0)
    t=final["BG"]*s/len(h)
    for group,ix in merged.items():
        t[ix]+=final[group]*h[ix]/h[ix].sum()
    assert np.isfinite(t).all() and t.min()>=0 and t.sum()>0
    return t/t.mean(),float(t.sum())

def group_kernel(D,h,ix):
    Z=D[:,ix]
    return (Z@Z.T)/h[ix].sum()

def build_kernels(D1, D2, Dt, h1, h2, q1, q2):
    m = len(q1)
    c1, c2 = q1 / (m * h1), q2 / (m * h2)
    c12 = np.sqrt(c1 * c2)
    n1, n2, nt = len(D1), len(D2), len(Dt)
    K11, K22, K12 = np.zeros((n1, n1)), np.zeros((n2, n2)), np.zeros((n1, n2))
    C11, C12 = np.zeros((nt, n1)), np.zeros((nt, n2))
    for j in range(0, m, 2048):
        sl = slice(j, min(j+2048, m))
        z1, z2, zt = D1[:, sl], D2[:, sl], Dt[:, sl]
        K11 += (z1*c1[sl]) @ z1.T
        K22 += (z2*c2[sl]) @ z2.T
        K12 += (z1*c12[sl]) @ z2.T
        C11 += (zt*c1[sl]) @ z1.T
        C12 += (zt*c12[sl]) @ z2.T
    return K11, K22, K12, C11, C12
