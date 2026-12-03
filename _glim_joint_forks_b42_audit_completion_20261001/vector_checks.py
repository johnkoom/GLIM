"""Independent exact joint score checking; cost lookup only, no model import."""
import numpy as np
from itertools import combinations

def joint_scores(N,gains,M,allN,Q,root_gain,cost_function):
    pairs=np.asarray(list(combinations(range(Q),2)),dtype=np.int16)
    aa,bb=pairs.T
    mask=N!=0; count=mask.sum(axis=0)
    supported=(count>=2)&np.all((N==0)|(N>=512),axis=0)
    valid=supported[aa]&supported[bb]
    union=(mask[:,aa]|mask[:,bb]).sum(axis=0)
    lookup=np.full(5,np.nan)
    for c in (2,3,4): lookup[c]=cost_function(c,2,M,allN,Q)
    costs=lookup[union]
    scores=gains[aa]+gains[bb]-root_gain-costs
    scores[~valid]=np.nan
    return scores,valid,costs
