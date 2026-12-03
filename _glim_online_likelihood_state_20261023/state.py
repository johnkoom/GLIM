"""Joint legal-output probability tilt and online likelihood update."""
import numpy as np
from scipy.special import logsumexp


def distribution(weights,phi,psi,base):
    assert psi.shape[0]==len(base) and weights.shape==(psi.shape[1],len(phi))
    assert np.all(base>0) and abs(float(base.sum())-1)<1e-10
    energy=psi@(weights@phi)
    logweights=np.log(base)+energy
    logz=float(logsumexp(logweights))
    logp=logweights-logz
    p=np.exp(logp)
    mean=psi.T@p
    return p,mean,logp


def gradient(weights,phi,psi,base,target):
    p,mean,logp=distribution(weights,phi,psi,base)
    g=np.outer(mean-psi[target],phi)
    return float(-logp[target]),g,p


def observe(weights,phi,psi,base,target,eta):
    value,g,p=gradient(weights,phi,psi,base,target)
    updated=weights-eta*g/(1+float(phi@phi))
    return updated,value,p
