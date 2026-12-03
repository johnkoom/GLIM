"""Same B85 objective/cap, replacing slow EM tail by certified constrained Newton."""
import core as original
from core import *
def verify():
    original.verify()
    for e in read(H/'PATCH_LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
def geometry(w,groups,ca,prior,alpha):
    G,D=w.shape;ll=likelihood(w,groups,ca);known=ca['cat']>0;resp=np.ones(len(groups));resp[known]=np.exp(ca['lp0'][known]+np.log(w[groups[known],0])-ll[known]);counts=np.zeros_like(w);counts[:,0]=np.bincount(groups,weights=resp,minlength=G)
    if known.any():counts+=np.bincount(groups[known]*D+ca['cat'][known],weights=1-resp[known],minlength=G*D).reshape(G,D)
    beta=alpha*prior;grad=(counts+beta)/w;diag=beta[None,:]/w**2;cross=np.zeros((G,D-1));g0=resp/w[groups,0];diag[:,0]+=np.bincount(groups,weights=g0*g0,minlength=G)
    if known.any():
        at=np.flatnonzero(known);gk=(1-resp[known])/w[groups[known],ca['cat'][known]];diag+=np.bincount(groups[known]*D+ca['cat'][known],weights=gk*gk,minlength=G*D).reshape(G,D);cross=np.bincount(groups[known]*(D-1)+ca['cat'][known]-1,weights=g0[known]*gk,minlength=G*(D-1)).reshape(G,D-1)
    value=float(ll.sum()+alpha*np.sum(prior[None,:]*np.log(w)));gap=float(np.maximum(0,grad.max(axis=1)-np.sum(w*grad,axis=1)).sum());return value,grad,diag,cross,gap,counts
def inverse_arrow(diag,cross,v):
    schur=diag[:,0]-(cross*cross/diag[:,1:]).sum(axis=1);assert np.all(schur>0)
    x0=(v[:,0]-(cross/diag[:,1:]*v[:,1:]).sum(axis=1))/schur;other=(v[:,1:]-cross*x0[:,None])/diag[:,1:];return np.column_stack((x0,other))
def fit_weights(groups,ca,G,prior,alpha,maxiter=200):
    w=np.tile(prior,(G,1));ng=np.bincount(groups,minlength=G);trace=[]
    for iteration in range(maxiter+1):
        value,g,diag,cross,gap,counts=geometry(w,groups,ca,prior,alpha);trace.append(dict(iteration=iteration,objective=value,tangent_gap_nats=gap,method='EM' if iteration<20 else 'CONSTRAINED_NEWTON'))
        if gap<=.01:return w,dict(updates=iteration,gap_nats=gap,trace=trace,groups=G,alpha=alpha,solver='EM20+exact constrained Newton; unchanged objective/update cap')
        assert iteration<maxiter,'pi not certified'
        if iteration<20:w=(counts+alpha*prior)/(ng[:,None]+alpha);continue
        ig=inverse_arrow(diag,cross,g);one=inverse_arrow(diag,cross,np.ones_like(g));lag=ig.sum(axis=1)/one.sum(axis=1);direction=ig-one*lag[:,None];assert np.max(np.abs(direction.sum(axis=1)))<1e-9
        negative=direction<0;scale=min(1.,.99*float(np.min(-w[negative]/direction[negative])) if negative.any() else 1.);slope=float(np.sum(g*direction));assert slope>=-1e-8
        while scale>=2**-30:
            proposal=w+scale*direction;v=geometry(proposal,groups,ca,prior,alpha)[0]
            if np.all(proposal>0) and v>=value+1e-4*scale*slope-1e-8:break
            scale*=.5
        assert scale>=2**-30;w=proposal;assert np.max(np.abs(w.sum(axis=1)-1))<1e-10
    raise AssertionError('pi not certified')
original.fit_weights=fit_weights
