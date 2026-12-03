"""Exact grouping of equal operator/relation scores; checkpoint audit only."""
import numpy as np
from scipy.sparse import csr_matrix,vstack
import math
def compile(data,rho,groups=37,states=125):
    n=len(data['base']);dim=groups*states;pieces=[[] for _ in range(4)];zeros=np.zeros((n,3));G=len(rho)
    for begin in range(0,n,256):
        end=min(n,begin+256);sig=data['features']['joint'][begin:end];valid=data['valid'][begin:end];hit=data['hit'][begin:end];available=sig!=255
        ids=np.repeat(np.arange(groups),56)[None,:]*states+np.minimum(sig,states-1);rows=np.broadcast_to(np.arange(end-begin)[:,None],sig.shape);r=np.broadcast_to(rho,sig.shape)
        for k,weights in enumerate((r,r*valid,r*hit,np.ones(sig.shape))):pieces[k].append(csr_matrix((weights[available],(rows[available],ids[available])),shape=(end-begin,dim)))
        for k,weights in enumerate((r,r*valid,r*hit)):zeros[begin:end,k]=(weights*(~available)).sum(axis=1)
    mats=[]
    for k in range(4):
        for part in pieces[k]:part.eliminate_zeros()
        mat=vstack(pieces[k],format='csr');pieces[k].clear();mats.append(mat)
    return dict(Z=mats[0],V=mats[1],H=mats[2],C=mats[3],zero=zeros,count=np.asarray(mats[3].sum(axis=0)).ravel(),n=n,G=G,base=data['base'],bd=data['bd'],copyvalid=data['copyvalid'],copyhit=data['copyhit'])
def objective(x,data,NN,CG,GG):
    top=max(0.,float(np.max(x)));w=np.exp(x-top);zero=math.exp(-top);Z=data['Z']@w+data['zero'][:,0]*zero;V=data['V']@w+data['zero'][:,1]*zero;H=data['H']@w+data['zero'][:,2]*zero
    assert np.all(Z>0);pv=V/Z;ph=H/Z;fallback=NN+CG-data['copyvalid']+GG*(1-pv);match=data['copyhit']+GG*ph
    with np.errstate(divide='ignore'):lp=np.logaddexp(data['base']+np.log(fallback),data['bd']+np.log(match))
    rr=np.exp(data['base']-lp);dd=np.zeros(len(lp));has=match>0;dd[has]=np.exp(data['bd'][has]-lp[has]);pg=GG*(rr*(1-pv)+dd*ph)
    gradient=w*(np.asarray(data['Z'].T@(pg/Z)).ravel()-np.asarray((data['Z']-data['V']).T@(GG*rr/Z)).ravel()-np.asarray(data['H'].T@(GG*dd/Z)).ravel())
    row_sum=data['C']@x;penalty=.5*(data['count']@(x*x)-row_sum@row_sum/data['G'])/data['n']
    gradient+=(data['count']*x-np.asarray(data['C'].T@row_sum).ravel()/data['G'])/data['n']
    return float(-(lp-data['base']).sum()+penalty),gradient,lp
