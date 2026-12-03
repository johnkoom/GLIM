"""Document-local learned count sharing; no data reads on import."""
import math
from collections import Counter
import numpy as np

SIZES=(19,21,28)
STARTS=(0,19,40,68)

def softmax_columns(z):
    e=np.exp(z-z.max(axis=0,keepdims=True));return e/e.sum(axis=0,keepdims=True)

class Sharing:
    def __init__(self,book,kind,seed):
        assert kind in ('NATIVE','SHUFFLE','FREE','DIAGONAL')
        self.kind=kind;self.features=[];rng=np.random.default_rng(seed)
        for (shift,width),indices in zip(((37,21),(23,14),(0,23)),([i*588 for i in range(19)],[i*28 for i in range(21)],range(28))):
            values=np.asarray([(book['native58'][i]>>shift)&((1<<width)-1) for i in indices],dtype=np.uint64)
            if kind=='SHUFFLE':values=rng.permutation(values)
            bits=((values[:,None]>>np.arange(width,dtype=np.uint64))&1).astype(float)
            self.features.append((bits[:,None,:]!=bits[None,:,:]).astype(float))
        self.parameters=sum(n*n for n in SIZES) if kind=='FREE' else 1 if kind=='DIAGONAL' else 59
        self.initial=np.random.default_rng(seed+1301).normal(0,.01,self.parameters)
        if kind=='FREE':
            offset=0
            for n in SIZES:
                self.initial[offset:offset+n*n]+=np.eye(n).ravel()*math.log(16);offset+=n*n
        else:self.initial[0]=math.log(16)

    def kernels(self,theta):
        result=[];offset=0 if self.kind=='FREE' else 1
        for n,features in zip(SIZES,self.features):
            if self.kind=='FREE':z=theta[offset:offset+n*n].reshape(n,n);offset+=n*n
            elif self.kind=='DIAGONAL':z=theta[0]*np.eye(n)
            else:
                width=features.shape[-1]
                z=theta[0]*np.eye(n)-np.tensordot(features,theta[offset:offset+width],axes=([2],[0]));offset+=width
            result.append(softmax_columns(z))
        assert self.kind=='DIAGONAL' or offset==len(theta)
        return result

    def chain(self,theta,kernels,gradients):
        result=np.zeros_like(theta);offset=0 if self.kind=='FREE' else 1
        for n,features,k,g in zip(SIZES,self.features,kernels,gradients):
            dz=k*(g-(k*g).sum(axis=0,keepdims=True))
            if self.kind=='FREE':result[offset:offset+n*n]=dz.ravel();offset+=n*n
            elif self.kind=='DIAGONAL':result[0]+=np.trace(dz)
            else:
                result[0]+=np.trace(dz);width=features.shape[-1]
                result[offset:offset+width]=-np.tensordot(dz,features,axes=([0,1],[0,1]));offset+=width
        return result

def prepare_episode(identity,values,anchor,codec,with_counts=True):
    """Anchor was obtained causally before this step; every count is past-only."""
    assert len(values)==len(anchor)
    assert 0<len(values)<=4001 and values[-1]==codec.eos and codec.eos not in values[:-1]
    inverse=[{v:i for i,v in enumerate(part)} for part in codec.fragments] if with_counts and codec.kind=='GLIM' else None
    n=len(values);source=np.full((n,3),-1,dtype=np.int16) if with_counts else None
    cy=np.zeros((n,68),dtype=np.uint16) if with_counts else None;cn=np.zeros_like(cy) if with_counts else None;base=np.zeros(n)
    by_y={};totals=np.zeros(68,dtype=np.uint16)
    caches=[{}, {}, {}];history=[]
    for t,y in enumerate(values):
        b=float(anchor[t]);keys=((),tuple(history[-1:]),tuple(history[-2:]))
        for maps,key in zip(caches,keys):
            counts,total=maps.get(key,({},0));b=(counts.get(y,0)+32*b)/(total+32)
        base[t]=b
        previous=history[-1] if history else codec.start
        if with_counts and codec.han(previous):
            fields=codec.fields(previous)
            if inverse is not None:fields=tuple(inverse[f][v] for f,v in enumerate(fields))
            source[t]=fields;cn[t]=totals
            if y in by_y:cy[t]=by_y[y]
        # The target is observed only after the arrays and probability are fixed.
        for maps,key in zip(caches,keys):
            if key not in maps:maps[key]=(Counter(),0)
            row,total=maps[key];row[y]+=1;maps[key]=(row,total+1)
        if with_counts and source[t,0]>=0:
            row=by_y.setdefault(y,np.zeros(68,dtype=np.uint16))
            for f,r in enumerate(source[t]):row[STARTS[f]+r]+=1;totals[STARTS[f]+r]+=1
        history.append(y)
    return {'id':identity,'events':n,'source':source,'cy':cy,'cn':cn,'base':base,'anchor':np.asarray(anchor)}

def combine(episodes):
    return {name:np.concatenate([e[name] for e in episodes],axis=0) for name in ('source','cy','cn','base','anchor')}

def probability(data,kernels):
    b=data['base'];source=data['source'];active=source[:,0]>=0
    p=b.copy();qsum=np.zeros(len(b))
    for f,(n,k) in enumerate(zip(SIZES,kernels)):
        sl=slice(STARTS[f],STARTS[f+1])
        for s in range(n):
            ix=np.flatnonzero(source[:,f]==s)
            if not len(ix):continue
            y=data['cy'][ix,sl].astype(float);total=data['cn'][ix,sl].astype(float)
            qsum[ix]+=(y@k[s]+b[ix])/(total@k[s]+1)
    p[active]=.5*b[active]+qsum[active]/6
    assert np.all((p>0)&(p<=1+1e-12))
    return p

def objective(data,sharing,theta,ridge=.0001):
    kernels=sharing.kernels(theta);p=probability(data,kernels);b=data['base'];source=data['source']
    gradients=[]
    for f,(n,k) in enumerate(zip(SIZES,kernels)):
        g=np.zeros_like(k);sl=slice(STARTS[f],STARTS[f+1])
        for s in range(n):
            ix=np.flatnonzero(source[:,f]==s)
            if not len(ix):continue
            y=data['cy'][ix,sl].astype(float);total=data['cn'][ix,sl].astype(float)
            denominator=total@k[s]+1;numerator=y@k[s]+b[ix]
            derivative=(y/denominator[:,None]-total*(numerator/denominator**2)[:,None])
            g[s]=(-derivative/(6*p[ix,None]*math.log(2))).sum(axis=0)/len(b)
        gradients.append(g)
    loss=float(-np.log2(p).mean()+ridge*np.dot(theta,theta)/len(theta))
    gradient=sharing.chain(theta,kernels,gradients)+2*ridge*theta/len(theta)
    return loss,gradient

def fixed(mode):
    assert mode in ('IDENTITY','UNIFORM')
    return [np.eye(n) if mode=='IDENTITY' else np.ones((n,n))/n for n in SIZES]

def explicit_probabilities(values,anchor,codec,kernels):
    """Independent unvectorized fractional-write reference for probability audit."""
    inverse=[{v:i for i,v in enumerate(part)} for part in codec.fragments] if codec.kind=='GLIM' else None
    counts=[{} for n in SIZES];totals=[np.zeros(n) for n in SIZES]
    caches=[{}, {}, {}];history=[];result=[]
    for y,a in zip(values,anchor):
        b=float(a);keys=((),tuple(history[-1:]),tuple(history[-2:]))
        for maps,key in zip(caches,keys):
            row,total=maps.get(key,({},0));b=(row.get(y,0)+32*b)/(total+32)
        prev=history[-1] if history else codec.start;fields=None
        if codec.han(prev):
            fields=codec.fields(prev)
            if inverse is not None:fields=tuple(inverse[f][v] for f,v in enumerate(fields))
            qs=[]
            for f,s in enumerate(fields):
                qs.append((counts[f].get(y,np.zeros(SIZES[f]))[s]+b)/(totals[f][s]+1))
            p=.5*b+math.fsum(qs)/6
        else:p=b
        result.append(p)
        for maps,key in zip(caches,keys):
            if key not in maps:maps[key]=(Counter(),0)
            row,total=maps[key];row[y]+=1;maps[key]=(row,total+1)
        if fields is not None:
            for f,r in enumerate(fields):
                if y not in counts[f]:counts[f][y]=np.zeros(SIZES[f])
                counts[f][y]+=kernels[f][:,r];totals[f]+=kernels[f][:,r]
        history.append(y)
    return np.asarray(result)
