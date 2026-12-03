import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b26_fixed',ROOT/'_glim_bit_mask_tree_b26_20261001/run.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
PAIRS=((ord('은'),ord('는')),(ord('이'),ord('가')),(ord('을'),ord('를')),(ord('과'),ord('와')))
NAMES=('ROOT_SHARED','TRUE_SHARED','ROOT_FREE4','TRUE_FREE4')

def probabilities(data,rows,tables,targets,parent):
    y=np.broadcast_to(np.asarray(targets,dtype=np.uint64),(len(rows),len(targets)));p=np.full(y.shape,old.UNIFORM);act=data['q'][rows]>=0
    chain=[('U',1),('c1',16),('c2',16),('u',32)]
    if parent!='BASE':chain.append(('RECENT',32))
    if parent=='PAIR':chain.append(('PAIR',32))
    for name,alpha in chain:
        a=np.zeros(len(rows),dtype=np.uint64) if name=='U' else old.addresses(data,name)[rows];mask=np.ones(len(rows),dtype=bool) if name in ('U','c1','c2') else act
        p[mask]=tables[name].p(a[mask,None],y[mask],p[mask],alpha)
    return p

def source(data,rows,book):
    glyph=data['c1'][rows];valid=(data['q'][rows]>0)&(glyph>=0xac00)&(glyph<=0xd7a3);frame=np.zeros(len(rows),dtype=np.uint64);frame[valid]=book[glyph[valid]-0xac00];phi=(2*((frame&np.uint64((1<<23)-1))!=0).astype(np.int8)-1)*valid
    return phi,valid

def events(data,rows,probs,phi,valid):
    out=[];y=data['y'][rows]
    for k,(a,b) in enumerate(PAIRS):
        ix=np.flatnonzero(valid&((y==a)|(y==b)));p=probs[ix,2*k];q=probs[ix,2*k+1];out.append(dict(ix=ix,b=p/(p+q),t=(y[ix]==a).astype(np.float64),phi=phi[ix],doc=data['doc'][rows[ix]]))
    return out

def support(E,root,free):
    pair=[len(e['ix']) for e in E];counts=[sum(int(np.sum(e['phi']==v)) for e in E) for v in (-1,1)];docs=[len(set(int(d) for e in E for d in e['doc'][e['phi']==v])) for v in (-1,1)];cells=[[int(np.sum(e['phi']==v)) for v in (-1,1)] for e in E];cdocs=[[len(set(map(int,e['doc'][e['phi']==v]))) for v in (-1,1)] for e in E]
    shared=sum(pair)>=2048 and min(pair)>=128 and (root or min(counts)>=512 and min(docs)>=2);eligible=shared and (not free or min(pair)>=512 and (root or min(min(z) for z in cells)>=128 and min(min(z) for z in cdocs)>=2))
    return dict(pair_counts=pair,coda_counts=counts,coda_documents=docs,pair_coda_counts=cells,pair_coda_documents=cdocs,unique_symbols=sum(pair),eligible=bool(eligible))

def groups(E,root,free):
    selected=[[e] for e in E] if free else [E];out=[]
    for group in selected:
        b=np.concatenate([e['b'] for e in group]);t=np.concatenate([e['t'] for e in group]);f=np.ones(len(b)) if root else np.concatenate([e['phi'] for e in group]);doc=np.concatenate([e['doc'] for e in group]);out.append((b,t,f,doc))
    return out

def learn(G):
    coef=[];moments=[]
    for b,t,f,doc in G:
        x=f*(t-b);h=f*f*b*(1-b);g=float(x.sum());H=float(h.sum());halves=[[int(np.sum(doc%2==v)),float(x[doc%2==v].sum()),float(h[doc%2==v].sum())] for v in (0,1)];moments.append(dict(G=g,H=H,N=len(b),half=halves));coef.append(float(np.clip(g/(H+1),-1,1)))
    return coef,moments

def scalar(b,t,f,v):
    x=f*v;return float(np.sum(t*x-np.log1p(b*np.expm1(x))))/math.log(2)

def capacity(G):
    rows=[]
    for b,t,f,doc in G:
        low=b/math.e/(1-b+b/math.e);high=b*math.e/(1-b+b*math.e);K=float(np.minimum(low*(1-low),high*(1-high)).sum());g=float((f*(t-b)).sum());v=float(np.clip(g/K,-1,1)) if K else float(np.sign(g));rows.append(dict(G=g,K=K,upper_bits=(g*v-K*v*v/2)/math.log(2)+1e-6))
    return rows

def oracle(G):
    out=[]
    for b,t,f,doc in G:
        def d(v):return float((f*(t-b*np.exp(f*v)/(1-b+b*np.exp(f*v)))).sum())
        lo=-1.;hi=1.
        if d(lo)<=0:v=lo
        elif d(hi)>=0:v=hi
        else:
            for _ in range(50):
                mid=(lo+hi)/2
                if d(mid)>0:lo=mid
                else:hi=mid
            v=(lo+hi)/2
        gain=scalar(b,t,f,v);der=d(v);out.append(dict(v=v,gain_bits=gain,tangent_upper_bits=gain+max(der*(-1-v),der*(1-v),0)/math.log(2)+1e-6))
    return out

def charge(D):return 1+3+16+3+8*58+1+max(D*math.log2(3)+math.log2(67390),D*.5*math.log2(67390))

def read(p,phi,coefficients,root=False):
    out=p.copy();D=len(coefficients)
    for k,(a,b) in enumerate(PAIRS):
        a-=0xac00;b-=0xac00;m=p[a]+p[b];v=coefficients[k if D==4 else 0]*(1 if root and phi else phi);odds=math.exp(v);first=p[a]*odds/(p[b]+p[a]*odds);out[a]=m*first;out[b]=m*(1-first)
    return out
