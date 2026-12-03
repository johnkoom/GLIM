"""Categorical joint-condition priors for natural text. No work on import."""
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
EOS=0x110000
U=0x110000-0x800+1
H=11172
ARMS=('TRUE58','JAMO15','ID14','SHUFFLE58')
LAMBDAS=(0.,.0625,.125,.25,.5,1.)


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]


def hangul(c): return 0xAC00<=c<=0xD7A3


def kind(c):
    return 0 if c<0 else 1 if chr(c).isspace() else 2 if hangul(c) else 3


def events(rr):
    records,doc_indices,docs=[],[],[]
    for row in rr:
        doc=row['document_id']
        if doc not in docs: docs.append(doc)
        di=docs.index(doc)
        a=b=-1
        for y in [*map(ord,row['text']),EOS]:
            records.append((a,b,y))
            doc_indices.append(di)
            a,b=b,y
    return np.asarray(records,dtype=np.int64), np.asarray(doc_indices,dtype=np.int64),docs


def prefix(rr,target):
    taken=[]
    count=0
    for row in rr:
        if count>=target and taken and row['document_id']!=taken[-1]['document_id']: break
        taken.append(row)
        count+=len(row['text'])
    return taken,count


def codebooks():
    ids=np.arange(H,dtype=np.uint64)
    canonical=np.asarray([int(encode_syllable(chr(0xAC00+i)),2) for i in range(H)],dtype=np.uint64)
    perm=list(range(H));random.Random(97302).shuffle(perm)
    books=dict(TRUE58=canonical,JAMO15=((ids//588)<<10)|(((ids//28)%21)<<5)|(ids%28),
               ID14=ids,SHUFFLE58=canonical[perm])
    columns={}
    for name,codes in books.items():
        seen=set();bits=[]
        for bit in range(14 if name=='ID14' else 15 if name=='JAMO15' else 58):
            cc=((codes>>bit)&1).astype(np.uint8)
            sig=cc.tobytes()
            if cc.min()==cc.max() or sig in seen: continue
            seen.add(sig);bits.append(bit)
        assert len(set(map(int,codes)))==H
        inverse={int(code):i for i,code in enumerate(codes)}
        assert all(inverse[int(code)]==i for i,code in enumerate(codes))
        columns[name]=bits
    return books,columns


class Base:
    def __init__(self,ev):
        self.g=Counter();self.groups=[Counter() for _ in range(16)]
        self.prev=defaultdict(Counter);self.pair=defaultdict(Counter)
        self.ng=Counter();self.nprev=Counter();self.npair=Counter();self.n=len(ev)
        for a,b,y in ev.tolist():
            group=4*kind(b)+kind(a)
            self.g[y]+=1;self.groups[group][y]+=1;self.ng[group]+=1
            self.prev[b][y]+=1;self.nprev[b]+=1
            self.pair[(a,b)][y]+=1;self.npair[(a,b)]+=1

    def p0(self,y):
        prior=.5/H if hangul(y) else .5/(U-H)
        return (self.g.get(y,0)+8*prior)/(self.n+8)

    def parts(self,ev):
        out=np.empty((5,len(ev)),dtype=np.float64)
        for i,(a,b,y) in enumerate(ev.tolist()):
            group=4*kind(b)+kind(a)
            p0=self.p0(y)
            pc=(self.groups[group].get(y,0)+32*p0)/(self.ng.get(group,0)+32)
            p1=(self.prev.get(b,{}).get(y,0)+16*pc)/(self.nprev.get(b,0)+16)
            out[:,i]=(p0,pc,p1,self.pair.get((a,b),{}).get(y,0),self.npair.get((a,b),0))
        return out

    def state(self):
        return dict(n=self.n,global_counts=sorted(self.g.items()),
                    groups=[sorted(c.items()) for c in self.groups],
                    prev=[[p,sorted(c.items())] for p,c in sorted(self.prev.items())],
                    pair=[[a,b,sorted(c.items())] for (a,b),c in sorted(self.pair.items())])


def eligible(ev):
    return ((ev[:,0]>=0xAC00)&(ev[:,0]<=0xD7A3)&(ev[:,1]>=0xAC00)&(ev[:,1]<=0xD7A3))


def fit_conditions(ev,base,codes,bits):
    e=ev[eligible(ev)]
    assert len(e)>0
    vocab,yy=np.unique(e[:,2],return_inverse=True)
    v=len(vocab)
    prior=np.asarray([base.p0(int(y)) for y in vocab])
    shifts=np.asarray(bits,dtype=np.uint64)
    u=((codes[e[:,0]-0xAC00,None]>>shifts)&1).astype(np.int64)
    w=((codes[e[:,1]-0xAC00,None]>>shifts)&1).astype(np.int64)
    best={};k=len(bits)
    for mode in ('SINGLE','PAIR'):
        winner=None;best_loss=float('inf')
        candidates=((i,) for i in range(2*k)) if mode=='SINGLE' else ((i,j) for i in range(k) for j in range(k))
        for inds in candidates:
            state=(u[:,inds[0]] if inds[0]<k else w[:,inds[0]-k]) if mode=='SINGLE' else 2*u[:,inds[0]]+w[:,inds[1]]
            branches=2 if mode=='SINGLE' else 4
            count=np.bincount(state*v+yy,minlength=branches*v).reshape(branches,v)
            prob=(count+32*prior)/(count.sum(1,keepdims=True)+32)
            loss=float(-(count*np.log2(prob)).sum())
            if loss < best_loss-1e-9:
                best_loss=loss
                winner=dict(mode=mode,indices=list(inds),bits=bits,
                    counts=[[[int(y),int(n)] for y,n in zip(vocab,row) if n] for row in count],
                    totals=count.sum(1).tolist(),train_bits=loss,training_eligible_events=len(e),
                    candidates=(2*k if mode=='SINGLE' else k*k))
        best[mode]=winner
    return best


def expert(model,ev,codes,p0,p1):
    result=p1.copy()
    mask=eligible(ev);e=ev[mask]
    if not len(e): return result
    bits=model['bits'];k=len(bits);ind=model['indices']
    if model['mode']=='SINGLE':
        j=ind[0];pos=0 if j<k else 1;bit=bits[j%k]
        states=((codes[e[:,pos]-0xAC00]>>bit)&1).astype(np.int64)
    else:
        states=(2*((codes[e[:,0]-0xAC00]>>bits[ind[0]])&1)+((codes[e[:,1]-0xAC00]>>bits[ind[1]])&1)).astype(np.int64)
    counts=[dict(c) for c in model['counts']]
    cy=np.asarray([counts[s].get(int(y),0) for s,y in zip(states,e[:,2])],dtype=np.float64)
    total=np.asarray(model['totals'])[states]
    result[mask]=(cy+32*p0[mask])/(total+32)
    return result


def combine(parts,r,beta,lam):
    return (parts[3]+beta*((1-lam)*parts[2]+lam*r))/(parts[4]+beta)


def bits_loss(p): return float(-np.log2(p).sum())
