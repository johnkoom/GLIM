"""Sparse edge partition learner. Corpus-independent; raw identities are keys."""
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'_glim_online_radix_20261018'))
from model import Codec

EPS = 1e-4


class Features:
    def __init__(self, book, kind='NATIVE', codec_kind='GLIM'):
        self.codec = Codec(codec_kind, book)
        self.fragments = Codec('GLIM', book).fragments
        self.inverse = [{v:i for i,v in enumerate(a)} for a in self.fragments]
        self.kind = kind
        self.pair_width = {'NATIVE':58, 'SHUFFLE':58, 'FREE':4624, 'NO_BIT':0}[kind]
        self.width = 2*self.pair_width+16
        rng = np.random.default_rng(1103)
        self.perm = [rng.permutation(n) for n in (19,21,28)]

    def fields(self, value):
        raw = self.codec.fields(value)
        return tuple(self.inverse[k][v] for k,v in enumerate(raw)) if self.codec.kind=='GLIM' else raw

    def canonical(self, value):
        fields = self.fields(value)
        if self.kind=='SHUFFLE':
            fields = tuple(int(self.perm[k][v]) for k,v in enumerate(fields))
        return (self.fragments[0][fields[0]]<<37)|(self.fragments[1][fields[1]]<<23)|self.fragments[2][fields[2]]

    def category(self, value):
        if value==self.codec.start:return 4
        if value==self.codec.eos:return 3
        return value>>self.codec.payload

    def indices(self, context, target):
        out=[self.width-1]
        for k,v in enumerate((*context,target)):
            out.append(2*self.pair_width+5*k+self.category(v))
        for k,x in enumerate(context):
            if not self.codec.han(x) or not self.codec.han(target):continue
            offset=k*self.pair_width
            if self.kind in ('NATIVE','SHUFFLE'):
                diff=self.canonical(x)^self.canonical(target)
                while diff:
                    bit=diff&-diff;out.append(offset+bit.bit_length()-1);diff-=bit
            elif self.kind=='FREE':
                a,b=self.fields(x),self.fields(target)
                for i,n in enumerate((19,21,28)):
                    for j,m in enumerate((19,21,28)):
                        out.append(offset+a[i]*m+b[j]);offset+=n*m
        return out


def compile_document(text, feature, build_features=True):
    values=feature.codec.encode(text)
    contexts={}; symbols={}; edges={}; query=[]; targets=[]; writes=[]
    state=(feature.codec.start,feature.codec.start)
    for v in values:
        u=contexts.setdefault(state,len(contexts));y=symbols.setdefault(v,len(symbols))
        e=edges.setdefault((state,v),len(edges))
        query.append(u);targets.append(y);writes.append(e)
        state=(state[1],v)
    rows=[];cols=[];u=[];v=[]
    for i,(context,target) in enumerate(edges):
        ix=feature.indices(context,target) if build_features else [];rows.extend([i]*len(ix));cols.extend(ix)
        u.append(contexts[context]);v.append(symbols[target])
    f=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(edges),feature.width))
    return dict(F=f,u=np.asarray(u),v=np.asarray(v),nu=len(contexts),nv=len(symbols),
                query=query,targets=targets,writes=writes,values=values)


def read(n,rho,d,query,target,mechanism='FBF'):
    u,v=d['u'],d['v'];nu,nv=d['nu'],d['nv']
    if not n.sum():return None
    a,b=n*rho,n*(1-rho)
    ra=np.bincount(u,weights=a,minlength=nu)
    ca=np.bincount(v,weights=a,minlength=nv)
    rb=np.bincount(u,weights=b,minlength=nu)
    if mechanism in ('DIRECT','CACHE'):
        weights=b if mechanism=='DIRECT' else n
        selected=(u==query)
        if not weights[selected].sum():selected=np.ones(len(n),dtype=bool)
        total=weights[selected].sum();q=np.bincount(v,weights=weights*selected,minlength=nv)/total
        grad=(-n*selected*((v==target)-q[target])/total if mechanism=='DIRECT' else np.zeros(len(n)))
        return q,grad
    alpha=(np.bincount(v,weights=a*(u==query),minlength=nv)/ra[query] if ra[query]>0
           else np.bincount(v,weights=n,minlength=nv)/n.sum())
    reverse=np.divide(a,ca[v],out=np.zeros_like(a),where=ca[v]>0)
    forward=np.divide(b,rb[u],out=np.zeros_like(b),where=rb[u]>0)
    beta=np.bincount(u,weights=alpha[v]*reverse,minlength=nu)
    q=np.bincount(v,weights=beta[u]*forward,minlength=nv)
    k=np.bincount(u,weights=forward*(v==target),minlength=nu)
    eta=np.bincount(v,weights=reverse*k[u],minlength=nv)
    da=np.divide(alpha[v]*(k[u]-eta[v]),ca[v],out=np.zeros_like(a),where=ca[v]>0)
    if ra[query]>0:da+=(u==query)*(eta[v]-q[target])/ra[query]
    db=np.divide(beta[u]*((v==target)-k[u]),rb[u],out=np.zeros_like(b),where=rb[u]>0)
    return q,n*(da-db)


def objective(parameters,d,p0,mechanism='FBF',fixed=None,trace=False):
    if mechanism=='CACHE':
        value,gm,probs=cache_objective(parameters[-1],d,p0,trace)
        return value,np.r_[np.zeros(len(parameters)-1),gm],probs
    theta=parameters[:-1];lam=expit(parameters[-1])
    s=expit(d['F']@theta);rho=EPS+(1-2*EPS)*s
    if fixed is not None:rho=np.broadcast_to(fixed,rho.shape)
    n=np.zeros(len(d['u']));adj=np.zeros_like(n);gl=0.;loss=0.;probs=[]
    for t,(u,y,e) in enumerate(zip(d['query'],d['targets'],d['writes'])):
        answer=read(n,rho,d,u,y,mechanism)
        if answer is None:p=p0[t]
        else:
            q,dq=answer;p=(1-lam)*p0[t]+lam*q[y]
            adj-=lam*dq/(p*np.log(2))
            gl+=lam*(1-lam)*(p0[t]-q[y])/(p*np.log(2))
        loss-=np.log2(p);probs.append(float(p));n[e]+=1
    gt=np.asarray(d['F'].T@(adj*(1-2*EPS)*s*(1-s))).ravel()
    if fixed is not None:gt[:]=0
    total=len(p0)
    return loss/total,np.r_[gt,gl]/total,probs if trace else None


def cache_objective(mix_logit,d,p0,trace=False):
    """Direct O(T) raw-context cache; no feature or type computation."""
    from collections import Counter
    lam=expit(mix_logit);rows={};totals=Counter();global_counts=Counter();seen=0
    loss=0.;gradient=0.;probs=[]
    for t,(u,y) in enumerate(zip(d['query'],d['targets'])):
        if not seen:p=p0[t]
        else:
            q=rows[u][y]/totals[u] if totals[u] else global_counts[y]/seen
            p=(1-lam)*p0[t]+lam*q
            gradient+=lam*(1-lam)*(p0[t]-q)/(p*np.log(2))
        loss-=np.log2(p);probs.append(float(p))
        rows.setdefault(u,Counter())[y]+=1;totals[u]+=1;global_counts[y]+=1;seen+=1
    return loss/len(p0),gradient/len(p0),probs if trace else None
