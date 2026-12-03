"""Matched counters; shared versus context-local evidence and loss accounting."""
import json
import math
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PARENT=ROOT/'_glim_context_routes_20260919'
KINDS=('OLD','EXPLICIT','EVIDENCE')
REPS=('TRUE','SHUFFLE','TOKEN')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sigmoid(x):
    if x<0:
        e=math.exp(x)
        return e/(1+e)
    return 1/(1+math.exp(-x))


def score_from_odds(row):
    return sum(1-(max(v,0)+math.log1p(math.exp(-abs(v))))/math.log(2) for v in row)


def best(xs):
    k,value=-1,0.
    for i,x in enumerate(xs):
        if x<value-1e-9:
            k,value=i,x
    return k


def deep(value,seen=None):
    if seen is None:seen=set()
    if id(value) in seen:return 0
    seen.add(id(value));total=sys.getsizeof(value)
    if isinstance(value,dict):
        total+=sum(deep(k,seen)+deep(v,seen) for k,v in value.items())
    elif isinstance(value,(tuple,list)):
        total+=sum(deep(v,seen) for v in value)
    elif hasattr(value,'__dict__'):
        total+=deep(value.__dict__,seen)
    return total


def inputs(lock):
    fit=[json.loads(s) for s in (PARENT/'FIT.jsonl').read_text(encoding='utf8').splitlines()]
    rank={doc:i for i,doc in enumerate(lock['warm_documents'])}
    warm=sorted((r for r in fit if r['document_id'] in rank),key=lambda r:rank[r['document_id']])
    test=[json.loads(s) for s in (PARENT/'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    raw=[];starts={}
    def append(records,is_test):
        previous=None
        for r in records:
            doc=r['document_id']
            if is_test and doc!=previous:starts[len(raw)]=doc
            previous=doc
            h=(-2,-1)
            for y in [*map(ord,r['text']),0x110000]:
                raw.append((h,y));h=(h[1],y)
    append(warm,False);nwarm=len(raw);append(test,True)
    assert (nwarm,len(raw),len(starts))==(32633,49206,17)
    return raw,nwarm,starts


class Codec:
    def __init__(self,lock,rep):
        self.rep=rep
        self.keys=sorted({(p,b) for pair in lock['pairs'] for p,b in enumerate(pair)})
        index={key:i for i,key in enumerate(self.keys)}
        self.pairs=[(index[0,a],index[1,b]) for a,b in lock['pairs']]
        self.codes={};self.table=[]
        bits=sorted({b for _,b in self.keys});bid={b:i for i,b in enumerate(bits)}
        self.indices=[(p,bid[b]) for p,b in self.keys]
        if rep=='TOKEN':
            values=[lock['true_codes'][str(c)] for c in range(0xac00,0xd7a4)]
            self.table=[bytes((v>>b)&1 for b in bits) for v in values]
        else:
            source=lock['true_codes' if rep=='TRUE' else 'shuffle_codes']
            self.codes={int(c):v for c,v in source.items()}

    def encode(self,raw):
        out=[]
        for h,y in raw:
            if all(0xac00<=c<=0xd7a3 for c in h):
                if self.rep=='TOKEN':
                    z=(self.table[h[0]-0xac00],self.table[h[1]-0xac00])
                    fv=tuple(z[p][b] for p,b in self.indices)
                else:
                    z=(self.codes[h[0]],self.codes[h[1]])
                    fv=tuple((z[p]>>b)&1 for p,b in self.keys)
                branches=tuple(2*fv[a]+fv[b] for a,b in self.pairs)
            else:branches=None
            out.append((h,y,branches))
        return out


class Learner:
    def __init__(self,kind):
        self.kind=kind
        self.c0={};self.c1={};self.c2={};self.n0=0;self.n1={};self.n2={}
        self.hh={};self.nh=0
        self.cs=[[{} for _ in range(4)] for _ in range(64)]
        self.ns=[[0]*4 for _ in range(64)]
        self.odds=[[0.]*4 for _ in range(64)] if kind=='OLD' else None
        self.evidence=[[[0.]*4 for _ in range(64)] for _ in range(4)] if kind!='OLD' else None
        self.context_scores=[[0.]*64 for _ in range(4)] if kind!='EVIDENCE' else None

    def scores(self):
        if self.kind=='EVIDENCE':
            return [[score_from_odds(v) for v in rows] for rows in self.evidence]
        return self.context_scores

    def choose(self):
        return [best(v) for v in self.scores()]

    def step(self,h,y,branches,choices):
        p0=(self.c0.get(y,0)+8/1112065)/(self.n0+8)
        p1=(self.c1.get(h[1],{}).get(y,0)+16*p0)/(self.n1.get(h[1],0)+16)
        count=self.c2.get(h,{}).get(y,0);den=self.n2.get(h,0)+64
        base=(count+64*p1)/den;selected=base
        if branches is not None:
            g=branches[0];chosen=choices[g]
            prior=(self.hh.get(y,0)+32*p0)/(self.nh+32)
            use_evidence=self.kind=='EVIDENCE'
            L=self.odds if self.kind=='OLD' else self.evidence[g]
            score=None if use_evidence else self.context_scores[g]
            for j,b in enumerate(branches):
                row=self.cs[j][b]
                rel=(row.get(y,0)+32*prior)/(self.ns[j][b]+32)
                q=(count+64*(.75*p1+.25*rel))/den
                if not use_evidence or j==chosen:
                    w=sigmoid(L[j][b]);p=(1-w)*base+w*q
                    if j==chosen:selected=p
                    if not use_evidence:score[j]+=math.log2(base/p)
                L[j][b]+=math.log(q/base)
                row[y]=row.get(y,0)+1;self.ns[j][b]+=1
            self.hh[y]=self.hh.get(y,0)+1;self.nh+=1
        self.c0[y]=self.c0.get(y,0)+1
        if h[1] not in self.c1:self.c1[h[1]]={}
        one=self.c1[h[1]];one[y]=one.get(y,0)+1
        if h not in self.c2:self.c2[h]={}
        two=self.c2[h];two[y]=two.get(y,0)+1
        self.n0+=1;self.n1[h[1]]=self.n1.get(h[1],0)+1;self.n2[h]=self.n2.get(h,0)+1
        return selected

    def snapshot(self):
        return dict(global_counts=self.c0,one={str(k):v for k,v in self.c1.items()},
            two={f'{h[0]},{h[1]}':v for h,v in self.c2.items()},hh=self.hh,groups=self.cs,
            group_totals=self.ns,odds=self.odds,evidence=self.evidence,
            context_scores=self.context_scores,derived_scores=self.scores(),events=self.n0)


def train(model,data,nwarm,starts,on_warm=None):
    route=[-1]*4;choices=[];probabilities=[];docs={};doc=None
    for i,(h,y,branches) in enumerate(data):
        if i==nwarm and on_warm is not None:on_warm(model)
        if i in starts:
            doc=starts[i];route=model.choose()
            choices.append(dict(doc=doc,prior_events=i,choices=route[:]))
            docs[doc]=dict(raw_bits=0.,eos_bits=0.,raw_count=0,eos_count=0)
        probability=model.step(h,y,branches,route)
        if i>=nwarm:
            probabilities.append(probability)
            prefix='eos' if y==0x110000 else 'raw'
            docs[doc][prefix+'_bits']-=math.log2(probability)
            docs[doc][prefix+'_count']+=1
    raw_bits=sum(v['raw_bits'] for v in docs.values());eos_bits=sum(v['eos_bits'] for v in docs.values())
    raw_count=sum(v['raw_count'] for v in docs.values());eos_count=sum(v['eos_count'] for v in docs.values())
    assert (raw_count,eos_count)==(16427,146)
    return dict(choices=choices,probabilities=probabilities,documents=docs,raw_bpc=raw_bits/raw_count,
                raw_bits=raw_bits,eos_bits=eos_bits,total_bits=raw_bits+eos_bits,
                all_event_bits_per_event=(raw_bits+eos_bits)/(raw_count+eos_count))
