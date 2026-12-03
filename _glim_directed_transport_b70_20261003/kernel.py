import math
from dataclasses import dataclass
import numpy as np
FIELDS=((37,58,19,588),(23,37,21,28),(0,23,28,1))

class Codec:
    def __init__(self,encoder):
        self.words=np.asarray([int(encoder(chr(0xac00+i)),2) for i in range(11172)],dtype=np.uint64);self.inverse={int(w):i for i,w in enumerate(self.words)};self.fragments=[]
        for lo,hi,size,stride in FIELDS:
            self.fragments.append(tuple((int(encoder(chr(0xac00+i*stride)),2)>>lo)&((1<<(hi-lo))-1) for i in range(size)))
    def replace(self,index,field,a,b):
        if not 0<=index<11172:return index
        lo,hi,size,stride=FIELDS[field];mask=((1<<(hi-lo))-1)<<lo;word=int(self.words[index]);fragment=(word&mask)>>lo
        if fragment!=self.fragments[field][a]:return index
        return self.inverse[(word&~mask)|(self.fragments[field][b]<<lo)]
    def role(self,index,field,value):
        if not 0<=index<11172:return False
        lo,hi,size,stride=FIELDS[field];return (int(self.words[index])>>lo)&((1<<(hi-lo))-1)==self.fragments[field][value]

class Operator:
    def __init__(self,codec,field,a,b,eta):
        if field not in range(3):raise ValueError('Unknown field')
        lo,hi,size,stride=FIELDS[field]
        if not 0<=a<size or not 0<=b<size or a==b or not math.isfinite(eta) or not 0<=eta<=.5:raise ValueError('Invalid legal directed operator')
        self.codec,self.field,self.a,self.b,self.eta=codec,field,a,b,float(eta);self.source=np.asarray([i for i in range(11172) if codec.role(i,field,a)],dtype=np.int64);self.target=np.asarray([codec.replace(int(i),field,a,b) for i in self.source],dtype=np.int64)
    def apply(self,p):
        q=np.asarray(p,dtype=float).copy();amount=self.eta*q[self.source].copy();q[self.source]-=amount;q[self.target]+=amount;return q
    def direction(self,p):
        delta=np.zeros_like(p,dtype=float);delta[self.source]-=p[self.source];delta[self.target]+=p[self.source];return delta
    def preimages(self,index):
        if self.codec.role(index,self.field,self.a):return {index:1-self.eta}
        if self.codec.role(index,self.field,self.b):return {index:1.,self.codec.replace(index,self.field,self.b,self.a):self.eta}
        return {index:1.}

class Program:
    def __init__(self,operators):self.operators=tuple(operators)
    def compose(self,following):return Program(self.operators+following.operators)
    def apply(self,p,active=True):
        q=np.asarray(p,dtype=float).copy()
        if active:
            for operator in self.operators:q=operator.apply(q)
        return q
    def coefficients(self,index):
        terms={index:1.}
        for operator in reversed(self.operators):
            prior={}
            for item,weight in terms.items():
                for source,amount in operator.preimages(item).items():prior[source]=prior.get(source,0.)+weight*amount
            terms={i:w for i,w in prior.items() if w}
        return terms
    def read(self,parent,index,active=True):
        if not active:return float(parent[index])
        return math.fsum(float(parent[i])*w for i,w in self.coefficients(index).items())
    def gradient(self,parent,counts):
        states=[np.asarray(parent,dtype=float)]
        for operator in self.operators:states.append(operator.apply(states[-1]))
        take=np.asarray(counts)>0;ratio=np.zeros_like(parent,dtype=float);ratio[take]=np.asarray(counts)[take]/states[-1][take];out=[]
        for j,operator in enumerate(self.operators):
            delta=operator.direction(states[j])
            for downstream in self.operators[j+1:]:delta=downstream.apply(delta)
            out.append(float(np.sum(ratio*delta)))
        return out
