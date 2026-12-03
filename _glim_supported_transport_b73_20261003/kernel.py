import importlib.util,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('native_b70',ROOT/'_glim_directed_transport_b70_20261003/kernel.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
Codec=old.Codec;FIELDS=old.FIELDS

class Edge:
    def __init__(self,codec,field,a,b):
        native=old.Operator(codec,field,a,b,0.);self.codec=codec;self.field=field;self.a=a;self.b=b;self.source=native.source;self.target=native.target
    def bind(self,counts,rate):
        if not math.isfinite(rate) or not 0<=rate<=.5:raise ValueError('lambda must be finite in [0,.5]')
        return FrozenEdge(self,counts,float(rate))

class FrozenEdge:
    def __init__(self,edge,counts,rate):
        self.edge=edge;self.counts=counts;self.rate=rate;self.gate=(counts[edge.target]==0);self.gate.flags.writeable=False
    def linear(self,p):
        q=np.asarray(p,dtype=float).copy();amount=self.rate*self.gate*q[self.edge.source].copy();q[self.edge.source]-=amount;q[self.edge.target]+=amount;return q
    def direction(self,p):
        q=np.zeros_like(p,dtype=float);amount=self.gate*np.asarray(p)[self.edge.source];q[self.edge.source]-=amount;q[self.edge.target]+=amount;return q
    def preimages(self,index):
        e=self.edge
        if e.codec.role(index,e.field,e.a):
            target=e.codec.replace(index,e.field,e.a,e.b);return {index:1-self.rate*(self.counts[target]==0)}
        if e.codec.role(index,e.field,e.b):return {index:1.,e.codec.replace(index,e.field,e.b,e.a):self.rate*(self.counts[index]==0)}
        return {index:1.}

class Graph:
    def __init__(self,codec,field,triple,order=0):
        if len(triple)!=3 or len(set(triple))!=3 or order not in (0,1):raise ValueError('Need three distinct roles and legal order')
        a,b,c=triple;self.edges=(Edge(codec,field,a,b),Edge(codec,field,b,c));self.order=order;self.field=field;self.triple=tuple(triple)
    def bind(self,prior_counts,rates):
        count=np.asarray(prior_counts)
        if count.dtype.kind not in 'biuf' or count.ndim!=1 or len(count)<11172 or not np.all(np.isfinite(count)) or np.any(count<0):raise ValueError('Prior counts must be nonnegative int64 integers on legal alphabet')
        # Comparing float2**63 with int64max rounds the latter UP to the same float.
        if count.dtype.kind=='f' and (np.any(count>=np.float64(2**63)) or not np.all(count==np.floor(count))):raise ValueError('Float count is outside integral int64 domain')
        if count.dtype.kind=='u' and np.any(count>=np.uint64(2**63)):raise ValueError('Unsigned count exceeds int64 domain')
        if len(rates)!=2:raise ValueError('Need two lambdas')
        snapshot=count.astype(np.int64,copy=True);snapshot.flags.writeable=False;edges=tuple(e.bind(snapshot,float(r)) for e,r in zip(self.edges,rates));return Bound(edges if self.order==0 else edges[::-1],snapshot)

class Bound:
    def __init__(self,edges,counts):self.edges=tuple(edges);self.counts=counts
    def storage(self):
        prior={id(self.counts):self.counts};gates={}
        for edge in self.edges:prior[id(edge.counts)]=edge.counts;gates[id(edge.gate)]=edge.gate
        return dict(prior_snapshot_bytes=sum(a.nbytes for a in prior.values()),prior_snapshots=len(prior),gate_arrays_bytes=sum(a.nbytes for a in gates.values()))
    def _parent(self,parent):
        p=np.asarray(parent,dtype=float)
        if p.ndim!=1 or len(p)!=len(self.counts) or not np.all(np.isfinite(p)) or np.any(p<0) or abs(float(p.sum())-1)>1e-10:raise ValueError('Need normalized nonnegative legal parent')
        return p
    def compose(self,following):
        if len(self.counts)!=len(following.counts):raise ValueError('Alphabet mismatch')
        return Bound(self.edges+following.edges,self.counts)
    def apply(self,parent,active=True):
        q=self._parent(parent).copy()
        if active:
            for e in self.edges:q=e.linear(q)
        return q
    def coefficients(self,index):
        if not isinstance(index,(int,np.integer)) or not 0<=index<len(self.counts):raise ValueError('Illegal query index')
        terms={int(index):1.}
        for edge in reversed(self.edges):
            prior={}
            for item,weight in terms.items():
                for source,value in edge.preimages(item).items():prior[source]=prior.get(source,0.)+weight*value
            terms={i:w for i,w in prior.items() if w}
        return terms
    def read(self,parent,index,active=True):
        if not isinstance(index,(int,np.integer)) or not 0<=index<len(self.counts):raise ValueError('Illegal query index')
        # Caller uses same normalized parent contract as apply; avoid O(alphabet) per Read.
        if len(parent)!=len(self.counts):raise ValueError('Alphabet mismatch')
        return float(parent[index]) if not active else math.fsum(float(parent[i])*v for i,v in self.coefficients(int(index)).items())
    def gradient(self,parent,observed_counts):
        p=self._parent(parent);observed=np.asarray(observed_counts,dtype=float)
        if observed.shape!=p.shape or np.any(observed<0) or not np.all(np.isfinite(observed)):raise ValueError('Invalid observations')
        states=[p]
        for edge in self.edges:states.append(edge.linear(states[-1]))
        take=observed>0
        if np.any(states[-1][take]<=0):raise ValueError('Observed zero-probability outcome')
        ratio=np.zeros_like(p);ratio[take]=observed[take]/states[-1][take];values=[]
        for j,edge in enumerate(self.edges):
            delta=edge.direction(states[j])
            for later in self.edges[j+1:]:delta=later.linear(delta)
            values.append(float(np.dot(ratio,delta)))
        return values
