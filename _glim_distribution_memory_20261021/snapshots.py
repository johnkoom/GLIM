"""Exact full-Han snapshots of the frozen recurrent LM, with bounded memory.

No input data, training, or experiments are loaded on import.
"""
import sys,math
from pathlib import Path
from collections import OrderedDict
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
from belief import FrozenBelief,sigmoid,M,ALPHAS

SHAPE=(19,21,28)

class Donor:
    def __init__(self,probability,anchor,position,observed=None):
        p=np.asarray(probability,dtype=np.float64).reshape(SHAPE)
        assert np.all(p>=0) and abs(float(p.sum())-1)<1e-10
        self.anchor=anchor;self.position=position;self.observed=observed
        self.projections={}
        for mask in range(8):
            axes=tuple(f for f in range(3) if mask&(1<<f))
            value=p.sum(axis=axes) if axes else p.copy()
            value=np.array(value,copy=True);value.flags.writeable=False
            self.projections[mask]=value

    def probability(self,fields,anchor_fields,mask):
        for f in range(3):
            if mask&(1<<f) and fields[f]!=anchor_fields[f]:return 0.
        free=tuple(fields[f] for f in range(3) if not mask&(1<<f))
        return float(self.projections[mask][free])

    @property
    def array_bytes(self):return sum(p.nbytes for p in self.projections.values())

class SnapshotEngine:
    def __init__(self,book,saved,kind='GLIM',dense_row_cache=64):
        self.base=FrozenBelief(book,kind,saved,'EXACT_ACTIVE')
        self.codec=self.base.codec
        self.field_inverse=[{v:i for i,v in enumerate(values)} for values in self.base.component_values]
        self.legal=np.asarray(self.codec.encode(''.join(chr(i) for i in range(0xac00,0xd7a4)))[:-1],dtype=np.uint64)
        self.ordinal={int(value):i for i,value in enumerate(self.legal)}
        self.route_grid=np.zeros((28,*SHAPE),dtype=np.float64)
        for s,(counts,total,cs,cvs) in enumerate(self.base.routes):
            for value,n in counts.items():self.route_grid[s].flat[self.ordinal[value]]=n
        self.route_c=self.route_grid.sum(axis=(2,3));self.route_cv=self.route_grid.sum(axis=3)
        self.route_n=self.route_grid.sum(axis=(1,2,3))
        self.row_cache=OrderedDict();self.row_limit=dense_row_cache
        self.route_cache={};self.reset()

    def reset(self):
        self.parent_state=self.codec.initial()
        self.older=self.last=self.base.gate_observation(None)
        self.state=np.zeros(29);self.state[0]=1.
        self.position=0;self.previous=None;self.previous_previous=None;self.anchor=None
        self.memory=[];self.pending=None
        self.route_cache.clear()
        self.diagnostic={'route_lookups':0,'route_cache_hits':0,'route_computations':0}
        self.snapshots=0

    def fields(self,value):return tuple(self.field_inverse[f][v] for f,v in enumerate(self.codec.fields(value)))

    def eligible(self):
        return self.previous is not None and self.previous_previous is not None and not self.codec.han(self.previous) and self.codec.han(self.previous_previous)

    def read_gate(self):return sigmoid(self.base.read_bias+self.last[0]+self.older[1])

    def parent_grid(self):
        p=np.full(SHAPE,1/M,dtype=float);h=11172/M
        for key in self.codec.keys(self.parent_state):
            row=self.base.parents.get(key)
            if row is None or not row[1]:continue
            counts,total,nh,cs,cvs=row;alpha=ALPHAS[key[0]];den=total+alpha
            if key in self.row_cache:
                grid=self.row_cache.pop(key);self.row_cache[key]=grid
            else:
                grid=np.zeros(SHAPE,dtype=float)
                for value,n in counts.items():
                    if self.codec.han(value):grid.flat[self.ordinal[value]]=n
                if self.row_limit:
                    self.row_cache[key]=grid
                    while len(self.row_cache)>self.row_limit:self.row_cache.popitem(last=False)
            p*=alpha/den;p+=grid/den;h=(nh+alpha*h)/den
        assert abs(float(p.sum())-h)<1e-11
        return p,h

    def full_han(self):
        p,h=self.parent_grid();mc=p.sum(axis=(1,2));mcv=p.sum(axis=2)
        result=self.state[0]*p
        for s in range(1,29):
            if self.state[s]==0:continue
            n=self.route_n[s-1]
            if not n:result+=self.state[s]*p;continue
            nc=self.route_c[s-1];ncv=self.route_cv[s-1];counts=self.route_grid[s-1]
            pc=(nc+64*mc/h)/(n+64)
            pv=(ncv+64*mcv/mc[:,None])/(nc[:,None]+64)
            pt=(counts+64*p/mcv[:,:,None])/(ncv[:,:,None]+64)
            result+=self.state[s]*h*pc[:,None,None]*pv[:,:,None]*pt
        read=self.read_gate();result=read*p+(1-read)*result
        assert np.all(result>0) and abs(float(result.sum())-h)<1e-10
        return result,h

    def probability(self,y):
        marginal=self.base.parent(self.parent_state,y);read=self.read_gate()
        emissions=np.asarray([read*marginal[0]+(1-read)*self.base.route(y,marginal,s,self.route_cache,self.diagnostic) for s in range(29)])
        return float(self.state@emissions),emissions,marginal[1]

    def begin_snapshot(self):
        """Called before target observation; snapshot is not visible in memory."""
        assert self.pending is None
        if not self.eligible():return None
        probability,h=self.full_han()
        self.pending=Donor(probability/h,self.anchor,self.position)
        self.snapshots+=1
        return self.pending

    def observe(self,y):
        """Predict, then update the original LM, then publish the old snapshot."""
        q,emissions,h=self.probability(y);posterior=self.state*emissions/q
        observed=self.base.gate_observation(y)
        if self.codec.han(y):
            write=sigmoid(self.base.write_bias+observed[2]+self.last[3]+self.older[4])
            source=self.base.source_for_t[self.codec.fields(y)[2]]
            posterior*=1-write;posterior[source]+=write
        assert abs(float(posterior.sum())-1)<1e-10
        self.state=posterior;self.older,self.last=self.last,observed
        self.parent_state=self.codec.advance(self.parent_state,y)
        if self.pending is not None:
            self.pending.observed=y
            self.memory.append(self.pending);self.memory=self.memory[-16:];self.pending=None
        if self.codec.han(y):self.anchor=y
        self.previous_previous,self.previous=self.previous,y;self.position+=1
        return q

    def clear_route_cache(self):
        # Old entries are memoized pure emissions and have no effect on state.
        self.route_cache.clear()
