"""Independent raw-source features, normalization and online update for audit.

Shares the frozen scalar prior implementation, but no production Stream,
Features, DirectCache, SnapshotEngine or state.distribution methods.
"""
import sys,math
from pathlib import Path
from collections import Counter,defaultdict,OrderedDict
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
from belief import FrozenBelief,ALPHAS,M,sigmoid


def labels(book,mode):
    if mode=='JAMO':
        values=np.zeros((11172,68))
        for i in range(11172):
            for j in (i//588,19+(i//28)%21,40+i%28):values[i,j]=1.
    elif mode=='INTEGER':
        values=np.array([[float(bool(i&(1<<b))) for b in range(14)] for i in range(11172)])
    elif mode=='HAN_MASS':values=np.ones((11172,1))
    else:
        ids=list(range(11172))
        if mode=='SHUFFLE':
            rng=np.random.default_rng(1103);c,v,t=[rng.permutation(n) for n in (19,21,28)]
            ids=[int(c[i//588])*588+int(v[(i//28)%21])*28+int(t[i%28]) for i in ids]
        values=np.array([[float(bool(int(book['native58'][i])&(1<<b))) for b in range(58)] for i in ids])
    return values/math.sqrt(math.fsum(float(row@row) for row in values)/11172)


def context(past,label,mode):
    if mode in ('OUTPUT_ONLY','HAN_MASS'):return np.ones(1)
    width=max(21,label.shape[1]);rows=[]
    for cp in past:
        out=np.zeros(width+5)
        if cp is None:category=4
        elif cp==0x110000:category=3
        elif 0xac00<=cp<=0xd7a3:
            category=0;out[:label.shape[1]]=label[cp-0xac00]
        else:
            category=2 if chr(cp).isspace() else 1
            out[:21]=[float(bool(cp&(1<<b)))/math.sqrt(10.5) for b in range(21)]
        out[width+category]=1.;rows.extend(out)
    return np.asarray([*rows,1.])


class Prior:
    def __init__(self,book,saved):
        self.model=FrozenBelief(book,'GLIM',saved,'DENSE');self.codec=self.model.codec
        self.legal=list(map(int,self.codec.encode(''.join(chr(0xac00+i) for i in range(11172)))[:-1]))
        self.ordinal={x:i for i,x in enumerate(self.legal)}
        self.rows=OrderedDict();self.routes=[]
        for counts,total,_,_ in self.model.routes:
            vector=np.asarray([counts.get(y,0) for y in self.legal],dtype=float).reshape(19,21,28)
            self.routes.append((vector,total))
        self.state=np.r_[1.,np.zeros(28)];self.parent_state=self.codec.initial()
        self.last=self.older=self.model.gate_observation(None)

    def predict(self,actual):
        model=self.model;p=np.full((19,21,28),1/M)
        for key in self.codec.keys(self.parent_state):
            row=model.parents.get(key)
            if row is None or row[1]==0:continue
            counts,total,*_=row
            if key not in self.rows:
                self.rows[key]=np.asarray([counts.get(y,0) for y in self.legal],dtype=float).reshape(19,21,28)
                if len(self.rows)>64:self.rows.popitem(last=False)
            else:self.rows.move_to_end(key)
            alpha=ALPHAS[key[0]];p=(self.rows[key]+alpha*p)/(total+alpha)
        h=float(p.sum());pc=p.sum(axis=(1,2));pcv=p.sum(axis=2)
        mix=self.state[0]*p
        for k,(count,total) in enumerate(self.routes):
            if not total:component=p
            else:
                nc=count.sum(axis=(1,2));ncv=count.sum(axis=2)
                a=(nc+64*pc/h)/(total+64)
                b=(ncv+64*pcv/pc[:,None])/(nc[:,None]+64)
                d=(count+64*p/pcv[:,:,None])/(ncv[:,:,None]+64)
                component=h*a[:,None,None]*b[:,:,None]*d
            mix+=self.state[k+1]*component
        read=sigmoid(model.read_bias+self.last[0]+self.older[1]);dense=read*p+(1-read)*mix
        marginal=model.parent(self.parent_state,actual);emissions=[]
        for k in range(29):
            if not k or not self.codec.han(actual):q=marginal[0]
            else:
                counts,total,cs,cvs=model.routes[k-1]
                if not total:q=marginal[0]
                else:
                    c,v,_=self.codec.fields(actual);p0,mh,mc,mcv=marginal
                    q=mh*(cs[c]+64*mc/mh)/(total+64)*(cvs[c,v]+64*mcv/mc)/(cs[c]+64)*(counts.get(actual,0)+64*p0/mcv)/(cvs[c,v]+64)
            emissions.append(read*marginal[0]+(1-read)*q)
        emissions=np.asarray(emissions);actual_p=float(self.state@emissions)
        if self.codec.han(actual):assert abs(dense.ravel()[self.ordinal[actual]]-actual_p)<1e-12
        assert abs(float(dense.sum())-h)<1e-11
        return dense.ravel(),actual_p,emissions

    def observe(self,actual,actual_p,emissions):
        model=self.model;posterior=self.state*emissions/actual_p
        observed=model.gate_observation(actual)
        if self.codec.han(actual):
            write=sigmoid(model.write_bias+observed[2]+self.last[3]+self.older[4])
            posterior*=1-write;posterior[model.source_for_t[self.codec.fields(actual)[2]]]+=write
        self.state=posterior;self.older,self.last=self.last,observed
        self.parent_state=self.codec.advance(self.parent_state,actual)


def document(book,saved,text,modes,eta,lam,log_scores=False):
    prior=Prior(book,saved);ls={m:labels(book,m) for m in modes}
    weights={m:np.zeros((x.shape[1],len(context([None,None],x,m)))) for m,x in ls.items()}
    counts=defaultdict(Counter);global_counts=Counter();past=[None,None];result=[]
    encoded=prior.codec.encode(text)
    for scalar,value in zip([*map(ord,text),0x110000],encoded):
        dense,p0,emissions=prior.predict(value);row=counts.get(tuple(past)) or global_counts
        if row:
            n=sum(row.values());base=(1-lam)*dense.copy()
            for cp,count in row.items():
                if 0xac00<=cp<=0xd7a3:base[cp-0xac00]+=lam*count/n
            actual=(1-lam)*p0+lam*row.get(scalar,0)/n
        else:base=dense.copy();actual=p0
        outside=1-float(base.sum());assert outside>0 and np.all(base>0)
        scores={'BASE':math.log(p0) if log_scores else p0,'CACHE':math.log(actual) if log_scores else actual}
        for mode,label in ls.items():
            phi=context(past,label,mode);energy=label.dot(weights[mode].dot(phi))
            shift=max(0.,float(energy.max()));terms=base*np.exp(energy-shift)
            z=math.fsum(terms)+outside*math.exp(-shift)
            target=label[scalar-0xac00] if 0xac00<=scalar<=0xd7a3 else np.zeros(label.shape[1])
            e=float(target@weights[mode]@phi)
            logscore=math.log(actual)+e-shift-math.log(z)
            assert math.isfinite(logscore) and logscore<=1e-12
            score=logscore if log_scores else math.exp(logscore)
            expectation=label.T.dot(terms/z)
            residual=target if mode=='OUTER_ONLY' else target-expectation
            weights[mode]+=eta[mode]*np.multiply.outer(residual,phi)/(1+sum(float(x*x) for x in phi))
            scores[mode]=score
        result.append(scores)
        counts[tuple(past)][scalar]+=1;global_counts[scalar]+=1;past=[past[1],scalar]
        prior.observe(value,p0,emissions)
    return result,weights
