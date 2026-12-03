"""Shared whole-raw stream for likelihood adaptation and explicit controls."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.special import expit
from state import distribution
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'_glim_distribution_memory_20261021'))
from snapshots import SnapshotEngine

MODES=('NATIVE','SHUFFLE','JAMO','INTEGER','OUTPUT_ONLY','HAN_MASS','OUTER_ONLY')

class Features:
    def __init__(self,book,mode,codec):
        assert mode in MODES
        self.mode=mode;self.codec=codec;self.book=book
        native=np.asarray([[(code>>bit)&1 for bit in range(58)] for code in book['native58']],dtype=float)
        permutation=np.random.default_rng(1103)
        perms=[permutation.permutation(n) for n in (19,21,28)]
        if mode=='SHUFFLE':
            order=[int(perms[0][i//588])*588+int(perms[1][(i//28)%21])*28+int(perms[2][i%28]) for i in range(11172)]
            labels=native[order]
        elif mode=='JAMO':
            labels=np.zeros((11172,68))
            for i in range(11172):labels[i,[i//588,19+(i//28)%21,40+i%28]]=1
        elif mode=='INTEGER':labels=np.asarray([[(i>>bit)&1 for bit in range(14)] for i in range(11172)],dtype=float)
        elif mode=='HAN_MASS':labels=np.ones((11172,1))
        else:labels=native
        # Fixed legal-code RMS; uses neither training nor evaluation text.
        self.scale=float(np.sqrt(np.mean(np.sum(labels**2,axis=1))))
        self.psi=np.vstack((labels/self.scale,np.zeros(labels.shape[1])))
        self.key_width=max(21,labels.shape[1]);self.block=self.key_width+5
        self.width=1 if mode in ('OUTPUT_ONLY','HAN_MASS') else 2*self.block+1
        self.inverse=[{v:i for i,v in enumerate(a)} for a in codec.fragments] if codec.kind=='GLIM' else None
        self.cache={}

    def ordinal(self,value):
        fields=self.codec.fields(value)
        if self.inverse:fields=tuple(self.inverse[k][v] for k,v in enumerate(fields))
        return fields[0]*588+fields[1]*28+fields[2]

    def key(self,value):
        if value in self.cache:return self.cache[value]
        key=np.zeros(self.block)
        if value==self.codec.start:category=4
        elif value==self.codec.eos:category=3
        elif self.codec.han(value):
            category=0;row=self.psi[self.ordinal(value)];key[:len(row)]=row
        else:
            category=value>>self.codec.payload;scalar=value&((1<<self.codec.payload)-1)
            key[:21]=[(scalar>>bit)&1 for bit in range(21)]
            key[:21]/=np.sqrt(10.5)
        key[self.key_width+category]=1
        self.cache[value]=key
        return key

    def context(self,past):
        if self.width==1:return np.ones(1)
        return np.r_[self.key(past[0]),self.key(past[1]),1.]


class DirectCache:
    def __init__(self,codec,lam):
        self.codec=codec;self.lam=float(lam);self.rows=defaultdict(Counter);self.global_counts=Counter();self.past=(codec.start,codec.start)
        self.ordinal={code:i for i,code in enumerate(codec.encode(''.join(chr(0xac00+i) for i in range(11172)))[:-1])}

    def base(self,grid,h,target,p0):
        if not self.global_counts:return grid.ravel().copy(),float(p0)
        row=self.rows.get(self.past) or self.global_counts;total=sum(row.values());extra=np.zeros(11172)
        for y,count in row.items():
            if self.codec.han(y):extra[self.ordinal[y]]=count/total
        dense=(1-self.lam)*grid.ravel()+self.lam*extra
        actual=(1-self.lam)*p0+self.lam*row.get(target,0)/total
        return dense,float(actual)

    def observe(self,value):
        self.rows[self.past][value]+=1;self.global_counts[value]+=1
        self.past=(self.past[1],value)


class Stream:
    def __init__(self,book,saved,modes,eta,cache_lambda,codec='GLIM'):
        self.book=book;self.saved=saved;self.modes=tuple(modes)
        self.eta={m:float(eta[m]) for m in modes} if isinstance(eta,dict) else {m:float(eta) for m in modes}
        assert all(np.isfinite(v) and v>=0 for v in self.eta.values())
        self.cache_lambda=float(cache_lambda)
        self.engine=SnapshotEngine(book,saved,codec);self.codec_kind=codec
        self.features={m:Features(book,m,self.engine.codec) for m in modes}
        self.reset()

    def reset(self):
        self.engine.reset();codec=self.engine.codec
        self.cache=DirectCache(codec,self.cache_lambda);self.past=[codec.start,codec.start]
        self.weights={m:np.zeros((f.psi.shape[1],f.width)) for m,f in self.features.items()}

    def step(self,y):
        grid,h=self.engine.full_han();p0,_,_=self.engine.probability(y)
        dense,actual=self.cache.base(grid,h,y,p0)
        base=np.r_[dense,1-float(dense.sum())]
        assert np.all(base>0)
        index=self.cache.ordinal[y] if self.engine.codec.han(y) else 11172
        scores={'BASE':float(p0),'CACHE':actual};logs={'BASE':float(np.log(p0)),'CACHE':float(np.log(actual))};prepared={}
        for mode,f in self.features.items():
            phi=f.context(self.past);p,mean,logp=distribution(self.weights[mode],phi,f.psi,base)
            logactual=float(logp[index]) if index<11172 else float(logp[-1]+np.log(actual)-np.log(base[-1]))
            assert np.isfinite(logactual) and logactual<=1e-12
            logs[mode]=logactual;scores[mode]=float(np.exp(logactual))
            residual=f.psi[index] if mode=='OUTER_ONLY' else f.psi[index]-mean
            prepared[mode]=self.weights[mode]+self.eta[mode]*np.outer(residual,phi)/(1+float(phi@phi))
        self.weights=prepared
        assert abs(self.engine.observe(y)-p0)<1e-15
        self.cache.observe(y);self.past=[self.past[1],y]
        self.last_log_scores=logs
        return scores

    def document(self,text,log_scores=False):
        self.reset();rows=[]
        for y in self.engine.codec.encode(text):
            scores=self.step(y);rows.append(dict(self.last_log_scores) if log_scores else scores)
        return rows

    def model(self):
        return {'version':2,'modes':list(self.modes),'eta':dict(self.eta),'cache_lambda':self.cache_lambda,
                'codec':self.codec_kind,'context':2,'normalization':'legal_code_rms',
                'book_hash':hashlib.sha256(json.dumps(self.book,sort_keys=True).encode()).hexdigest()}
