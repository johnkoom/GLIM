"""Independent audit aggregation: share only identical N and observed sums."""
import numpy as np

def paired_moments(first,second,groups):
    assert first['n']==second['n']==len(groups) and len(first['info'])==len(second['info'])
    Q=len(first['info']); N=np.zeros((4,Q),dtype=np.int64); observed=np.zeros((4,Q)); G=[np.zeros((4,Q)),np.zeros((4,Q))]; H=[np.zeros((4,Q)),np.zeros((4,Q))]
    for j,(a,b) in enumerate(zip(first['info'],second['info'])):
        assert np.array_equal(a['rows'],b['rows']) and np.array_equal(a['t'],b['t'])
        c=groups[a['rows']]; N[:,j]=np.bincount(c,minlength=4); observed[:,j]=np.bincount(c,weights=a['t'],minlength=4)
        for k,info in enumerate((a,b)):
            predicted=np.bincount(c,weights=info['b'],minlength=4); squared=np.bincount(c,weights=info['b']**2,minlength=4)
            G[k][:,j]=observed[:,j]-predicted; H[k][:,j]=predicted-squared
    return [(N,G[k],H[k]) for k in (0,1)]

class PairCache:
    def __init__(self,fallback): self.fallback=fallback; self.registered={}; self.cache={}; self.scope=None; self.computations=0; self.hits=0
    def register(self,pair):
        self.registered[id(pair['IN'])]=(pair,0); self.registered[id(pair['OUT'])]=(pair,1)
    def reset(self,scope):
        if scope!=self.scope: self.cache.clear(); self.scope=scope
    def moment(self,R,groups):
        found=self.registered.get(id(R))
        if found is None: return self.fallback(R,groups)
        pair,index=found; key=(id(pair),groups.tobytes())
        if key not in self.cache:
            self.cache[key]=paired_moments(pair['IN'],pair['OUT'],groups); self.computations+=1
        else: self.hits+=1
        return self.cache[key][index]
