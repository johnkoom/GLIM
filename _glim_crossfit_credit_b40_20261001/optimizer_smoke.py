"""No natural input. Check paired audit moments on finite masked fixtures."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json
from pathlib import Path
import numpy as np
from fast_moments import paired_moments,PairCache
HERE=Path(__file__).resolve().parent

def reference(R,groups):
    N=np.zeros((4,len(R['info'])),dtype=np.int64); G=np.zeros_like(N,dtype=float); H=np.zeros_like(G)
    for j,info in enumerate(R['info']):
        for group in range(4):
            keep=groups[info['rows']]==group; b=info['b'][keep]; t=info['t'][keep]
            N[group,j]=int(keep.sum()); G[group,j]=float((t-b).sum()); H[group,j]=float((b*(1-b)).sum())
    return N,G,H

def main():
    rng=np.random.default_rng(4040); n=4096; groups=rng.integers(0,4,n,dtype=np.uint8); pair={p:dict(n=n,info=[]) for p in ('IN','OUT')}
    for j in range(6):
        rows=np.flatnonzero(rng.random(n)<(.15+j*.1)); t=rng.integers(0,2,len(rows)).astype(float)
        for p in pair: pair[p]['info'].append(dict(rows=rows,t=t,b=rng.uniform(.01,.99,len(rows))))
    result=paired_moments(pair['IN'],pair['OUT'],groups); max_error=0.
    for p,v in zip(pair,result):
        independent=reference(pair[p],groups); assert np.array_equal(v[0],independent[0])
        for a,b in zip(v[1:],independent[1:]):
            error=float(np.max(np.abs(a-b))); max_error=max(max_error,error); assert error<1e-10
    memo=PairCache(reference); memo.register(pair)
    for p,v in zip(pair,result): assert all(np.array_equal(a,b) for a,b in zip(memo.moment(pair[p],groups),v))
    assert memo.computations==1 and memo.hits==1
    # Full group bytes are keys: changing one source bit cannot reuse old moments.
    changed=groups.copy(); changed[0]^=1; memo.moment(pair['IN'],changed); assert memo.computations==2
    memo.reset('next-source'); assert not memo.cache
    wrong=dict(n=n,info=list(pair['OUT']['info'])); wrong['info'][0]=dict(wrong['info'][0]); wrong['info'][0]['t']=1-wrong['info'][0]['t']
    try: paired_moments(pair['IN'],wrong,groups)
    except AssertionError: pass
    else: raise AssertionError('Different target observations must not be shared')
    out=dict(status='PASS',natural_input_used=False,masked_queries=6,max_independent_moment_error=max_error,one_pair_computation_for_two_protocols=True,changed_source_not_aliased=True,mismatched_observation_rejected=True)
    (HERE/'OPTIMIZER_SMOKE.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
