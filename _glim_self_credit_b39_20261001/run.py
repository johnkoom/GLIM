"""Readonly self-exclusion influence on the fixed B38 innerFIT credit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
core=module('b38_core',ROOT/'_glim_internal_read_b38_20261001/core.py')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fixtures():
    prior=Fraction(1,2); alpha=Fraction(1,9)
    full=(1+alpha*prior)/(1+alpha); minus=prior
    assert (1-full)/(1-minus)==Fraction(1,10)
    assert sum(Fraction(t)-Fraction(50-t,99) for t in (0,1))==0
    # Independent, calibrated point parent yields no residual in expectation.
    assert sum(weight*(t-Fraction(3,4)) for t,weight in ((0,Fraction(1,4)),(1,Fraction(3,4))))==0
    return dict(status='PASS',memory_attenuation_ratio=float((1-full)/(1-minus)),balanced_NULL_G=0,independent_correct_parent_expected_G=0)
def removed_mass(parent,data,rows,ids):
    nodes=parent.codec.nodes[ids]; lo,hi=nodes[:,0],nodes[:,1]
    ranks=core.target_rank(data['y'][rows],parent.codec)
    remove=((ranks[:,None]>=lo)&(ranks[:,None]<hi)).astype(np.int64)
    out=np.tile((hi-lo)*core.old.UNIFORM,(len(rows),1))
    for n,alpha in zip(core.bridge.NAMES,core.bridge.ALPHA):
        table=parent.tables[n]; address=np.zeros(len(rows),dtype=np.uint64) if n=='U' else core.old.addresses(data,n)[rows]
        ix=np.searchsorted(table.address,address); assert np.all(ix<len(table.address)) and np.array_equal(table.address[ix],address)
        counts=parent.index[n].query(ix[:,None],lo[None,:],hi[None,:]); total=table.total[ix]
        assert np.all(counts>=remove) and np.all(total>=1)
        # Every input row is active innerFIT and was inserted once at every level.
        out=(counts-remove+alpha*out)/(total[:,None]-1+alpha)
    assert np.all(out>0); return out
def describe(v):
    return dict(n=len(v),mean=float(v.mean()),quantiles=np.quantile(v,[0,.1,.5,.9,1]).tolist())
def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    proof=fixtures(); original=ROOT/'_glim_internal_read_b38_20261001'; result=json.loads((original/'RESULT.json').read_text(encoding='utf8'))
    data,words,meta=core.old.dataset(); assert meta==result['metadata']
    train=np.flatnonzero(np.isin(data['doc'],result['inner_fit_doc_indices'])); rows=train[data['q'][train]>=0]
    archive=np.load(original/'TABLES_INNER.npz',allow_pickle=False); tables={}
    for n in core.bridge.NAMES:
        t=core.old.Table.__new__(core.old.Table)
        for f in ('address','total','key','count'): setattr(t,f,archive[n+'_'+f])
        tables[n]=t
    codec=core.codec_load(); parent=core.PrefixParent(tables,codec); pool=result['output_pool']; full=core.relations(data,rows,parent,pool); minus=dict(n=len(rows),info=[]); arrays={}; proportions=[]; deltas=[]
    for j,(ni,s) in enumerate(zip(pool,full['info'])):
        dr=rows[s['rows']]; mass=removed_mass(parent,data,dr,list(map(int,codec.nodes[ni,[3,4]]))); b=mass[:,1]/mass.sum(axis=1); t=s['t']; r=t-b
        ratio=(t-s['b'])/r
        assert np.all(ratio>0) and np.all(ratio<=1+1e-10) and np.all((b>0)&(b<1))
        minus['info'].append(dict(rows=s['rows'],b=b,t=t,residual=r,variance=b*(1-b)))
        arrays.update({f'{j}_rows':s['rows'],f'{j}_full_b':s['b'],f'{j}_minus_b':b,f'{j}_t':t}); proportions.append(ratio); deltas.append(np.abs(s['b']-b))
    features=core.program.Features(words,core.old.codebooks()); X,defs=features.get(data,rows,'TRUE'); candidates=core.program.family(defs,'TRUE',True); assert len(candidates)==1190
    moments=[]; signs=changed=eligible=0; max_delta=0.
    for ci,fs in enumerate(candidates):
        code=core.encoded(X,fs); N,G,H=core.moments(full,code); n,g,h=core.moments(minus,code); assert np.array_equal(N,n)
        theta=core.learned(G,H); tm=core.learned(g,h)
        for j in range(len(pool)):
            present=np.flatnonzero(N[:,j])
            if len(present)<2 or N[present,j].min()<512: continue
            eligible+=1; signs+=int(np.count_nonzero((theta[present,j]*tm[present,j])<0)); changed+=int(np.count_nonzero(np.abs(theta[present,j]-tm[present,j])>=.01)); max_delta=max(max_delta,float(np.max(np.abs(theta[present,j]-tm[present,j]))))
            moments.append(dict(candidate=ci,query=j,N=N[:,j].tolist(),G=G[:,j].tolist(),H=H[:,j].tolist(),minus_G=g[:,j].tolist(),minus_H=h[:,j].tolist(),theta=theta[:,j].tolist(),minus_theta=tm[:,j].tolist()))
    np.savez_compressed(HERE/'PROBABILITIES.npz',**arrays)
    out=dict(status='PASS_DIAGNOSTIC',prerequisites=proof,inner_fit_active=len(rows),pool=pool,registered_candidates=len(candidates),eligible_pairs=eligible,branch_observations=sum(len(s['rows']) for s in full['info']),residual_attenuation_ratio=describe(np.concatenate(proportions)),conditional_probability_absolute_change=describe(np.concatenate(deltas)),theta_sign_changed_cells=signs,theta_changed_at_least_001_cells=changed,max_theta_absolute_change=max_delta,moments=moments,source_definitions=defs,original_result_sha256=sha(original/'RESULT.json'),original_model_sha256=sha(original/'MODEL.json'),probabilities_sha256=sha(HERE/'PROBABILITIES.npz'),claim='Credit influence only; no SELECT/CAL/DEV prediction, no natural-cause or LM-advantage verdict')
    (HERE/'RESULT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps({k:v for k,v in out.items() if k not in ('moments','source_definitions')}))
if __name__=='__main__': main()
