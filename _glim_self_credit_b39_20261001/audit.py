"""Counter/string reconstruction of B39; no import of its removed_mass or moments."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
s=importlib.util.spec_from_file_location('b38_independent',ROOT/'_glim_internal_read_b38_20261001/audit.py'); ref=importlib.util.module_from_spec(s); s.loader.exec_module(ref)
def main():
    assert 1-(Fraction(19,20))==Fraction(1,10)*(1-Fraction(1,2))
    assert -Fraction(50,99)+1-Fraction(49,99)==0
    assert Fraction(1,4)*(-Fraction(3,4))+Fraction(3,4)*Fraction(1,4)==0
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); original=ROOT/'_glim_internal_read_b38_20261001'; prev=json.loads((original/'RESULT.json').read_text(encoding='utf8'))
    assert result['original_result_sha256']==sha(original/'RESULT.json') and result['original_model_sha256']==sha(original/'MODEL.json')
    data,words,meta=ref.ref.reconstruct(); assert meta==prev['metadata']; train=np.flatnonzero(np.isin(data['doc'],prev['inner_fit_doc_indices'])); rows=train[data['q'][train]>=0]
    codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes,rank=codec['nodes'],codec['rank']; tables=ref.reference.build(data,train); pool=prev['output_pool']; project=ref.projections(tables,nodes,pool,rank); full=ref.relations(data,rows,project,nodes,pool,rank); minus=dict(n=len(rows),info=[])
    stored=np.load(HERE/'PROBABILITIES.npz',allow_pickle=False); assert sha(HERE/'PROBABILITIES.npz')==result['probabilities_sha256']; ratio=[]; delta=[]; max_error=0.
    for j,(ni,info) in enumerate(zip(pool,full['info'])):
        dr=rows[info['rows']]; yt=data['y'][dr]; yr=np.asarray([rank[int(y)-0xac00] for y in yt]); p=np.tile(np.asarray([nodes[int(nodes[ni,3]),1]-nodes[int(nodes[ni,3]),0],nodes[int(nodes[ni,4]),1]-nodes[int(nodes[ni,4]),0]])*ref.ref.UNIFORM,(len(dr),1))
        for name,alpha in zip(ref.NAMES,ref.ALPHA):
            lookup,counts,totals=project[name]; addresses=np.zeros(len(dr),dtype=np.int64) if name=='U' else ref.ref.address(data,name)[dr]; ix=np.asarray([lookup[int(a)] for a in addresses]); counts_removed=counts[ix,2*j:2*j+2].copy(); t=yr>=int(nodes[ni,2]); counts_removed[np.arange(len(dr)),t.astype(int)]-=1; assert np.all(counts_removed>=0)
            p=(counts_removed+alpha*p)/(totals[ix,None]-1+alpha)
        bm=p[:,1]/p.sum(axis=1); bp=info['b']; assert np.all((bm>0)&(bm<1)); max_error=max(max_error,float(np.max(np.abs(bp-stored[f'{j}_full_b']))),float(np.max(np.abs(bm-stored[f'{j}_minus_b'])))); assert max_error<1e-12
        assert np.array_equal(info['rows'],stored[f'{j}_rows']) and np.array_equal(info['t'],stored[f'{j}_t'])
        k=(info['t']-bp)/(info['t']-bm); assert np.all((k>0)&(k<=1+1e-10)); ratio.append(k); delta.append(np.abs(bp-bm)); minus['info'].append(dict(rows=info['rows'],b=bm,t=info['t']))
    X,defs=ref.prior.independent_features(data,rows,words,'TRUE',ref.ref.books()); assert defs==result['source_definitions']; candidates=ref.prior.registered(defs,'TRUE',True); saved={(e['candidate'],e['query']):e for e in result['moments']}; verified=signs=changed=0; max_dt=0.
    for ci,fs in enumerate(candidates):
        groups=ref.reference.code(X,fs); N,G,H=ref.moment(full,groups); n,g,h=ref.moment(minus,groups); assert np.array_equal(N,n); theta=ref.theta(G,H); tm=ref.theta(g,h)
        for j in range(len(pool)):
            present=np.flatnonzero(N[:,j])
            if len(present)<2 or N[present,j].min()<512: assert (ci,j) not in saved; continue
            e=saved[ci,j]; assert np.array_equal(N[:,j],e['N'])
            for a,key in ((G,'G'),(H,'H'),(g,'minus_G'),(h,'minus_H'),(theta,'theta'),(tm,'minus_theta')): assert np.allclose(a[:,j],e[key],atol=1e-7,rtol=0)
            verified+=1; signs+=int(np.count_nonzero(theta[present,j]*tm[present,j]<0)); changed+=int(np.count_nonzero(np.abs(theta[present,j]-tm[present,j])>=.01)); max_dt=max(max_dt,float(np.max(np.abs(theta[present,j]-tm[present,j]))))
    assert verified==len(saved)==result['eligible_pairs']; assert signs==result['theta_sign_changed_cells'] and changed==result['theta_changed_at_least_001_cells'] and abs(max_dt-result['max_theta_absolute_change'])<1e-8
    for values,key in ((ratio,'residual_attenuation_ratio'),(delta,'conditional_probability_absolute_change')):
        v=np.concatenate(values); assert len(v)==result[key]['n'] and abs(v.mean()-result[key]['mean'])<1e-12 and np.allclose(np.quantile(v,[0,.1,.5,.9,1]),result[key]['quantiles'],atol=1e-12,rtol=0)
    assert result['prerequisites']==dict(status='PASS',memory_attenuation_ratio=.1,balanced_NULL_G=0,independent_correct_parent_expected_G=0)
    out=dict(status='PASS',independent_Counter_probabilities=True,independent_string_moment_pairs=verified,max_probability_error=max_error,original_model_and_result_unchanged=True,result_sha256=sha(HERE/'RESULT.json'))
    (HERE/'AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
