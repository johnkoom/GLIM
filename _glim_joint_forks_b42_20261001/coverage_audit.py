"""Independent Counter/string exact-gain coverage of all TRUE joint proposals."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json,math
from pathlib import Path
import numpy as np
import audit
HERE=Path(__file__).resolve().parent

def main():
    ref=audit.ref; lock=json.loads((HERE/'COVERAGE_LOCK.json').read_text(encoding='utf8')); assert all(ref.ref.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    cov=json.loads((HERE/'COVERAGE.json').read_text(encoding='utf8')); result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8')); arc=np.load(HERE/'COVERAGE_ARRAYS.npz',allow_pickle=False); assert ref.ref.sha(HERE/'COVERAGE_ARRAYS.npz')==cov['array_sha256'] and ref.ref.sha(HERE/'RESULT.json')==cov['original_result_sha256'] and ref.ref.sha(HERE/'MODEL.json')==cov['original_model_sha256']
    data,words,meta=ref.ref.reconstruct(); assert meta==result['metadata']; tr=np.flatnonzero(np.isin(data['doc'],result['inner_fit_doc_indices'])); vr=np.flatnonzero(np.isin(data['doc'],result['inner_select_doc_indices'])); ta=tr[data['q'][tr]>=0]; va=vr[data['q'][vr]>=0]; books=ref.ref.books(); codec=np.load(HERE.parent/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes,rank=codec['nodes'],codec['rank']; pool=result['output_pool']; project=ref.projections(ref.reference.build(data,tr),nodes,pool,rank); R=ref.relations(data,ta,project,nodes,pool,rank); V=ref.relations(data,va,project,nodes,pool,rank)
    X,defs=ref.prior.independent_features(data,ta,words,'TRUE',books); XV,_=ref.prior.independent_features(data,va,words,'TRUE',books); candidates=ref.prior.registered(defs,'TRUE',True); ranks=np.load(HERE/saved['scans']['TRUE_JOINT']['rank_archive'],allow_pickle=False); table=audit.subset_table(len(pool)); Q=len(pool); count=positive=0; best=None
    for ci,fs in enumerate(candidates):
        N,G,H=ref.moment(R,ref.reference.code(X,fs)); expected,coef=audit.expected_ranks(N,G,H,len(candidates),len(X)); assert np.allclose(expected,ranks[ci],atol=1e-6,rtol=0,equal_nan=True) and np.allclose(coef,arc['fit_theta'][ci],atol=1e-10,rtol=0); group=ref.reference.code(XV,fs)
        gains=np.asarray([ref.ll(coef[group[s['rows']],j],s).sum() for j,s in enumerate(V['info'])]); assert np.allclose(gains,arc['query_select_gain_bits'][ci],atol=1e-6,rtol=0)
        for si in range(Q,len(table)):
            if not np.isfinite(expected[si]): assert np.isnan(arc['joint_score_bits'][ci,si]); continue
            js=table[si]; union=np.flatnonzero(np.any(N[:,js]>0,axis=1)); cost=audit.cost(len(union),2,len(candidates),len(X),Q); gain=float(sum(gains[j] for j in js)); score=gain-saved['root_inner']['select_gain_bits']-cost; assert abs(score-arc['joint_score_bits'][ci,si])<1e-6; count+=1; positive+=int(score>0)
            # Saved floating scores determine the original documented tie break.
            value=float(arc['joint_score_bits'][ci,si])
            if best is None or value>best[0]: best=(value,ci,si,gain,cost)
    assert count==cov['eligible_joint_rules'] and positive==cov['positive_joint_rules']; assert (best[1],best[2])==(cov['best']['candidate_index'],cov['best']['subset_index']) and abs(best[3]-cov['best']['select_gain_bits'])<1e-6 and abs(best[4]-cov['best']['penalty_bits'])<1e-10
    out=dict(status='PASS',independent_joint_rules_verified=count,positive_joint_rules=positive,original_model_and_result_unchanged=True,coverage_sha256=ref.ref.sha(HERE/'COVERAGE.json')); (HERE/'COVERAGE_AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
