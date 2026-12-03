"""Independent Counter/string exact-gain coverage of all TRUE joint proposals."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json,math,importlib.util,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'_glim_joint_forks_b42_20261001'
spec=importlib.util.spec_from_file_location('b42_independent_audit',BASE/'audit.py'); audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
from vector_checks import joint_scores

def main():
    ref=audit.ref; started=time.perf_counter(); lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(ref.ref.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    cov=json.loads((BASE/'COVERAGE.json').read_text(encoding='utf8')); result=json.loads((BASE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((BASE/'MODEL.json').read_text(encoding='utf8')); arc=np.load(BASE/'COVERAGE_ARRAYS.npz',allow_pickle=False); assert ref.ref.sha(BASE/'COVERAGE_ARRAYS.npz')==cov['array_sha256'] and ref.ref.sha(BASE/'RESULT.json')==cov['original_result_sha256'] and ref.ref.sha(BASE/'MODEL.json')==cov['original_model_sha256']
    data,words,meta=ref.ref.reconstruct(); assert meta==result['metadata']; tr=np.flatnonzero(np.isin(data['doc'],result['inner_fit_doc_indices'])); vr=np.flatnonzero(np.isin(data['doc'],result['inner_select_doc_indices'])); ta=tr[data['q'][tr]>=0]; va=vr[data['q'][vr]>=0]; books=ref.ref.books(); codec=np.load(HERE.parent/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes,rank=codec['nodes'],codec['rank']; pool=result['output_pool']; project=ref.projections(ref.reference.build(data,tr),nodes,pool,rank); R=ref.relations(data,ta,project,nodes,pool,rank); V=ref.relations(data,va,project,nodes,pool,rank)
    X,defs=ref.prior.independent_features(data,ta,words,'TRUE',books); XV,_=ref.prior.independent_features(data,va,words,'TRUE',books); candidates=ref.prior.registered(defs,'TRUE',True); ranks=np.load(BASE/saved['scans']['TRUE_JOINT']['rank_archive'],allow_pickle=False); table=audit.subset_table(len(pool)); Q=len(pool); count=positive=0; best=None
    for ci,fs in enumerate(candidates):
        N,G,H=ref.moment(R,ref.reference.code(X,fs)); expected,coef=audit.expected_ranks(N,G,H,len(candidates),len(X)); assert np.allclose(expected,ranks[ci],atol=1e-6,rtol=0,equal_nan=True) and np.allclose(coef,arc['fit_theta'][ci],atol=1e-10,rtol=0); group=ref.reference.code(XV,fs)
        gains=np.asarray([ref.ll(coef[group[s['rows']],j],s).sum() for j,s in enumerate(V['info'])]); assert np.allclose(gains,arc['query_select_gain_bits'][ci],atol=1e-6,rtol=0)
        scores,valid,costs=joint_scores(N,gains,len(candidates),len(X),Q,saved['root_inner']['select_gain_bits'],audit.cost)
        actual=arc['joint_score_bits'][ci,Q:]
        assert np.array_equal(np.isfinite(expected[Q:]),valid) and np.array_equal(np.isnan(actual),~valid)
        assert np.allclose(scores[valid],actual[valid],atol=1e-6,rtol=0)
        count+=int(valid.sum()); positive+=int((scores[valid]>0).sum())
        indexes=np.flatnonzero(valid)
        if len(indexes):
            local=int(indexes[np.argmax(actual[indexes])]); value=float(actual[local]); si=Q+local
            if best is None or value>best[0]: best=(value,ci,si,float(sum(gains[j] for j in table[si])),float(costs[local]))
        if (ci+1)%200==0: print(json.dumps({'verified_source_candidates':ci+1,'verified_joint_rules':count,'elapsed_seconds':time.perf_counter()-started}),flush=True)
    assert count==cov['eligible_joint_rules'] and positive==cov['positive_joint_rules']; assert (best[1],best[2])==(cov['best']['candidate_index'],cov['best']['subset_index']) and abs(best[3]-cov['best']['select_gain_bits'])<1e-6 and abs(best[4]-cov['best']['penalty_bits'])<1e-10
    out=dict(status='PASS',original_coverage_audit_preserved=True,source_candidates_verified=len(candidates),elapsed_audit_seconds=time.perf_counter()-started,independent_joint_rules_verified=count,positive_joint_rules=positive,original_model_and_result_unchanged=True,coverage_sha256=ref.ref.sha(BASE/'COVERAGE.json')); (HERE/'RESULT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
