"""All fixed-fit TRUE joint proposals on innerSELECT; no model mutation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json,math
from pathlib import Path
import numpy as np
import core
HERE=Path(__file__).resolve().parent

def main():
    lock=json.loads((HERE/'COVERAGE_LOCK.json').read_text(encoding='utf8')); assert all(core.old.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8')); data,words,meta=core.old.dataset(); assert meta==result['metadata']
    tr=np.flatnonzero(np.isin(data['doc'],result['inner_fit_doc_indices'])); vr=np.flatnonzero(np.isin(data['doc'],result['inner_select_doc_indices'])); tr=tr[data['q'][tr]>=0]; vr=vr[data['q'][vr]>=0]
    archive=np.load(HERE/'TABLES_INNER.npz',allow_pickle=False); ts={}
    for n in ('U','c1','c2','u','RECENT'):
        t=core.old.Table.__new__(core.old.Table)
        for field in ('address','total','key','count'): setattr(t,field,archive[n+'_'+field])
        ts[n]=t
    codec=core.codec_load(); parent=core.PrefixParent(ts,codec); pool=result['output_pool']; R=core.relations(data,tr,parent,pool); V=core.relations(data,vr,parent,pool); Q=len(pool); table=core.subsets(Q)
    f=core.program.Features(words,core.old.codebooks()); X,defs=f.get(data,tr,'TRUE'); XV,_=f.get(data,vr,'TRUE'); assert defs==saved['definitions']['TRUE_JOINT']; candidates=core.program.family(defs,'TRUE',True); ranks=np.load(HERE/saved['scans']['TRUE_JOINT']['rank_archive'],allow_pickle=False)
    coeffs=np.zeros((len(candidates),4,Q)); gains=np.zeros((len(candidates),Q)); scores=np.full_like(ranks,np.nan); best=None; count=positive=0
    for ci,fs in enumerate(candidates):
        N,G,H=core.previous.moments(R,core.previous.encoded(X,fs)); row,coef=core.rank_values(N,G,H,len(candidates),len(X),table); assert np.allclose(row,ranks[ci],atol=1e-6,rtol=0,equal_nan=True); coeffs[ci]=coef; group=core.previous.encoded(XV,fs)
        gains[ci]=[float(core.previous.gains(coef[group[s['rows']],j],s).sum()) for j,s in enumerate(V['info'])]
        for si in np.flatnonzero(np.isfinite(row[Q:]))+Q:
            js=core.queries(table[si]); union=np.flatnonzero(np.any(N[:,js]>0,axis=1)); cost=core.charge(len(union),2,len(candidates),len(X),Q); gain=float(gains[ci,js].sum()); score=gain-saved['root_inner']['select_gain_bits']-cost; scores[ci,si]=score; count+=1; positive+=int(score>0)
            if best is None or score>best['score_bits']: best=dict(candidate_index=ci,subset_index=int(si),queries=js,features=[defs[f] for f in fs],theta_inner=coef[:,js].tolist(),select_gain_bits=gain,penalty_bits=cost,score_bits=score)
    assert count==saved['scans']['TRUE_JOINT']['eligible_joint_pairs']; np.savez(HERE/'COVERAGE_ARRAYS.npz',fit_theta=coeffs,query_select_gain_bits=gains,joint_score_bits=scores)
    out=dict(status='PASS_READONLY_COVERAGE',candidate_count=len(candidates),eligible_joint_rules=count,positive_joint_rules=positive,best=best,array_sha256=core.old.sha(HERE/'COVERAGE_ARRAYS.npz'),original_result_sha256=core.old.sha(HERE/'RESULT.json'),original_model_sha256=core.old.sha(HERE/'MODEL.json'),scope='Fixed existing innerFIT proposals only; no MODEL/CAL/DEV changes')
    (HERE/'COVERAGE.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
