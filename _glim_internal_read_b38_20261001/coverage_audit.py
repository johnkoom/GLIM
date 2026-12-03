"""Independent string/Counter exact coverage check, unchanged natural-result binding."""
import hashlib,json,math
from pathlib import Path
import audit as a
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((HERE/'COVERAGE_LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    coverage=json.loads((HERE/'COVERAGE.json').read_text(encoding='utf8')); result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    assert coverage['original_result_sha256']==sha(HERE/'RESULT.json') and coverage['original_model_sha256']==sha(HERE/'MODEL.json')
    data,words,meta=a.ref.reconstruct(); assert meta==result['metadata']; cb=a.ref.books(); tr=np.flatnonzero(np.isin(data['doc'],result['inner_fit_doc_indices'])); va=np.flatnonzero(np.isin(data['doc'],result['inner_select_doc_indices'])); ta=tr[data['q'][tr]>=0]; va=va[data['q'][va]>=0]
    ts=a.reference.build(data,tr); codec=np.load(HERE.parent/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes=codec['nodes']; pool=result['output_pool']; rank=codec['rank']; project=a.projections(ts,nodes,pool,rank)
    R=a.relations(data,ta,project,nodes,pool,rank); V=a.relations(data,va,project,nodes,pool,rank); X,defs=a.prior.independent_features(data,ta,words,'TRUE',cb); XV,dv=a.prior.independent_features(data,va,words,'TRUE',cb); cs=a.prior.registered(defs,'TRUE',True); assert defs==dv==saved['definitions']['TRUE_JOINT'] and len(cs)==1190
    records=iter(coverage['entries']); verified=[]
    for ci in range(680,1190):
        N,G,H=a.moment(R,a.reference.code(X,cs[ci])); co=a.theta(G,H); vcode=a.reference.code(XV,cs[ci])
        for j in range(len(pool)):
            groups=np.flatnonzero(N[:,j])
            if len(groups)<2 or N[groups,j].min()<512: continue
            e=next(records); assert e['candidate_index']==ci and e['query']==j and e['features']==[defs[f] for f in cs[ci]]
            assert np.array_equal(N[:,j],e['fit_N']) and np.allclose(G[:,j],e['fit_G'],atol=1e-6,rtol=0) and np.allclose(H[:,j],e['fit_H'],atol=1e-6,rtol=0) and np.allclose(co[:,j],e['theta'],atol=1e-10,rtol=0)
            c=a.cost(len(groups),len(cs),len(ta),len(pool)); info=V['info'][j]; gain=float(a.ll(co[vcode[info['rows']],j],info).sum()); score=gain-saved['root_inner']['select_gain_bits']-c
            assert abs(c-e['penalty_bits'])<1e-10 and abs(gain-e['select_gain_bits'])<1e-6 and abs(score-e['score_bits'])<1e-6; verified.append(e)
    try: next(records); raise AssertionError('extra records')
    except StopIteration: pass
    assert len(verified)==coverage['evaluated_pairs'] and sum(e['score_bits']>0 for e in verified)==coverage['positive_pairs']; assert max(verified,key=lambda x:x['score_bits'])==coverage['best']
    out=dict(status='PASS',independent_pairs_verified=len(verified),original_model_and_result_unchanged=True,coverage_sha256=sha(HERE/'COVERAGE.json')); (HERE/'COVERAGE_AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
