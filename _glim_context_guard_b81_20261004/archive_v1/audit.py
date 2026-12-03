"""Independent Unicode guards, full original expert objectives and scores."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B79=ROOT/'_glim_joint_binding_b79_20261004';B80=ROOT/'_glim_certified_binding_b80_20261004';B77=ROOT/'_glim_binding_partition_b77_20261004'
read=lambda p:json.loads(p.read_text(encoding='utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(H/'LOCK.json')
for n,v in lock['code'].items():assert sha(H/n)==v,n
for n,v in lock['inputs'].items():assert sha(ROOT/n)==v,n
freeze=read(H/'TRAIN_FREEZE.json')
for n,v in freeze['files'].items():assert sha(H/n)==v,n
assert read(B80/'AUDIT.json')['status']=='PASS'
base=next(m for m in read(B77/'MODEL.json') if m['kind']=='COUNT_ROUTE');lookup={tuple(k):np.array(w) for k,w in zip(base['keys'],base['weights'])}
kinds=['TRUE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','JAMO','TRUE_SHUF_GUARD','GUARD_REMOVED9'];controls=['COUNT_ROUTE','GLOBAL_TRUE','GUARD_REMOVED9','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','TRUE_SHUF_GUARD','TRUE_SWAP']
with np.load(B79/'CODEBOOK.npz') as z:perm=z['permutation']
def common(rows):
    out=[]
    for r in rows:
        w=lookup.get(tuple(r['countkey']),np.array(base['global'])).copy();v=np.array(r['valid']);w[0]+=w[1:][~v].sum();w[1:][~v]=0;out.append(w)
    return np.array(out)
def rawguard(rows,kind):
    out=[];past=[];doc=None
    for r in rows:
        if r['doc']!=doc:doc=r['doc'];past=[]
        value=8
        if kind=='GUARD_REMOVED9':value=0
        elif len(past)>=2 and all(w and all(0xac00<=ord(ch)<=0xd7a3 for ch in w) for w in past[-2:]):
            ids=[ord(w[-1])-0xac00 for w in past[-2:]]
            if kind in ('SHUFFLE','TRUE_SHUF_GUARD'):ids=[int(perm[i]) for i in ids]
            fields=[(i//588,(i%588)//28,i%28) for i in ids]
            value=sum(1<<j for j in range(3) if fields[0][j]==fields[1][j])
        out.append(value);past.append(r['w'])
    return np.array(out,dtype=np.int8)
def matrix(M,p,L):
    top=L.max(axis=1);T=np.exp(L-top[:,None]);root=(p*T).sum(axis=1);b=p[:,0]*T[:,0];mass=p[:,1:].sum(axis=1);E=np.empty((len(M),1+M.shape[1]*8));E[:,0]=root
    for r in range(M.shape[1]):
        for j in range(8):E[:,1+r*8+j]=np.where(M[:,r,j],b+mass*T[:,j+1],root)
    return E,top
tr=read(B77/'TRAIN_RECORDS.json');p=common(tr);hit=np.array([any(r['hit']) for r in tr]);certs=read(H/'TRAIN_CERTIFICATES.json');result=read(H/'RESULT.json');gaps={};TRAIN_gain={}
with np.load(B77/'TRAIN_L.npz') as z:L=z['L']
with np.load(H/'MODELS.npz') as z:models={k:z[k] for k in z.files}
with np.load(H/'TRAIN_GUARDS.npz') as z:train_guards={k:z[k] for k in z.files}
with np.load(B79/'TRAIN_MATCHES.npz') as matches,np.load(H/'TRAIN_GROUPS.npz') as group:
    for kind in kinds:
        G=rawguard(tr,kind);assert np.array_equal(G,train_guards[kind]);mk='TRUE' if kind in ('TRUE_SHUF_GUARD','GUARD_REMOVED9') else kind;cellgaps=[];gain=0.
        for key,pi in enumerate(models[kind]):
            selected=hit&(G==key);E,top=matrix(matches[mk][selected],p[selected],L[selected]);a=np.r_[.5,np.full(len(pi)-1,.5/(len(pi)-1))]*(9 if kind=='GUARD_REMOVED9' else 1)
            assert np.all(pi>0) and abs(pi.sum()-1)<1e-12
            g=E.T@(1/(E@pi))+a/pi;gap=float(g.max()-pi@g);cert=certs[kind][str(key)];assert math.isclose(gap,cert['gap_nats'],rel_tol=1e-6,abs_tol=1e-8);assert cert['positive_rows']==int(selected.sum());assert cert['certified']==(gap<=cert['accuracy_nats']);cellgaps.append(gap)
            inverse=group[kind+'__'+str(key)];scaled=E/E[:,0,None]
            for label in set(inverse.tolist()):
                ix=np.flatnonzero(inverse==label);assert np.allclose(scaled[:,ix],scaled[:,ix[:1]],rtol=0,atol=2e-15);assert np.allclose(pi[ix]/a[ix],pi[ix[0]]/a[ix[0]],rtol=1e-12,atol=1e-12)
            if not selected.any():assert np.allclose(pi,a/a.sum(),rtol=1e-12,atol=1e-12)
            gain+=float(np.log((E@pi)/E[:,0]).sum()/math.log(2))
        gaps[kind]=cellgaps;TRAIN_gain[kind]=gain
steps=[json.loads(s) for s in (H/'NEWTON_TRACE.jsonl').read_text(encoding='utf8').splitlines()];updates=[s for s in steps if s['update']];assert len(updates)<=1000
for kind in kinds:
    for key in range(len(models[kind])):assert sum(s['kind']==kind and s['guard']==key for s in updates)<=100
for s in updates:assert s['Hsolve_residual']<=1e-7 and abs(s['direction_sum'])<=1e-10 and s['slope']>0
for kind in kinds:
    for key in range(len(models[kind])):
        logs=[s for s in steps if s['kind']==kind and s['guard']==key];previous=-np.inf
        for s in logs:
            value=s.get('objective_after',s.get('objective'));assert value>=previous-1e-8;previous=value
certified=all(v['certified'] for cells in certs.values() for v in cells.values());assert certified==freeze['all_models_certified']
if not certified:
    assert result['status']=='INCONCLUSIVE_OPTIMIZATION' and result['EVAL_not_read'] and not (H/'PREDICTIONS.npz').exists()
else:
    assert all(sum(v)<=.01+1e-8 for v in gaps.values())
    assert np.array_equal(models['TRUE'],models['JAMO'])
    ev=read(B77/'EVAL_RECORDS.json');ep=common(ev)
    with np.load(B77/'EVAL_L.npz') as z:EL=z['L']
    with np.load(B80/'PREDICTIONS.npz') as z:pred={'COUNT_ROUTE':z['COUNT_ROUTE'],'GLOBAL_TRUE':z['TRUE']}
    with np.load(H/'EVAL_GUARDS.npz') as z:eval_guards={k:z[k] for k in z.files}
    with np.load(B79/'EVAL_MATCHES.npz') as matches,np.load(H/'EVAL_THETA.npz') as saved_theta:
        for kind in kinds+['TRUE_SWAP']:
            owner='TRUE' if kind=='TRUE_SWAP' else kind;G=rawguard(ev,owner);assert np.array_equal(G,eval_guards[owner]);mk='TRUE' if kind in ('TRUE_SHUF_GUARD','GUARD_REMOVED9') else kind;ll=np.empty(len(ev));theta=np.empty_like(ep)
            for key,pi in enumerate(models[owner]):
                ix=G==key
                if not ix.any():continue
                M=matches[mk][ix];E,top=matrix(M,ep[ix],EL[ix]);ll[ix]=top+np.log(E@pi);W=pi[1:].reshape(M.shape[1],8);bound=np.einsum('npj,pj->nj',M,W);out=ep[ix].copy();out[:,1:]=ep[ix,1:]*(1-bound.sum(axis=1))[:,None]+ep[ix,1:].sum(axis=1)[:,None]*bound;theta[ix]=out
            pred[kind]=ll;assert np.allclose(theta,saved_theta[kind],rtol=1e-12,atol=1e-13);assert np.array_equal(theta[:,0],ep[:,0]);assert np.allclose(theta[:,1:].sum(axis=1),ep[:,1:].sum(axis=1));assert np.all(theta>=0)
    with np.load(H/'PREDICTIONS.npz') as z:
        for k,ll in pred.items():assert np.allclose(ll,z[k],rtol=1e-12,atol=1e-10),k
    assert np.array_equal(pred['TRUE'],pred['JAMO'])
    doc=np.array([r['doc'] for r in ev]);docs=sorted(set(doc.tolist()));uh=np.array([r['unseen_pool'] for r in ev]);hit=np.array([any(r['hit']) for r in ev]);bydoc={};loss={};unseen={}
    for k,ll in pred.items():
        gain=(ll-pred['COUNT_ROUTE'])/math.log(2);row=result['scores'][k];loss[k]=float(-ll.sum()/math.log(2));unseen[k]=float(gain[uh].sum());bydoc[k]=np.array([gain[doc==d].sum() for d in docs]);assert abs(gain[~hit]).max()<1e-10
        assert math.isclose(row['gain_bits_vs_COUNT'],float(gain.sum()),abs_tol=1e-8);assert math.isclose(row['loss_bits'],loss[k],abs_tol=1e-8);assert math.isclose(row['BPC'],loss[k]/40088,abs_tol=1e-12);assert math.isclose(row['unseen_pool_gain_bits_vs_COUNT'],unseen[k],abs_tol=1e-8);assert np.allclose(bydoc[k],row['per_doc_gain_bits_vs_COUNT'],atol=1e-9)
        if k in eval_guards:
            zero=np.array([certs[k][str(int(key))]['positive_rows']==0 for key in eval_guards[k]]);assert row['untrained_cell_eval_rows']==int(zero.sum());assert math.isclose(row['untrained_cell_gain_bits_vs_COUNT'],float(gain[zero].sum()),abs_tol=1e-8);assert math.isclose(row['trained_cell_gain_bits_vs_COUNT'],float(gain[~zero].sum()),abs_tol=1e-8)
    ix=np.random.default_rng(7901).integers(0,len(docs),(2000,len(docs)));deltas=np.stack([bydoc['TRUE']-bydoc[k] for k in controls]);draw=deltas[:,ix].sum(axis=2);ci_count=np.quantile(draw[0],[.025,.975]);ci_best=np.quantile(draw.min(axis=0),[.025,.975]);assert np.allclose(ci_count,result['TRUE_COUNT_doc_CI_bits'],atol=1e-8);assert np.allclose(ci_best,result['TRUE_best_control_doc_CI_bits'],atol=1e-8)
    nw={r['w'] for r in ev if r['unseen_hit']};nd={r['doc'] for r in ev if r['unseen_hit']};gates=dict(sample=len(nw)>=20 and len(nd)>=8,whole=all(loss['TRUE']<loss[k] for k in controls),unseen_pool=all(unseen['TRUE']>unseen[k] for k in controls),doc_COUNT_CI=ci_count[0]>0,doc_best_control_CI=ci_best[0]>0);assert gates==result['gates'];assert result['status']==('INCONCLUSIVE_SAMPLE' if not gates['sample'] else 'LIMITED_CONTEXT_GUARD_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_CONTEXT_GUARD_SCOPE')
assert read(H/'SMOKE.json')['status']=='PASS'
audit=dict(status='PASS',all_models_certified=certified,independent_original_expert_gaps_nats=gaps,whole_model_TRAIN_objective_error_upper_nats={k:sum(v) for k,v in gaps.items()},TRAIN_gain_bits_vs_COUNT=TRAIN_gain,Newton_updates_verified=len(updates),raw_Unicode_guard_verification=True,all_scores_gates_CI_mass_and_untrained_cells=True,reused_B80_audit_sha256=sha(B80/'AUDIT.json'),result_sha256=sha(H/'RESULT.json'))
(H/'AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit))
