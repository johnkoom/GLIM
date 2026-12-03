"""Independent full-expert gradient certificates and literal mixture scores."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B79=ROOT/'_glim_joint_binding_b79_20261004';B77=ROOT/'_glim_binding_partition_b77_20261004'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
lock=read(H/'LOCK.json')
for n,v in lock['code'].items():assert sha(H/n)==v
for n,v in lock['inputs'].items():assert sha(ROOT/n)==v
freeze=read(H/'TRAIN_FREEZE.json')
for n,v in freeze['files'].items():assert sha(H/n)==v
assert freeze['EVAL_semantic_content_not_used'] and read(B79/'AUDIT.json')['status']=='PASS'
base=next(m for m in read(B77/'MODEL.json') if m['kind']=='COUNT_ROUTE');lookup={tuple(k):np.array(w) for k,w in zip(base['keys'],base['weights'])}
def common(rows):
    out=[]
    for r in rows:
        w=lookup.get(tuple(r['countkey']),np.array(base['global'])).copy();v=np.array(r['valid']);w[0]+=w[1:][~v].sum();w[1:][~v]=0;out.append(w)
    return np.array(out)
def full_matrix(M,p,L):
    top=L.max(axis=1);T=np.exp(L-top[:,None]);root=(p*T).sum(axis=1);b=p[:,0]*T[:,0];mass=p[:,1:].sum(axis=1)
    E=np.empty((len(M),1+M.shape[1]*8));E[:,0]=root
    for r in range(M.shape[1]):
        for j in range(8):E[:,1+r*8+j]=np.where(M[:,r,j],b+mass*T[:,j+1],root)
    return E,top
tr=read(B77/'TRAIN_RECORDS.json');p=common(tr);hit=np.array([any(r['hit']) for r in tr]);certs=read(H/'TRAIN_CERTIFICATES.json');result=read(H/'RESULT.json');kinds=['TRUE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','JAMO']
with np.load(B77/'TRAIN_L.npz') as z:L=z['L']
with np.load(H/'MODELS.npz') as z:models={k:z[k] for k in z.files}
with np.load(B79/'MODELS.npz') as z:warm={k:z[k] for k in z.files}
independent={};objective_gain={};TRAIN_gain={};gap_margin={}
negative_top=L[~hit].max(axis=1);negative_constant=float((negative_top+np.log((p[~hit]*np.exp(L[~hit]-negative_top[:,None])).sum(axis=1))).sum())
all_top=L.max(axis=1);count_train_ll=float((all_top+np.log((p*np.exp(L-all_top[:,None])).sum(axis=1))).sum())
with np.load(B79/'TRAIN_MATCHES.npz') as match,np.load(H/'TRAIN_GROUPS.npz') as group:
    for kind in kinds:
        E,top=full_matrix(match[kind][hit],p[hit],L[hit]);pi=models[kind];prior=np.r_[.5,np.full(len(pi)-1,.5/(len(pi)-1))]
        assert np.all(pi>0) and abs(pi.sum()-1)<1e-12
        grad=E.T@(1/(E@pi))+prior/pi;gap=float(grad.max()-pi@grad);independent[kind]=gap
        assert math.isclose(gap,certs[kind]['gap_nats'],rel_tol=1e-6,abs_tol=1e-8)
        inverse=group[kind];scaled=E/E[:,0,None]
        for g in set(inverse.tolist()):
            selected=np.flatnonzero(inverse==g);assert np.allclose(scaled[:,selected],scaled[:,selected[:1]],rtol=0,atol=2e-15)
            assert np.allclose(pi[selected]/prior[selected],pi[selected[0]]/prior[selected[0]],rtol=1e-12,atol=1e-12)
        objective=float(np.log(E@pi).sum()+prior@np.log(pi));initial=float(np.log(E@warm[kind]).sum()+prior@np.log(warm[kind]));objective_gain[kind]=(objective-initial)/math.log(2);assert objective>=initial-1e-8
        TRAIN_gain[kind]=(float(np.log(E@pi).sum()+top.sum()+negative_constant)-count_train_ll)/math.log(2)
        gap_margin[kind]=.01-gap;assert certs[kind]['certified']==(gap<=.01)
steps=[json.loads(s) for s in (H/'NEWTON_TRACE.jsonl').read_text(encoding='utf8').splitlines()];updates=[s for s in steps if s['update']];assert len(updates)<=500
for kind in kinds:assert sum(s['kind']==kind for s in updates)<=100
for s in updates:assert s['Hsolve_residual']<=1e-7 and abs(s['direction_sum'])<=1e-10 and s['slope']>0
certified=all(g<=.01 for g in independent.values());assert certified==freeze['all_models_certified']
if not certified:
    assert result['status']=='INCONCLUSIVE_OPTIMIZATION' and result['EVAL_not_read'] and not (H/'PREDICTIONS.npz').exists()
else:
    ev=read(B77/'EVAL_RECORDS.json');ep=common(ev)
    with np.load(B77/'EVAL_L.npz') as z:EL=z['L']
    with np.load(B79/'PREDICTIONS.npz') as z:pred={'COUNT_ROUTE':z['COUNT_ROUTE']}
    theta={}
    with np.load(B79/'EVAL_MATCHES.npz') as matches:
        for kind in kinds+['TRUE_SWAP']:
            pi=models['TRUE' if kind=='TRUE_SWAP' else kind];M=matches[kind];E,top=full_matrix(M,ep,EL);pred[kind]=top+np.log(E@pi)
            W=pi[1:].reshape(M.shape[1],8);bound=np.einsum('npj,pj->nj',M,W);out=ep.copy();out[:,1:]=ep[:,1:]*(1-bound.sum(axis=1))[:,None]+ep[:,1:].sum(axis=1)[:,None]*bound;theta[kind]=out
            assert np.array_equal(out[:,0],ep[:,0]) and np.allclose(out[:,1:].sum(axis=1),ep[:,1:].sum(axis=1))
    with np.load(H/'PREDICTIONS.npz') as z:
        for k,ll in pred.items():assert np.allclose(ll,z[k],rtol=1e-12,atol=1e-10),k
    with np.load(H/'EVAL_THETA.npz') as z:
        for k,t in theta.items():assert np.allclose(t,z[k],rtol=1e-12,atol=1e-13),k
    assert np.array_equal(models['TRUE'],models['JAMO']) and np.allclose(pred['TRUE'],pred['JAMO'])
    hits=np.array([any(r['hit']) for r in ev]);unseen=np.array([r['unseen_pool'] for r in ev]);newhit=np.array([r['unseen_hit'] for r in ev]);doc=np.array([r['doc'] for r in ev]);docs=sorted(set(doc));ln2=math.log(2);scores=result['scores']
    for k,ll in pred.items():
        gain=(ll-pred['COUNT_ROUTE'])/ln2;s=scores[k]
        vals=dict(BPC=-ll.sum()/ln2/40088,loss_bits=-ll.sum()/ln2,gain_bits_vs_COUNT=gain.sum(),unseen_pool_gain_bits_vs_COUNT=gain[unseen].sum(),positive_gain_bits_vs_COUNT=gain[hits].sum(),negative_gain_bits_vs_COUNT=gain[~hits].sum(),unseen_hit_gain_bits_vs_COUNT=gain[newhit].sum())
        for field,value in vals.items():assert math.isclose(s[field],float(value),rel_tol=1e-9,abs_tol=1e-8),(k,field)
        assert np.max(np.abs(gain[~hits]))<1e-10
        assert np.allclose(s['per_doc_gain_bits_vs_COUNT'],[gain[doc==d].sum() for d in docs],rtol=1e-9,atol=1e-8)
    controls=['COUNT_ROUTE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','TRUE_SWAP'];indices=np.random.default_rng(7901).integers(0,len(docs),(2000,len(docs)));t=np.array(scores['TRUE']['per_doc_gain_bits_vs_COUNT'])[indices].sum(axis=1);c=np.array([scores[k]['per_doc_gain_bits_vs_COUNT'] for k in controls])[:,indices].sum(axis=2);ci_count=np.quantile(t,[.025,.975]);ci_best=np.quantile(t-c.max(axis=0),[.025,.975]);assert np.allclose(ci_count,result['TRUE_COUNT_doc_CI_bits']) and np.allclose(ci_best,result['TRUE_best_control_doc_CI_bits'])
    nw={r['w'] for r in ev if r['unseen_hit']};nd={r['doc'] for r in ev if r['unseen_hit']};assert len(nw)==result['unseen_copy_word_types'] and len(nd)==result['unseen_copy_docs']
    gates=dict(sample=len(nw)>=20 and len(nd)>=8,whole=all(scores['TRUE']['loss_bits']<scores[k]['loss_bits'] for k in controls),unseen_pool=all(scores['TRUE']['unseen_pool_gain_bits_vs_COUNT']>scores[k]['unseen_pool_gain_bits_vs_COUNT'] for k in controls),doc_COUNT_CI=ci_count[0]>0,doc_best_control_CI=ci_best[0]>0);assert gates==result['gates'];assert result['status']==('INCONCLUSIVE_SAMPLE' if not gates['sample'] else 'LIMITED_JOINT_BINDING_GAIN' if all(gates.values()) else 'NO_GAIN_IN_CERTIFIED_BINDING_SCOPE')
report=dict(status='PASS',all_models_certified=certified,independent_original_expert_gaps_nats=independent,TRAIN_gain_bits_vs_COUNT=TRAIN_gain,TRAIN_regularized_gain_bits_vs_EM40=objective_gain,exact_duplicate_group_and_prior_split=True,Newton_updates_verified=len(updates),all_scores_and_gates_and_CI=certified,reused_raw_native_matching_audit_sha256=sha(B79/'AUDIT.json'),smoke_status=read(H/'SMOKE.json')['status'],result_sha256=sha(H/'RESULT.json'))
(H/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))
