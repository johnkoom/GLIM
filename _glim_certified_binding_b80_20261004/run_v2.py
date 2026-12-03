import optim as o
import math,json
import numpy as np
lock=o.read(o.H/'LOCK.json')
for n,v in lock['inputs'].items():assert o.sha(o.ROOT/n)==v
for n,v in lock['code'].items():assert o.sha(o.H/n)==v
c=o.legacy;tr=c.read(c.OLD/'TRAIN_RECORDS.json');p=c.common(tr);positive=np.array([any(r['hit']) for r in tr])
with np.load(c.OLD/'TRAIN_L.npz') as z:L=z['L']
models={};groups={};certs={};tracepath=o.H/'NEWTON_TRACE.jsonl';used=0
if tracepath.exists():used=sum(json.loads(line)['update'] for line in tracepath.read_text(encoding='utf8').splitlines())
with np.load(o.OLD/'MODELS.npz') as warm,np.load(o.OLD/'TRAIN_MATCHES.npz') as matches:
    for kind in c.KINDS:
        M=matches[kind][positive];F=o.expert_matrix(M,p[positive],L[positive]);prior=np.r_[.5,np.full(F.shape[1]-1,.5/(F.shape[1]-1))]
        def callback(item):
            item['kind']=kind
            with tracepath.open('a',encoding='utf8') as f:f.write(json.dumps(item)+'\n')
        previous_kind_updates=sum(json.loads(line)['update'] for line in tracepath.read_text(encoding='utf8').splitlines() if json.loads(line)['kind']==kind) if tracepath.exists() else 0
        pi,inv,cert=o.fit(F,prior,warm[kind],callback,available=min(max(100-previous_kind_updates,0),max(500-used,0)));used+=cert['updates'];models[kind]=pi;groups[kind]=inv;certs[kind]=cert
        np.savez_compressed(o.H/(kind+'_TRAIN_CHECKPOINT.npz'),pi=pi,inverse=inv)
assert used<=500
o.save('TRAIN_CERTIFICATES.json',certs);np.savez_compressed(o.H/'MODELS.npz',**models);np.savez_compressed(o.H/'TRAIN_GROUPS.npz',**groups)
certified=all(cert['certified'] for cert in certs.values())
o.save('TRAIN_FREEZE.json',dict(all_models_certified=certified,accuracy_nats=.01,files={n:o.sha(o.H/n) for n in ['TRAIN_CERTIFICATES.json','MODELS.npz','TRAIN_GROUPS.npz','NEWTON_TRACE.jsonl']},EVAL_semantic_content_not_used=True))
if not certified:
    o.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',certificates=certs,EVAL_not_read=True,stage2_checklist_percent=83,goal_percent=0));print('INCONCLUSIVE_OPTIMIZATION');raise SystemExit(0)
assert np.array_equal(models['TRUE'],models['JAMO'])
# All original pi now have a TRAIN concave-optimum error upper bound <=.01nat.
ev=c.read(c.OLD/'EVAL_RECORDS.json');ep=c.common(ev)
with np.load(c.OLD/'EVAL_L.npz') as z:EL=z['L']
with np.load(o.OLD/'PREDICTIONS.npz') as z:pred={'COUNT_ROUTE':z['COUNT_ROUTE']}
theta={}
with np.load(o.OLD/'EVAL_MATCHES.npz') as matches:
    for kind in c.KINDS:
        theta[kind]=c.distribution(models[kind],matches[kind],ep);pred[kind]=c.score(theta[kind],EL)
    theta['TRUE_SWAP']=c.distribution(models['TRUE'],matches['TRUE_SWAP'],ep);pred['TRUE_SWAP']=c.score(theta['TRUE_SWAP'],EL)
assert np.array_equal(pred['TRUE'],pred['JAMO'])
hits=np.array([any(r['hit']) for r in ev]);unseen=np.array([r['unseen_pool'] for r in ev]);newhit=np.array([r['unseen_hit'] for r in ev]);doc=np.array([r['doc'] for r in ev]);docs=sorted(set(doc.tolist()));root=pred['COUNT_ROUTE'];scores={};ln2=math.log(2)
for k,ll in pred.items():
    gain=(ll-root)/ln2;scores[k]=dict(BPC=float(-ll.sum()/ln2/40088),loss_bits=float(-ll.sum()/ln2),gain_bits_vs_COUNT=float(gain.sum()),unseen_pool_gain_bits_vs_COUNT=float(gain[unseen].sum()),positive_gain_bits_vs_COUNT=float(gain[hits].sum()),negative_gain_bits_vs_COUNT=float(gain[~hits].sum()),unseen_hit_gain_bits_vs_COUNT=float(gain[newhit].sum()),per_doc_gain_bits_vs_COUNT=[float(gain[doc==d].sum()) for d in docs]);assert np.max(np.abs(gain[~hits]))<1e-10
controls=['COUNT_ROUTE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','TRUE_SWAP'];perdoc=np.array([scores['TRUE']['per_doc_gain_bits_vs_COUNT']])-np.array([scores[k]['per_doc_gain_bits_vs_COUNT'] for k in controls]);ix=np.random.default_rng(7901).integers(0,len(docs),(2000,len(docs)));draws=perdoc[:,ix].sum(axis=2);ci_count=np.quantile(draws[0],[.025,.975]).tolist();ci_best=np.quantile(draws.min(axis=0),[.025,.975]).tolist();nw={r['w'] for r in ev if r['unseen_hit']};nd={r['doc'] for r in ev if r['unseen_hit']}
gates=dict(sample=len(nw)>=20 and len(nd)>=8,whole=all(scores['TRUE']['loss_bits']<scores[k]['loss_bits'] for k in controls),unseen_pool=all(scores['TRUE']['unseen_pool_gain_bits_vs_COUNT']>scores[k]['unseen_pool_gain_bits_vs_COUNT'] for k in controls),doc_COUNT_CI=ci_count[0]>0,doc_best_control_CI=ci_best[0]>0)
status='INCONCLUSIVE_SAMPLE' if not gates['sample'] else 'LIMITED_JOINT_BINDING_GAIN' if all(gates.values()) else 'NO_GAIN_IN_CERTIFIED_BINDING_SCOPE'
np.savez_compressed(o.H/'PREDICTIONS.npz',**pred);np.savez_compressed(o.H/'EVAL_THETA.npz',**theta)
o.save('RESULT.json',dict(status=status,gates=gates,scores=scores,certificates=certs,TRUE_COUNT_doc_CI_bits=ci_count,TRUE_best_control_doc_CI_bits=ci_best,unseen_copy_word_types=len(nw),unseen_copy_docs=len(nd),total_Newton_updates=used,TRAIN_accuracy_nats=.01,all_TRAIN_models_certified=True,scope='same fixed B79 programme language at certified regularized TRAIN accuracy; exposed development evaluation, no whole-GLIM/optimal-EVAL/total-cost/Transformer claim',stage2_checklist_percent=83,goal_percent=0))
print(json.dumps(dict(status=status,gates=gates,extra_bits={k:s['gain_bits_vs_COUNT'] for k,s in scores.items()},BPC={k:s['BPC'] for k,s in scores.items()},certificates=certs,COUNT_CI=ci_count,best_CI=ci_best),ensure_ascii=False))
