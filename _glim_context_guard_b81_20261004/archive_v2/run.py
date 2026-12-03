import core as b
import json
import numpy as np
b.verify();c=b.c;o=b.o
with np.load(b.B79/'CODEBOOK.npz') as z:books={k:z[k] for k in z.files}
tr=b.read(b.B77/'TRAIN_RECORDS.json');reads=c.trace(tr);p=c.common(tr);hit=np.array([any(r['hit']) for r in tr]);models={};certs={};groups={};guards={};support={};used=0;path=b.H/'NEWTON_TRACE.jsonl'
if path.exists():used=sum(json.loads(line)['update'] for line in path.read_text(encoding='utf8').splitlines())
with np.load(b.B77/'TRAIN_L.npz') as z:L=z['L']
with np.load(b.B79/'TRAIN_MATCHES.npz') as matches,np.load(b.B80/'MODELS.npz') as warm:
    for kind in b.KINDS:
        mk=b.matchkind(kind);G=b.guard(reads,books,kind);guards[kind]=G;count=1 if kind=='GUARD_REMOVED9' else 9;model=[];certs[kind]={};nexperts=1+matches[mk].shape[1]*8;prior=b.prior_for(kind,nexperts)
        for key in range(count):
            selected=hit&(G==key);F=b.expert_matrix(matches[mk][selected],p[selected],L[selected]);name=kind+'__'+str(key)
            def callback(item):
                item.update(kind=kind,guard=key)
                with path.open('a',encoding='utf8') as f:f.write(json.dumps(item)+'\n')
            already=sum(json.loads(line)['update'] for line in path.read_text(encoding='utf8').splitlines() if json.loads(line)['kind']==kind and json.loads(line)['guard']==key) if path.exists() else 0
            accuracy=.01 if kind=='GUARD_REMOVED9' else .01/9
            checkpoint=b.H/(name+'_CHECKPOINT.npz');start=warm[mk]
            if checkpoint.exists():
                with np.load(checkpoint) as z:start=z['pi']
            pi,inverse,cert=b.fit(F,prior,start,callback,min(max(100-already,0),max(1000-used,0)),accuracy);used+=cert['updates'];cert.update(previous_updates=already,all_attempt_updates=already+cert['updates']);model.append(pi);certs[kind][str(key)]=cert;groups[name]=inverse
            np.savez_compressed(b.H/(name+'_CHECKPOINT.npz'),pi=pi,inverse=inverse)
        models[kind]=np.array(model);support[kind]=dict(all_rows=np.bincount(G,minlength=count).tolist(),positive_rows=np.bincount(G[hit],minlength=count).tolist(),scalar_pi_entries=int(models[kind].size))
assert used<=1000
b.save('TRAIN_CERTIFICATES.json',certs);b.save('TRAIN_SUPPORT.json',support);np.savez_compressed(b.H/'MODELS.npz',**models);np.savez_compressed(b.H/'TRAIN_GROUPS.npz',**groups);np.savez_compressed(b.H/'TRAIN_GUARDS.npz',**guards)
certified=all(v['certified'] for cells in certs.values() for v in cells.values())
b.save('TRAIN_FREEZE.json',dict(all_models_certified=certified,whole_model_objective_accuracy_nats=.01,files={n:b.sha(b.H/n) for n in ['TRAIN_CERTIFICATES.json','TRAIN_SUPPORT.json','MODELS.npz','TRAIN_GROUPS.npz','TRAIN_GUARDS.npz','NEWTON_TRACE.jsonl']},EVAL_semantic_content_not_used=True))
if not certified:
    b.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',certificates=certs,EVAL_not_read=True,stage2_checklist_percent=83,goal_percent=0));print('INCONCLUSIVE_OPTIMIZATION');raise SystemExit(0)
assert np.array_equal(models['TRUE'],models['JAMO']) and np.array_equal(guards['TRUE'],guards['JAMO'])
ev=b.read(b.B77/'EVAL_RECORDS.json');er=c.trace(ev);ep=c.common(ev);theta={};evalguards={}
with np.load(b.B77/'EVAL_L.npz') as z:EL=z['L']
with np.load(b.B80/'PREDICTIONS.npz') as z:pred={'COUNT_ROUTE':z['COUNT_ROUTE'],'GLOBAL_TRUE':z['TRUE']}
with np.load(b.B79/'EVAL_MATCHES.npz') as matches:
    for kind in b.KINDS:
        evalguards[kind]=b.guard(er,books,kind);theta[kind]=b.distribution(models[kind],matches[b.matchkind(kind)],ep,evalguards[kind]);pred[kind]=c.score(theta[kind],EL)
    theta['TRUE_SWAP']=b.distribution(models['TRUE'],matches['TRUE_SWAP'],ep,evalguards['TRUE']);pred['TRUE_SWAP']=c.score(theta['TRUE_SWAP'],EL)
assert np.array_equal(pred['TRUE'],pred['JAMO'])
np.savez_compressed(b.H/'PREDICTIONS.npz',**pred);np.savez_compressed(b.H/'EVAL_THETA.npz',**theta);np.savez_compressed(b.H/'EVAL_GUARDS.npz',**evalguards)
result=b.metrics(pred,ev,evalguards,certs);result.update(total_Newton_updates=used,all_TRAIN_models_certified=True,whole_model_TRAIN_objective_accuracy_nats=.01,stage2_checklist_percent=83,goal_percent=0,scope='guard-specific programme/source mixture; same exposed development EVAL, no independent final generalization/ownership/total-cost/Transformer claim');b.save('RESULT.json',result)
print(json.dumps(dict(status=result['status'],gates=result['gates'],extra_bits={k:v['gain_bits_vs_COUNT'] for k,v in result['scores'].items()},COUNT_CI=result['TRUE_COUNT_doc_CI_bits'],best_CI=result['TRUE_best_control_doc_CI_bits'],updates=used)))
