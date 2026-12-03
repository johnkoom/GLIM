import core as c
import json,math,time
from collections import Counter
import numpy as np
lock=c.read(c.H/'LOCK.json')
for n,v in lock['inputs'].items():assert c.sha(c.ROOT/n)==v
for n,v in lock['code'].items():assert c.sha(c.H/n)==v
tr=c.read(c.OLD/'TRAIN_RECORDS.json');lex,counts=c.lexicon(tr);anchors=c.anchored(tr);q,a,valid=c.descriptors(tr,anchors,lex)
prior=np.asarray(next(m['global'] for m in c.read(c.OLD/'MODEL.json') if m['kind']=='GLOBAL'))
with np.load(c.OLD/'TRAIN_L.npz') as z:L=z['L']
models={};traces={}
for kind in c.KINDS:
    beta,trace=c.fit(q,a,valid,kind,prior,L);models[kind]=beta;traces[kind]=trace
c.save('LEXICON.json',dict(words=lex,counts={w:counts[w] for w in lex},OTHER=0,EMPTY=65,NULL=66))
c.save('TRAIN_ANCHORS.json',anchors);c.save('FIT_TRACES.json',traces);np.savez_compressed(c.H/'MODELS.npz',**models,prior=prior)
c.save('TRAIN_FREEZE.json',dict(files={n:c.sha(c.H/n) for n in ['LEXICON.json','TRAIN_ANCHORS.json','FIT_TRACES.json','MODELS.npz']},TRAIN_source_records_sha256=c.sha(c.OLD/'TRAIN_RECORDS.json'),EVAL_semantic_content_not_used=True))
# Frozen models now read exposed EVAL, no parameter update.
ev=c.read(c.OLD/'EVAL_RECORDS.json');ea=c.anchored(ev);eq,aa,vv=c.descriptors(ev,ea,lex)
with np.load(c.OLD/'EVAL_L.npz') as z:EL=z['L']
with np.load(c.OLD/'PREDICTIONS.npz') as z:pred={name:z[name] for name in ['BASE','GLOBAL','COUNT_ROUTE']}
theta={}
for kind,beta in models.items():
    action_anchor=c.permute(aa,vv) if kind=='SHUFFLE_BIND' else aa
    th,_,ll=c.distributions(beta,eq,action_anchor,vv,kind,prior,EL);theta[kind]=th;pred[kind]=ll
theta['BOUND_SWAP'],_,pred['BOUND_SWAP']=c.distributions(models['BOUND'],eq,c.permute(aa,vv),vv,'BOUND',prior,EL)
select=c.diagnostic_theta(theta['ADDITIVE'],theta['BOUND'],vv);gate=c.diagnostic_theta(theta['BOUND'],theta['ADDITIVE'],vv)
pred['SELECT_ONLY']=c.logmixture(select,EL);pred['GATE_ONLY']=c.logmixture(gate,EL)
hits=np.asarray([any(r['hit']) for r in ev]);unseen=np.asarray([r['unseen_pool'] for r in ev]);newhit=np.asarray([r['unseen_hit'] for r in ev]);doc=np.asarray([r['doc'] for r in ev]);docs=sorted(set(doc.tolist()));N=40088
assert abs((pred['SELECT_ONLY']-pred['ADDITIVE'])[~hits]).max()<1e-11
scores={};root=pred['GLOBAL'];fac=math.log(2)
for name,ll in pred.items():
    gain=(ll-root)/fac;scores[name]=dict(loss_bits=float(-ll.sum()/fac),BPC=float(-ll.sum()/fac/N),gain_bits_vs_GLOBAL=float(gain.sum()),unseen_pool_gain_bits_vs_GLOBAL=float(gain[unseen].sum()),positive_gain_bits_vs_GLOBAL=float(gain[hits].sum()),negative_gain_bits_vs_GLOBAL=float(gain[~hits].sum()),unseen_hit_gain_bits_vs_GLOBAL=float(gain[newhit].sum()),per_doc_gain_bits_vs_GLOBAL=[float(gain[doc==d].sum()) for d in docs])
diff=(pred['BOUND']-pred['ADDITIVE'])/fac;perdoc=np.asarray([diff[doc==d].sum() for d in docs]);rng=np.random.default_rng(7801);ci=np.quantile(perdoc[rng.integers(0,len(docs),(2000,len(docs)))].sum(axis=1),[.025,.975]).tolist()
newwords=sorted({r['w'] for r in ev if r['unseen_hit']});newdocs=sorted({r['doc'] for r in ev if r['unseen_hit']})
compare=['GLOBAL','COUNT_ROUTE','QUERY_ONLY','ANCHOR_ONLY','ADDITIVE','UNBOUND','SHUFFLE_BIND','BOUND_SWAP']
gates=dict(sample=len(newwords)>=20 and len(newdocs)>=8,whole=all(scores['BOUND']['loss_bits']<scores[n]['loss_bits'] for n in compare),unseen_pool=all(scores['BOUND']['unseen_pool_gain_bits_vs_GLOBAL']>scores[n]['unseen_pool_gain_bits_vs_GLOBAL'] for n in compare),doc_CI=ci[0]>0,source_choice=scores['SELECT_ONLY']['loss_bits']<scores['ADDITIVE']['loss_bits'])
status='INCONCLUSIVE_SAMPLE' if not gates['sample'] else 'LIMITED_BOUND_GAIN' if all(gates.values()) else 'NO_GAIN_IN_RAW_ANCHOR_BINDING_SCOPE'
support=dict(TRAIN_chunks=len(tr),EVAL_chunks=len(ev),TRAIN_query_lexical=int(np.sum((q>0)&(q<=64))),EVAL_query_lexical=int(np.sum((eq>0)&(eq<=64))),TRAIN_anchor_lexical=int(np.sum(valid&(a>0)&(a<=64))),EVAL_anchor_lexical=int(np.sum(vv&(aa>0)&(aa<=64))),TRAIN_anchor_NULL=int(np.sum(valid&(a==66))),EVAL_anchor_NULL=int(np.sum(vv&(aa==66))),TRAIN_query_anchor_pair_addresses=len(set(zip(np.broadcast_to(q[:,None],a.shape)[valid].tolist(),a[valid].tolist()))),EVAL_query_anchor_pair_addresses=len(set(zip(np.broadcast_to(eq[:,None],aa.shape)[vv].tolist(),aa[vv].tolist()))))
c.save('EVAL_ANCHORS.json',ea);np.savez_compressed(c.H/'PREDICTIONS.npz',**pred);np.savez_compressed(c.H/'EVAL_THETA.npz',**theta,SELECT_ONLY=select,GATE_ONLY=gate)
support['TRAIN_swapped_address_chunks']=int(np.any((a!=c.permute(a,valid))&valid,axis=1).sum());support['EVAL_swapped_address_chunks']=int(np.any((aa!=c.permute(aa,vv))&vv,axis=1).sum())
c.save('RESULT.json',dict(status=status,gates=gates,scores=scores,BOUND_ADDITIVE_doc_CI_bits=ci,support=support,unseen_copy_word_types=len(newwords),unseen_copy_docs=len(newdocs),regularizer_L2=4,iterations=40,MODEL_frozen_before_EVAL=True,parameters_per_array=c.SIZE,float64_payload_per_array=c.SIZE*8,stored_coefficients={k:int(np.sum(np.abs(b)>1e-12)) for k,b in models.items()},SELECT_ONLY_negative_max_log_difference=float(np.max(np.abs((pred['SELECT_ONLY']-pred['ADDITIVE'])[~hits]))),scope='raw lexical anchor contextual-copy prototype; no semantic query discovery/GLIM-owned quality/total-cost/Transformer win',stage2_checklist_percent=83,goal_percent=0))
print(json.dumps(dict(status=status,gates=gates,BPC={n:s['BPC'] for n,s in scores.items()},extra_bits={n:s['gain_bits_vs_GLOBAL'] for n,s in scores.items()},BOUND_ADDITIVE_doc_CI_bits=ci,support=support),ensure_ascii=False))
