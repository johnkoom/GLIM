import core as c
import json,math
from collections import defaultdict
import numpy as np
H=c.HERE;OLD=c.OLD
lock=json.loads((H/'LOCK.json').read_text(encoding='utf8'))
for name,digest in lock['inputs'].items():assert c.sha(c.ROOT/name)==digest
for name,digest in lock['code'].items():assert c.sha(H/name)==digest
reg=json.loads((OLD/'REGISTRY.json').read_text(encoding='utf8'));train=reg['TRAIN_docs'];evaluation=reg['EVAL_docs'];docs={}
with (c.ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').open(encoding='utf8') as f:
    for i,line in enumerate(f):
        if i in train:docs[i]=json.loads(line)
with np.load(OLD/'TRAIN_ROWS.npz') as z:tdoc=z['doc'];ty=z['y']
with np.load(OLD/'TRAIN_CACHE.npz') as z:tp=z['p']
tr,L,boundary,known=c.make(docs,train,tdoc,ty,tp)
models=c.fitting(L,tr)
# Same loss matrix/keys re-created independently from TOKEN word strings.
tokenkeys=[c.rgs(list(reversed(r['sources']))) for r in tr];keys,tw=c.localfit(L,tokenkeys,np.asarray(models[0]['global']))
rg=[m for m in models if m['kind']=='RGS'][0]
assert keys==rg['keys'] and np.array_equal(tw,np.asarray(rg['weights']))
c.save('MODEL.json',models);c.save('BOUNDARY.json',boundary);c.save('TRAIN_WORDS.json',sorted(known));c.save('TRAIN_RECORDS.json',c.serial(tr))
np.savez_compressed(H/'TRAIN_L.npz',L=L)
c.save('TRAIN_FREEZE.json',dict(files={n:c.sha(H/n) for n in ['MODEL.json','BOUNDARY.json','TRAIN_WORDS.json','TRAIN_RECORDS.json','TRAIN_L.npz']},TRAIN_docs=train,EVAL_docs=evaluation,identity_native_token_fit_equal=True))
# Only now parse EVAL and load its archived base point probabilities.
with (c.ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').open(encoding='utf8') as f:
    for i,line in enumerate(f):
        if i in evaluation:docs[i]=json.loads(line)
with np.load(OLD/'EVAL_ROWS.npz') as z:edoc=z['doc'];ey=z['y']
with np.load(OLD/'EVAL_PROBABILITIES.npz') as z:ep=z['parent']
ev,EL,_,_=c.make(docs,evaluation,edoc,ey,ep,boundary,known)
scores={};preds={'BASE':EL[:,0]};unseen=np.asarray([r['unseen_pool'] for r in ev]);copied=np.asarray([r['hit'].any() for r in ev]);negative=~copied
for m in models:preds[m['kind']]=c.posterior(EL,c.weights(m,ev))[1]
base=preds['BASE'];docids=np.asarray([r['doc'] for r in ev]);factor=math.log(2)
for name,ll in preds.items():
    gain=(ll-base)/factor
    scores[name]=dict(loss_bits=float(-ll.sum()/factor),BPC=float(-ll.sum()/factor/len(ey)),gain_bits=float(gain.sum()),unseen_pool_gain_bits=float(gain[unseen].sum()),negative_gain_bits=float(gain[negative].sum()),positive_gain_bits=float(gain[copied].sum()),EOS_chunk_gain_bits=float(gain[np.asarray([r['d']==c.EOS for r in ev])].sum()),per_doc_gain_bits=[float(gain[docids==d].sum()) for d in sorted(evaluation)])
new=[r for r in ev if r['unseen_hit']];nw=sorted({r['w'] for r in new});nd=sorted({r['doc'] for r in new})
sample=len(nw)>=20 and len(nd)>=8
diff=np.asarray(scores['RGS']['per_doc_gain_bits'])-np.asarray(scores['GLOBAL']['per_doc_gain_bits']);rng=np.random.default_rng(7701);boot=diff[rng.integers(0,len(diff),(2000,len(diff)))].sum(axis=1);ci=np.quantile(boot,[.025,.975]).tolist()
gates=dict(sample=sample,overall=all(scores['RGS']['loss_bits']<scores[n]['loss_bits'] for n in ['BASE','FREQ','GLOBAL','COUNT_ROUTE']),unseen_pool=all(scores['RGS']['unseen_pool_gain_bits']>scores[n]['unseen_pool_gain_bits'] for n in ['BASE','FREQ','GLOBAL','COUNT_ROUTE']),doc_CI=ci[0]>0)
status='INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_GAIN_IN_RGS_COPY_SCOPE' if all(gates.values()) else 'NO_GAIN_IN_RGS_COPY_SCOPE'
payload={}
for m in models:
    keys=m.get('keys',[]);payload[m['kind']]=dict(keys=len(keys),probability_values=9*(1+len(keys)),float64_probability_bytes=72*(1+len(keys)),key_value_bytes=sum(len(k) for k in keys),key_offset_bytes=4*(len(keys)+1))
c.save('EVAL_RECORDS.json',c.serial(ev));np.savez_compressed(H/'EVAL_L.npz',L=EL);np.savez_compressed(H/'PREDICTIONS.npz',**preds)
c.save('RESULT.json',dict(status=status,gates=gates,scores=scores,TRAIN_chunks=len(tr),EVAL_chunks=len(ev),TRAIN_symbols=len(ty),EVAL_symbols=len(ey),EVAL_text_characters=int(np.sum(ey!=c.EOS)),unseen_pool_chunks=int(unseen.sum()),unseen_copied_target_events=len(new),unseen_copied_target_words=nw,unseen_copied_target_docs=nd,positive_copy_events=int(copied.sum()),RGS_GLOBAL_doc_CI_bits=ci,model_payload=payload,MODEL_frozen_before_EVAL=True,quality_identity_equivalent=True,scope='exposed development RGS literal-copy routing; no semantic or GLIM-owned quality/total-cost/Transformer win',goal_percent=0,stage2_checklist_percent=83))
print((H/'RESULT.json').read_text(encoding='utf8'))
