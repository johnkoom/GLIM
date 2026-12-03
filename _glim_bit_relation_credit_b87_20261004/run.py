import core as k
import numpy as np,math,time
start=time.perf_counter();k.verify();assert k.read(k.H/'SMOKE.json')['status']=='PASS';books=k.codebooks();parent=k.read(k.B85/'MODEL.json');split=k.read(k.B85/'FIT_SPLIT.json');train=k.read(k.old.B77/'TRAIN_RECORDS.json')
fit=[train[i] for i in split['FIT_indices']];active,pri,codes=k.input_state(parent,fit,books);assert int(active.sum())>=512
docs=sorted({int(r['doc']) for r in fit});docfold={d:i%2 for i,d in enumerate(docs)};fold=np.array([docfold[int(r['doc'])] for r in fit])[active];xc={f:x[active] for f,x in codes.items()};ca=k.old.cache(fit,parent['base'],parent['vocab'])
support=dict(FIT_rows=len(fit),FIT_active_rows=int(active.sum()),FIT_docs=len(docs),fold_rows=np.bincount(fold,minlength=2).tolist(),shortlists={})
for f in k.FAMILIES:support['shortlists'][f]={str(role):dict(kept=k.shortlist(xc,f,role)[0],unique_FIT_partitions=k.shortlist(xc,f,role)[1]) for role in (0,1)}
k.write('INPUT_SUPPORT.json',support)
model=k.fit_routes(pri[active],k.old.subset(ca,active),xc,fold,'NATURAL');model['input_support']=support;k.write('MODEL.json',model);freeze=k.sha(k.H/'MODEL.json');k.write('TRAIN_FREEZE.json',dict(MODEL_sha256=freeze,seconds=time.perf_counter()-start,new_hidden_EVAL_scores_used_to_select=False))
fit_source={k.old.args(r)[1] for r in fit};fit_context={k.old.args(r)[0] for r in fit};vocab=set(parent['vocab'])
scores={};supports={};gates={};cis={};saved={};elig={};names=('TRUE_PAIR',)+k.PRIMARY_CONTROLS
for name,rows in [('HIDDEN',[train[i] for i in split['HIDDEN_indices']]),('EVAL',k.read(k.old.B77/'EVAL_RECORDS.json'))]:
    pred,on,_,_=k.predict(parent,model,rows,books)
    with np.load(k.B85/'LOG_PROBABILITIES.npz') as archive:assert np.max(abs(pred['REF']-archive[name+'_SOURCE_EXACT']))<1e-12
    ds=sorted({int(r['doc']) for r in rows});d=np.array([r['doc'] for r in rows]);N=sum(len(r['w'])+1 for r in rows)
    source_novel=np.array([k.old.args(r)[1] not in fit_source for r in rows]);context_novel=np.array([k.old.args(r)[0] not in fit_context for r in rows]);novel=(source_novel|context_novel)&on;unknown=np.array([r['w'] not in vocab for r in rows]);scores[name]={};per={}
    for arm,lp in pred.items():
        gain=(lp-pred['REF'])/math.log(2);pd=[float(gain[d==doc].sum()) for doc in ds];per[arm]=pd
        scores[name][arm]=dict(loss_bits=float(-lp.sum()/math.log(2)),BPC=float(-lp.sum()/math.log(2)/N),gain_bits_vs_REF=float(gain.sum()),active_gain_bits_vs_REF=float(gain[on].sum()),fallback_gain_bits_vs_REF=float(gain[~on].sum()),
            novel_source_input_gain_bits_vs_REF=float(gain[source_novel&on].sum()),novel_context_input_gain_bits_vs_REF=float(gain[context_novel&on].sum()),novel_either_input_gain_bits_vs_REF=float(gain[novel].sum()),OOV_output_gain_bits_vs_REF=float(gain[unknown].sum()),per_doc_gain_bits=pd)
    ix=np.random.default_rng(8703 if name=='HIDDEN' else 8704).integers(0,len(ds),(2000,len(ds)));boot=np.array([per[x] for x in names])[:,ix].sum(axis=2);ci=np.quantile(boot[0]-boot[1:].max(axis=0),[.025,.975]).tolist();cis[name]=ci
    cells={k.old.args(r) for r,a in zip(rows,on) if a};adocs={int(r['doc']) for r,a in zip(rows,on) if a};desc=model['models']['TRUE_PAIR']['descriptor'];two=bool(desc and len(desc)==2)
    gates[name]=dict(two_roles=two,strongest=scores[name]['TRUE_PAIR']['loss_bits']<min(scores[name][a]['loss_bits'] for a in k.PRIMARY_CONTROLS),active_gain=scores[name]['TRUE_PAIR']['active_gain_bits_vs_REF']>0,doc_CI=ci[0]>0,sample=len(cells)>=20 and len(adocs)>=8)
    supports[name]=dict(rows=len(rows),symbols=N,active_rows=int(on.sum()),fallback_rows=int((~on).sum()),active_cells=len(cells),active_docs=len(adocs),novel_source_input_rows=int((source_novel&on).sum()),novel_context_input_rows=int((context_novel&on).sum()),novel_either_input_rows=int(novel.sum()),OOV_output_rows=int(unknown.sum()),docs=ds)
    saved.update({name+'_'+a:lp for a,lp in pred.items()});elig[name]=on
assert k.sha(k.H/'MODEL.json')==freeze;np.savez_compressed(k.H/'LOG_PROBABILITIES.npz',**saved);np.savez_compressed(k.H/'ACTIVATION.npz',**elig)
status='LIMITED_SIGNAL_IN_NATIVE_RULE_ROUTING_SCOPE' if all(all(g.values()) for g in gates.values()) else 'INCONCLUSIVE_TRANSFER_SAMPLE' if all(all(x for n,x in g.items() if n!='sample') for g in gates.values()) else 'NO_GAIN_IN_NATIVE_RULE_ROUTING_SCOPE'
k.write('RESULT.json',dict(status=status,scores=scores,support=supports,gates=gates,strongest_control_doc_CI_bits=cis,selected_descriptors={a:m['descriptor'] for a,m in model['models'].items()},certificates={a:m['certificate'] for a,m in model['models'].items()},FIT_support=support,
    deployed_parameter_float64_payload_bytes={a:8*len(m['free_parameters']) for a,m in model['models'].items()},routing_word_membership_dictionary_entries=0,source_parent_float64_bytes=int(np.asarray(parent['models']['SOURCE_EXACT']).nbytes),
    all_arm_MODEL_JSON_bytes=(k.H/'MODEL.json').stat().st_size,runtime_seconds=time.perf_counter()-start,stage2_percent=83,goal_percent=0,scope='native predicate router learnt from wholeword residual; exposed development; no ownership, total-cost or Transformer claim'))
print(status,support['FIT_active_rows'])
for name in scores:print(name,{a:round(s['gain_bits_vs_REF'],6) for a,s in scores[name].items()},cis[name])
