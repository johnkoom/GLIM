import core as k
import numpy as np,math,time
start=time.perf_counter();k.verify();assert k.read(k.H/'NUMERICAL_SMOKE.json')['status']=='PASS'
model=k.read(k.B85/'MODEL.json');split=k.read(k.B85/'FIT_SPLIT.json');train=k.read(k.old.B77/'TRAIN_RECORDS.json')
fit=[train[i] for i in split['FIT_indices']];ca=k.old.cache(fit,model['base'],model['vocab'])
b,a,valid,prior=k.sources(model,fit);rng=np.random.default_rng(8601);shuffled=rng.permutation(model['c']).tolist()
gs=k.groups(model,b,a,valid,shuffled);new=dict(shuffled_context=shuffled,theta={},certificates={})
for arm in k.ARMS:
    k.CURRENT_ARM=arm
    if arm=='NONE_MASS':
        cache=k.read(k.H/'CENTERED_NONE_MASS_MODEL.json');theta=np.asarray(cache['theta']);cert=cache['certificate'];assert cert['max_abs_gradient']<=.001
    else:theta,cert=k.fit(gs[arm],prior[valid],k.old.subset(ca,valid),k.COUNTS[arm])
    new['theta'][arm]=theta.tolist();new['certificates'][arm]=cert
k.write('MODEL.json',new);frozen=k.sha(k.H/'MODEL.json');k.write('TRAIN_FREEZE.json',dict(MODEL_sha256=frozen,seconds=time.perf_counter()-start,no_new_hidden_EVAL_scores_before_freeze=True))
score={};support={};cis={};gates={};saved={};elig={}
names=('JOINT','REF_SOURCE_EXACT')+k.ARMS[1:]
for name,rows in [('HIDDEN',[train[i] for i in split['HIDDEN_indices']]),('EVAL',k.read(k.old.B77/'EVAL_RECORDS.json'))]:
    pred,good=k.predict(model,new,rows);ref=pred['REF_SOURCE_EXACT']
    with np.load(k.B85/'LOG_PROBABILITIES.npz') as previous:assert np.max(np.abs(ref-previous[name+'_SOURCE_EXACT']))<1e-12
    docs=sorted({int(r['doc']) for r in rows});d=np.array([r['doc'] for r in rows]);N=sum(len(r['w'])+1 for r in rows)
    known=set(model['vocab']);oov=np.array([r['w'] not in known for r in rows]);score[name]={};per=[]
    for arm in names:
        gain=(pred[arm]-ref)/math.log(2);pd=[float(gain[d==doc].sum()) for doc in docs];per.append(pd)
        score[name][arm]=dict(loss_bits=float(-pred[arm].sum()/math.log(2)),BPC=float(-pred[arm].sum()/math.log(2)/N),
            gain_bits_vs_REF=float(gain.sum()),eligible_gain_bits_vs_REF=float(gain[good].sum()),fallback_gain_bits_vs_REF=float(gain[~good].sum()),
            OOV_gain_bits_vs_REF=float(gain[oov].sum()),per_doc_gain_bits=pd)
    ix=np.random.default_rng(8603 if name=='HIDDEN' else 8604).integers(0,len(docs),(2000,len(docs)))
    boot=np.array(per)[:,ix].sum(axis=2);ci=np.quantile(boot[0]-boot[1:].max(axis=0),[.025,.975]).tolist();cis[name]=ci
    cells={k.old.args(r) for r,g in zip(rows,good) if g};edocs={int(r['doc']) for r,g in zip(rows,good) if g}
    gates[name]=dict(strongest=score[name]['JOINT']['loss_bits']<min(score[name][arm]['loss_bits'] for arm in names[1:]),
        eligible=score[name]['JOINT']['eligible_gain_bits_vs_REF']>0,doc_CI=ci[0]>0,sample=len(cells)>=20 and len(edocs)>=8)
    support[name]=dict(rows=len(rows),symbols=N,eligible_rows=int(good.sum()),fallback_rows=int((~good).sum()),eligible_cells=len(cells),eligible_docs=len(edocs),OOV_rows=int(oov.sum()),docs=docs)
    saved.update({name+'_'+arm:lp for arm,lp in pred.items()});elig[name]=good
assert k.sha(k.H/'MODEL.json')==frozen
np.savez_compressed(k.H/'LOG_PROBABILITIES.npz',**saved);np.savez_compressed(k.H/'ELIGIBILITY.npz',**elig)
status='LIMITED_SIGNAL_IN_RELATIVE_RULE_SCOPE' if all(all(g.values()) for g in gates.values()) else 'INCONCLUSIVE_TRANSFER_SAMPLE' if all(all(v for n,v in g.items() if n!='sample') for g in gates.values()) else 'NO_GAIN_IN_RELATIVE_RULE_SCOPE'
k.write('RESULT.json',dict(status=status,scores=score,support=support,strongest_control_doc_CI_bits=cis,gates=gates,certificates=new['certificates'],
    FIT_rows=len(fit),FIT_eligible_rows=int(valid.sum()),coefficient_counts={arm:(k.COUNTS[arm] if arm=='NONE_MASS' else k.COUNTS[arm]*len(model['vocab'])) for arm in k.ARMS},
    MODEL_file_bytes=(k.H/'MODEL.json').stat().st_size,source_parent_float64_bytes=int(np.asarray(model['models']['SOURCE_EXACT']).nbytes),
    inherited_source_context_memberships=len(model['z'])+len(model['c']),runtime_seconds=time.perf_counter()-start,stage2_percent=83,goal_percent=0,
    scope='shared relative latent-action rules over frozen learned classes and source-specific offsets; development only; no GLIM structural or Transformer claim'))
print(status)
for name in score:print(name,{a:round(s['gain_bits_vs_REF'],6) for a,s in score[name].items()},cis[name])

