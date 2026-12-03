import core_v2 as k
import numpy as np,math
k.verify();model=k.read(k.H/'MODEL.json');result=k.read(k.H/'RESULT.json');split=k.read(k.H/'FIT_SPLIT.json');freeze=k.read(k.H/'TRAIN_FREEZE.json');records=k.read(k.B77/'TRAIN_RECORDS.json')
for n,d in freeze['files'].items():assert k.sha(k.H/n)==d
assert set(split['FIT_indices']).isdisjoint(split['HIDDEN_indices']);fit=[records[i] for i in split['FIT_indices']];assert model['vocab']==k.vocabulary(fit) and model['base']==k.base(fit);assert (model['source'],model['context'])==k.eligibility(fit)
fitcells={k.args(r) for r in fit};hidden=[records[i] for i in split['HIDDEN_indices']];assert not fitcells&{k.args(r) for r in hidden};assert all(k.hidden(r) for r in hidden)
stop=model['base']['stop'];assert 0<stop<=1 and abs(sum(model['base']['boundary'].values())-1)<1e-12;chars=model['base']['chars'];U=model['base']['nonboundary_alphabet'];observed=len(chars);sum_char=(sum(chars.values())+observed/U+(U-observed)/U)/(model['base']['char_total']+1);assert abs(sum_char-1)<1e-12
for key in ('joint','random_joint','source_class','context_class'):
    w=np.asarray(model[key]);assert np.all(w>0) and np.max(np.abs(w.sum(axis=1)-1))<1e-12
for key,w in model['models'].items():assert np.max(np.abs(np.asarray(w).sum(axis=1)-1))<1e-12
allcert=list(model['certificates'].values())+[t['certificate'] for t in model['class_trace'] if 'certificate' in t];assert max(c['gap_nats'] for c in allcert)<=.01
# Recreate each final model's gradient counts directly, independently of EM iteration.
ca=k.cache(fit,model['base'],model['vocab']);prior=np.asarray(model['global_weights']);bi,ai=k.indices(fit,model['source'],model['context']);valid=(bi>=0)&(ai>=0);z=np.asarray(model['z']);c=np.asarray(model['c']);checks=[]
for name,w,groups,take,alpha,pprior in [('JOINT',model['joint'],z[bi[valid]]*4+c[ai[valid]],valid,64,prior),('SOURCE_CLASS',model['source_class'],z[bi[valid]],valid,64,prior),('CONTEXT_CLASS',model['context_class'],c[ai[valid]],valid,64,prior)]:
    w=np.asarray(w);cc=k.subset(ca,take);ll=k.likelihood(w,groups,cc);grad=np.zeros_like(w)
    for i,g in enumerate(groups):
        r=math.exp(cc['lp0'][i]+math.log(w[g,0])-ll[i]);grad[g,0]+=r/w[g,0]
        if cc['cat'][i]>0:grad[g,cc['cat'][i]]+=(1-r)/w[g,cc['cat'][i]]
    grad+=alpha*pprior[None,:]/w;gap=float(np.maximum(0,grad.max(axis=1)-np.sum(w*grad,axis=1)).sum());assert gap<=.01000001;checks.append(dict(name=name,gap_nats=gap))
replay={};worst=0.
for name,rows in [('HIDDEN',hidden),('EVAL',k.read(k.B77/'EVAL_RECORDS.json'))]:
    p,eligible=k.predict(model,rows);symbolN=sum(len(r['w'])+1 for r in rows);doc=np.array([r['doc'] for r in rows]);docs=sorted(set(doc));perdoc=[]
    with np.load(k.H/'LOG_PROBABILITIES.npz') as saved:
        for arm in k.NAMES:err=float(np.max(np.abs(p[arm]-saved[name+'_'+arm])));assert err<1e-12;worst=max(worst,err)
    for arm in k.NAMES:
        score=result['scores'][name][arm];gain=(p[arm]-p['GLOBAL'])/math.log(2);assert abs(-p[arm].sum()/math.log(2)-score['loss_bits'])<1e-8;assert abs(-p[arm].sum()/math.log(2)/symbolN-score['BPC'])<1e-12;assert abs(gain[eligible].sum()-score['eligible_gain_bits_vs_GLOBAL'])<1e-8;perdoc.append([gain[doc==d].sum() for d in docs])
    rng=np.random.default_rng(8503 if name=='HIDDEN' else 8504);ix=rng.integers(0,len(docs),(2000,len(docs)));boot=np.asarray(perdoc)[:,ix].sum(axis=2);ci=np.quantile(boot[0]-boot[1:].max(axis=0),[.025,.975]);assert np.max(np.abs(ci-result['strongest_control_doc_CI_bits'][name]))<1e-8
# Native word-program roundtrip and alternative address relabeling preserves all identities.
words=set(model['vocab'])|set(model['source'])|set(model['context']);programs=[k.program(w) for w in sorted(words)];assert len(set(programs))==len(words)
for w,p in zip(sorted(words),programs):assert ''.join(k.enc.decode_syllable(format(v,'058b')) if t else chr(v) for t,v in p)==w
k.write('AUDIT.json',dict(status='PASS',FIT_only_base_vocabulary_eligibility=True,whole_input_cells_disjoint=True,fullword_all_length_boundary_mass_normalized=True,all_model_probability_rows_normalized=True,fixed_class_gradient_gap_checks=checks,not_global_clustering_optimality=True,probability_replay_max_error=worst,all_word_boundary_losses_and_doc_CIs=True,native_word_program_roundtrips=len(words)));print('AUDIT PASS')
