import support as s
import numpy as np,math,time
start=time.perf_counter();s.verify();assert s.load(s.H/'AUDIT_B71.json')['status']=='PASS';state=s.read();ev=state['ev'];N=len(ev['rows']);P=state['probs']['parent'];loss=-np.log2(P);groups,count=s.partitions(state);gain={name:np.log2(state['probs'][name]/P) for name in s.NAMES};gain['TRUE_minus_ROOT_DIRECTED']=gain['TRUE/DIRECTED']-gain['ROOT/DIRECTED'];gain['TRUE_minus_ROOT_SWAP']=gain['TRUE/SWAP']-gain['ROOT/SWAP']
table={}
for part,(cat,labels) in groups.items():
    assert len(cat)==N and set(np.unique(cat)).issubset(range(len(labels)))
    table[part]={}
    for name,value in gain.items():
        rows=[dict(group=label,**s.summarise(value,loss,cat==i,N)) for i,label in enumerate(labels)];assert sum(r['N'] for r in rows)==N and abs(sum(r['gain_bits'] for r in rows)-value.sum())<1e-8;table[part][name]=rows
shifts={};archive=dict(count,**{k:cat for k,(cat,labels) in groups.items()})
for name in s.NAMES:
    model=state['models'][name];individual=[s.c.probability(model,cache,ev['active'],ev['source'],state['books'],state['triples']) for cache in state['cache']];g=[np.log2(q/cache['p']) for q,cache in zip(individual,state['cache'])];mean=sum(individual)/2;assert np.allclose(mean,state['probs'][name],rtol=1e-12,atol=1e-16)
    shifts[name]=dict(parent0_gain_bits=float(g[0].sum()),parent1_gain_bits=float(g[1].sum()),mean_single_parent_gain_bits=float((g[0].sum()+g[1].sum())/2),mixture_gain_bits=float(gain[name].sum()),mean_single_minus_mixture_bits=float((g[0].sum()+g[1].sum())/2-gain[name].sum()),per_doc=[dict(doc=int(d),mean_single_gain_bits=float(((g[0]+g[1])/2)[ev['doc']==d].sum()),mixture_gain_bits=float(gain[name][ev['doc']==d].sum())) for d in np.unique(ev['doc'])])
    for i,q in enumerate(individual):archive[name+f'_parent{i}_Q']=q
root=gain['ROOT/DIRECTED'];mask=ev['active']&state['cache'][0]['han'];rec=groups['RECENT'][0];c2=groups['c2'][0]
out=dict(status='FROZEN_SCORE_DECOMPOSITION',N=N,EVAL_EOS=int(np.sum(ev['y']==s.c.o.EOS)),groups=table,shift=shifts,totals={k:float(v.sum()) for k,v in gain.items()},sparsity_observations=dict(ROOT_DIRECTED_active_Han_gain_bits=float(root[mask].sum()),RECENT_target_unseen_gain_bits=float(root[mask&(rec<=2)].sum()),RECENT_target_seen_gain_bits=float(root[mask&(rec>=3)].sum()),c2_target_unseen_gain_bits=float(root[mask&(c2<=2)].sum()),c2_target_seen_gain_bits=float(root[mask&(c2>=3)].sum())),runtime_seconds=time.perf_counter()-start,original_result_sha256=s.sha(s.B/'RESULT.json'),original_model_sha256=s.sha(s.B/'MODEL.json'),causality='posthoc descriptive support groups; no intervention, new selector or retuning',natural_training=False)
np.savez_compressed(s.H/'DECOMPOSITION.npz',**archive);s.write('RESULT.json',out)
print({k:out[k] for k in ('status','N','totals','sparsity_observations','runtime_seconds')});print(out['shift'])
