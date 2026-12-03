import core as c
c.verify();start=c.time.perf_counter();d=c.p.dataset(True);n=len(d['base']);xf,xg=c.models();a=c.tables();tf=c.nodes(xf,True);tg=c.nodes(xg,False);logs=[[],[]];rowerror=masserror=0.;docindex=c.np.array([c.F.index(int(x)) for x in d['doc']]);incidence=0

def count_unique(dest,where,keys,begin,doc):
 rr,cc=c.np.nonzero(where)
 if not len(rr):return
 encoded=c.np.unique(rr.astype(c.np.int64)*dest.shape[-1]+keys[rr,cc]);ur=encoded//dest.shape[-1];uk=encoded%dest.shape[-1];idx=doc[ur]*dest.shape[-1]+uk
 dest+=c.np.bincount(idx,minlength=13*dest.shape[-1]).reshape(dest.shape)

for begin in range(0,n,193):
 end=min(n,begin+193);valid=d['valid'][begin:end];hit=d['hit'][begin:end];nc=d['noncopy'][begin:end];doc=docindex[begin:end];sig=d['features']['joint'][begin:end].astype(c.np.int64);state=c.np.where(sig==255,125,sig);key=c.OPS[None,:]*126+state;dense=[];q=[]
 # Direct field-parameter expansion, independent of parent MAPS projection.
 sf=c.np.broadcast_to(xf[c.OPS],valid.shape).copy();active=sig!=255
 for f,div in enumerate((1,5,25)):
  ids=37+c.OPS[None,:]*15+f*5+(sig//div)%5;sf+=c.np.where(active,xf[ids],0)
 sg=c.np.broadcast_to(xg[c.OPS],valid.shape)
 for scores in (sf,sg):
  logits=c.np.log(d['RF'])[None,:]+scores;top=c.np.max(c.np.where(valid,logits,-c.np.inf),axis=1,keepdims=True);top=c.np.where(valid.any(axis=1,keepdims=True),top,0);w=c.np.exp(c.np.where(valid,logits-top,-c.np.inf));den=w.sum(axis=1,keepdims=True);q.append(c.np.divide(w,den,out=c.np.zeros_like(w),where=den>0))
 delta=q[0]-q[1];rowerror=max(rowerror,float(c.np.max(abs(delta.sum(axis=1)))));masserror=max(masserror,float(c.np.max(abs(q[0].sum(axis=1)-valid.any(axis=1)))))
 for j,qq in enumerate(q):
  match=d['copyhit'][begin:end]+d['GG']*d['pv'][begin:end]*(qq*hit).sum(axis=1)
  with c.np.errstate(divide='ignore'):lp=c.np.logaddexp(d['base'][begin:end]+c.np.log(d['fallback'][begin:end]),d['bd'][begin:end]+c.np.log(match))
  logs[j].append(lp)
 count_unique(a['valid_rows'],valid,key,begin,doc);count_unique(a['hit_rows'],hit,key,begin,doc);count_unique(a['noncopy_hit_rows'],hit&nc[:,None],key,begin,doc)
 combined=doc[:,None]*c.DIM+key;inc=c.np.bincount(combined[valid],minlength=13*c.DIM).reshape(13,c.DIM);a['candidate_incidence']+=inc;incidence+=int(valid.sum())
 q0=c.np.divide(valid*d['RF'],d['pv'][begin:end,None],out=c.np.zeros_like(q[0]),where=d['pv'][begin:end,None]>0);a['q0_node_weight']+=c.np.bincount(key[valid],weights=q0[valid],minlength=c.DIM)
 positive=c.np.maximum(delta,0);negative=c.np.maximum(-delta,0);parts=dict(inc_hit=positive*hit,dec_hit=negative*hit,inc_miss=positive*(~hit),dec_miss=negative*(~hit))
 for scope,mask in [('all',c.np.ones(len(doc),dtype=bool)),('noncopy',nc)]:
  for prefix,scale in [('conditional',c.np.ones(len(doc))),('call',d['GG']*d['pv'][begin:end])]:
   for name,val in parts.items():a[f'{scope}_{prefix}_{name}']+=c.np.bincount(combined[valid],weights=(val*mask[:,None]*scale[:,None])[valid],minlength=13*c.DIM).reshape(13,c.DIM)
 for f,div in enumerate((1,5,25)):
  fk=c.OPS[None,:]*5+(sig//div)%5;present=active&valid
  for name,mask in [('valid_rows',present),('hit_rows',present&hit),('noncopy_hit_rows',present&hit&nc[:,None])]:count_unique(a['field_'+name][f],mask,fk,begin,doc)
  ix=doc[:,None]*185+fk
  for name,val in parts.items():a['field_noncopy_conditional_'+name][f]+=c.np.bincount(ix[present],weights=(val*nc[:,None])[present],minlength=13*185).reshape(13,185)
lf,lg=[c.np.concatenate(x) for x in logs]
with c.np.load(c.PARENT/'FIT_PREDICTIONS.npz') as z:
 assert c.np.max(abs(lf-z['FIELD_RELATION']))<1e-10 and c.np.max(abs(lg-z['GLOBAL_OPERATOR']))<1e-10
assert rowerror<1e-12 and masserror<1e-12
weight=a['q0_node_weight'].reshape(37,126);diff=(tf-tg).reshape(37,126);means=c.np.divide((weight*diff).sum(axis=1),weight.sum(axis=1),out=c.np.zeros(37),where=weight.sum(axis=1)>0);center=diff-means[:,None];assert c.np.max(abs(means[:,None]+center-diff))<1e-12
assert c.np.max(abs((weight*center).sum(axis=1)))<1e-8
a.update(score_delta=tf-tg,operator_mean_delta=means,within_operator_centered_delta=center.ravel());c.np.savez(c.H/'TABLES.npz',**a);c.np.savez(c.H/'FIT_REPLAY.npz',FIELD_RELATION=lf,GLOBAL_OPERATOR=lg,doc=d['doc'],noncopy=d['noncopy'])
gain=(lf-lg)/c.math.log(2);totals={k:float(v.sum()) for k,v in a.items() if k.endswith(('inc_hit','dec_hit','inc_miss','dec_miss')) and not k.startswith('field_')}
result=dict(status='PASS_FROZEN_FIT_PROPAGATION_DIAGNOSTIC',rows=n,symbols=int(d['symbols'].sum()),documents=c.F,noncopy_rows=int(d['noncopy'].sum()),FIT_FIELD_minus_GLOBAL_bits=float(gain.sum()),noncopy_gain_bits=float(gain[d['noncopy']].sum()),outside_gain_bits=float(gain[~d['noncopy']].sum()),per_document=[dict(doc=x,gain_bits=float(gain[d['doc']==x].sum())) for x in c.F],candidate_incidence=incidence,unique_row_joint_cells=int(a['valid_rows'].sum()),probability_mass_totals=totals,support=c.summarize(a),max_delta_row_sum=rowerror,max_normalization_error=masserror,fit_updates=0,DIAG_scored=False,internal_seconds=c.time.perf_counter()-start,scope='Frozen FIT description; conditional/call mass distinguished; target hit latents summed; raw action incidence not independent output count; field views overlap; operator mean and centered deviations both preserved, not an operator gauge; no causality/generalization/quality claim')
c.save('RESULT.json',result);print(c.json.dumps({k:result[k] for k in ['status','FIT_FIELD_minus_GLOBAL_bits','noncopy_gain_bits','internal_seconds']}))
