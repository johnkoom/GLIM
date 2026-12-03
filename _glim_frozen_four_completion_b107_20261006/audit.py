import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
models=c.load(c.H/'MODEL.json') if (c.H/'MODEL.json').exists() else [];checkpoint=c.load(c.H/'CHECKPOINT.json') if (c.H/'CHECKPOINT.json').exists() else None
assert len(set(m['kind'] for m in models))==len(models) and [m['kind'] for m in models]==list(c.KINDS[:len(models)])
frozen=c.load(c.H/'FROZEN_FOUR_MODEL.json');parent_audit=c.load(c.H/'FROZEN_FOUR_AUDIT.json')
assert len(frozen)==4 and models[:4]==frozen and all(m['certified'] for m in frozen)
assert parent_audit['models_checked']==4 and parent_audit['FIT_dense_losses_gradients_predictions_and_penalty_replayed']
with c.np.load(c.H/'FROZEN_FOUR_FIT_PREDICTIONS.npz') as old,c.np.load(c.H/'FIT_PREDICTIONS.npz') as current:
    assert set(old.files)==set(c.KINDS[:4])
    for k in old.files:assert c.np.array_equal(old[k],current[k]),k
checks=[m for m in models if m['kind']=='FIELD_SHUFFLE']
if checkpoint and not checkpoint['optimizer_finished'] and checkpoint['kind'] not in [m['kind'] for m in checks]:checks.append(checkpoint)
assert checks,'No saved model or initial checkpoint'
raw=c.dataset(True)
def score(x,kind,f,begin,end):
    ops=c.np.arange(c.G,dtype=c.np.int64)//56;result=c.np.broadcast_to(x[ops],(end-begin,c.G)).copy();groups=[]
    if kind in ('FIELD_RELATION','FIELD_SHUFFLE','JOINT125'):
        sig=f['shuffle' if kind=='FIELD_SHUFFLE' else 'joint'][begin:end].astype(c.np.int64);active=sig!=255
        if kind=='JOINT125':
            ids=37+ops[None,:]*125+c.np.minimum(sig,124);result+=c.np.where(active,x[ids],0);groups.append((ids,active))
        else:
            for field,div in enumerate((1,5,25)):
                ids=37+ops[None,:]*15+field*5+(sig//div)%5;result+=c.np.where(active,x[ids],0);groups.append((ids,active))
    elif kind=='ADDITIVE_PAIR_MASK':
        for channel,name in enumerate(('pair','sc','dc')):
            sig=f[name][begin:end].astype(c.np.int64);active=sig!=255;ids=37+ops[None,:]*24+channel*8+c.np.minimum(sig,7);result+=c.np.where(active,x[ids],0);groups.append((ids,active))
    else:assert kind=='GLOBAL_OPERATOR'
    return result,groups
max_normalization=max_mass=max_gradient_rows=0.
def independent(x,kind,d):
    global max_normalization,max_mass,max_gradient_rows
    n=len(d['base']);gradient=c.np.zeros(len(x));logs=[];penalty=0.;posterior=0.;ops=c.np.arange(c.G,dtype=c.np.int64)//56
    for begin in range(0,n,193):
        end=min(n,begin+193);V=d['valid'][begin:end];hit=d['hit'][begin:end];tau,groups=score(x,kind,d['features'],begin,end);logits=c.np.log(d['RF'])[None,:]+tau;top=c.np.max(c.np.where(V,logits,-c.np.inf),axis=1,keepdims=True);top=c.np.where(V.any(axis=1,keepdims=True),top,0);w=c.np.exp(c.np.where(V,logits-top,-c.np.inf));denom=w.sum(axis=1,keepdims=True);q=c.np.divide(w,denom,out=c.np.zeros_like(w),where=denom>0)
        q0=c.np.divide(V*d['RF'],d['pv'][begin:end,None],out=c.np.zeros_like(q),where=d['pv'][begin:end,None]>0);actual=(q*d['pv'][begin:end,None]).sum(axis=1)
        max_mass=max(max_mass,float(c.np.max(abs(actual-d['pv'][begin:end]))));normal=d['NN']+d['CG']+d['GG']*(actual+d['iv'][begin:end]);max_normalization=max(max_normalization,float(c.np.max(abs(normal-1))))
        fallback=d['NN']+d['CG']-d['copyvalid'][begin:end]+d['GG']*d['iv'][begin:end];match=d['copyhit'][begin:end]+d['GG']*(q*d['pv'][begin:end,None]*hit).sum(axis=1)
        with c.np.errstate(divide='ignore'):lp=c.np.logaddexp(d['base'][begin:end]+c.np.log(fallback),d['bd'][begin:end]+c.np.log(match))
        dd=c.np.zeros(end-begin);hasgen=(q*hit).sum(axis=1)>0;dd[hasgen]=c.np.exp(d['bd'][begin:end][hasgen]-lp[hasgen]);post=d['GG']*d['pv'][begin:end,None]*q*hit*dd[:,None];pg=post.sum(axis=1);credit=q*pg[:,None]-post;max_gradient_rows=max(max_gradient_rows,float(c.np.max(abs(credit.sum(axis=1)))))
        mu=(q0*tau).sum(axis=1,keepdims=True);center=tau-mu;penalty+=.5*float(c.np.sum(q0*center*center))/n;derivative=credit+q0*center/n;gradient[:37]+=c.np.bincount(c.np.broadcast_to(ops,derivative.shape).ravel(),weights=derivative.ravel(),minlength=37)
        for ids,active in groups:c.np.add.at(gradient,ids[active],derivative[active])
        logs.append(lp);posterior+=float(pg.sum())
    logs=c.np.concatenate(logs);return -c.math.fsum(logs-d['base'])+penalty,gradient,logs,dict(penalty=penalty,GEN_valid_target_posterior_sum=posterior,mean_fixed_valid_GEN_mass=float((d['GG']*d['pv']).mean()))
states=c.np.arange(126,dtype=c.np.int64);classes=c.np.array([[s%5,s//5%5,s//25] for s in range(125)]+[[0,0,0]]);test=c.np.broadcast_to(c.np.where(states==125,255,states)[:,None],(126,c.G)).copy();f={'joint':test,'shuffle':test}
for channel,name in enumerate(('pair','sc','dc')):
    mask=c.np.sum(((classes==channel+1)|(classes==4))*c.np.array([1,2,4]),axis=1);mask[125]=255;f[name]=c.np.broadcast_to(mask[:,None],test.shape)
projection_error=parent_audit['max_projection_error'];fit_errors={k:v for k,v in parent_audit['FIT_certifications'].items() if k in c.KINDS[:4]};fd_errors={k:v for k,v in parent_audit['finite_difference_errors'].items() if k in c.KINDS[:4]};initial_loss={k:v for k,v in parent_audit['zero_initial_losses'].items() if k in c.KINDS[:4]};allcert=len(models)==5 and all(m['certified'] for m in models);saved=c.np.load(c.H/'FIT_PREDICTIONS.npz') if (c.H/'FIT_PREDICTIONS.npz').exists() else None
for model in checks:
    kind=model['kind'];x=c.np.array(model['parameters']);tau=c.np.asarray(c.MAPS[kind]@x).reshape(37,126);dense,_=score(x,kind,f,0,126);projection_error=max(projection_error,float(c.np.max(abs(dense-c.np.repeat(tau.T,56,axis=1)))))
    loss,g,lp,stats=independent(x,kind,raw);maxg=float(c.np.max(abs(g)));cert=bool(model.get('optimizer_success',False) and maxg<=.001)
    if 'objective' in model:assert abs(loss-model['objective'])<1e-7 and abs(maxg-model['max_abs_gradient'])<1e-8
    if 'certified' in model:assert model['certified']==cert and model['rawgradient_certified']==(maxg<=.001)
    if model in models:
        for key,value in stats.items():assert abs(model['stats'][key]-value)<1e-7
        if saved is not None and kind in saved.files:assert c.np.max(abs(saved[kind]-lp))<1e-10
    fit_errors[kind]=dict(max_abs_gradient=maxg,rawgradient_certified=maxg<=.001,objective=loss,checkpoint_only=model not in models)
    zero=independent(c.np.zeros(len(x)),kind,raw)[2];reference=c.np.concatenate([c.v.matched_lp(c.np.broadcast_to(raw['RF'],raw['valid'][b:min(len(raw['base']),b+256)].shape),raw,b,min(len(raw['base']),b+256)) for b in range(0,len(raw['base']),256)]);assert c.np.max(abs(zero-reference))<1e-10;initial_loss[kind]=float(-c.math.fsum(zero-raw['base']))
    generated=c.np.flatnonzero(raw['noncopy']);selected=c.np.unique(c.np.r_[generated[c.np.linspace(0,len(generated)-1,16,dtype=int)],c.np.linspace(0,len(raw['base'])-1,16,dtype=int)]);small={key:value[selected] if isinstance(value,c.np.ndarray) and value.shape[0]==len(raw['base']) else value for key,value in raw.items() if key!='features'};small['features']={key:value[selected] for key,value in raw['features'].items()}
    _,sg,_,_=independent(x,kind,small);probes=c.np.argsort(abs(sg))[-8:];error=0.
    for j in probes:
        a=x.copy();b=x.copy();a[j]+=1e-5;b[j]-=1e-5;fd=(independent(a,kind,small)[0]-independent(b,kind,small)[0])/2e-5;error=max(error,abs(fd-sg[j]))
    assert error<1e-5;fd_errors[kind]=error
if saved is not None:saved.close()
import fast_kernel as fast
kernel_errors={k:v for k,v in c.load(c.H/'FROZEN_KERNEL_AUDIT.json')['cases'].items() if k in c.KINDS[:4]}
for shuffled in (False,True):
    kinds=[m for m in checks if (m['kind']=='FIELD_SHUFFLE')==shuffled]
    if not kinds:continue
    compiled=c.compile_data(raw,shuffled)
    for m in kinds:
        kind=m['kind'];x=c.np.array(m['parameters']);nd=fast.prepare(compiled,kind)
        old=c.grouped_objective(x,kind,compiled,True);new=fast.objective(x,kind,nd,True)
        err=dict(loss=abs(old[0]-new[0]),gradient=float(c.np.max(abs(old[1]-new[1]))),logprob=float(c.np.max(abs(old[2]-new[2]))),penalty=abs(old[3]['penalty']-new[3]['penalty']))
        assert err['loss']<1e-7 and err['gradient']<1e-8 and err['logprob']<1e-10 and err['penalty']<1e-8
        offset=x.copy();offset[:37]+=100;shift=fast.objective(offset,kind,nd,True);err['common_shift_loss']=abs(shift[0]-new[0]);assert err['common_shift_loss']<1e-7
        kernel_errors[kind]=err;del nd;c.gc.collect()
    del compiled;c.gc.collect()
c.save('EXACT_KERNEL_AUDIT.json',dict(status='PASS_SAVED_STATE_EXACT_KERNEL_SCOPE',cases=kernel_errors,actual_SHUFFLE_compile='FIELD_SHUFFLE' in kernel_errors,full_FIT_dense_certificate_in='AUDIT.json',DIAG_kernel='unchanged grouped objective'))
assert projection_error<1e-10 and max_mass<1e-12 and max_normalization<1e-12 and max_gradient_rows<1e-12
for kind in c.KINDS:
    small={key:value[:3] if isinstance(value,c.np.ndarray) and value.shape[0]==len(raw['base']) else value for key,value in raw.items() if key!='features'};small['features']={key:value[:3] for key,value in raw['features'].items()};small['valid']=c.np.zeros_like(small['valid']);small['hit']=c.np.zeros_like(small['hit']);small['pv']=c.np.zeros(3);small['iv']=c.np.ones(3);small['ph']=c.np.zeros(3);small['copyvalid']=c.np.zeros(3);small['copyhit']=c.np.zeros(3);small['fallback']=c.np.full(3,small['NN']+small['CG']+small['GG']);empty=independent(c.np.zeros(c.SIZES[kind]),kind,small);assert c.np.max(abs(empty[2]-small['base']))<1e-10 and c.np.max(abs(empty[1]))==0
quality_done=(c.H/'DIAG_PREDICTIONS.npz').exists() and (c.H/'RESULT.json').exists() and c.load(c.H/'RESULT.json').get('DIAG_scored',False)
if allcert and (c.H/'MODEL_FREEZE.json').exists():
    freeze=c.load(c.H/'MODEL_FREEZE.json');assert freeze['model_sha256']==c.sha(c.H/'MODEL.json') and freeze['all_five_certified'] and not freeze['reselection'] and freeze['lambda_value']==1
if quality_done:
    assert allcert and (c.H/'MODEL_FREEZE.json').exists();del raw;c.gc.collect();raw=c.dataset(False);pred={}
    for model in models:pred[model['kind']]=independent(c.np.array(model['parameters']),model['kind'],raw)[2]
    pred['FIXED']=independent(c.np.zeros(37),'GLOBAL_OPERATOR',raw)[2]
    with c.np.load(c.v.u.a.B99/'DIAG_PREDICTIONS.npz') as z:assert c.np.max(abs(pred['FIXED']-z['GATE_FIXED']))<1e-10
    with c.np.load(c.H/'DIAG_PREDICTIONS.npz') as z:
        for key,value in pred.items():assert c.np.max(abs(value-z[key]))<1e-10
    r=c.load(c.H/'RESULT.json');assert r['model_sha256']==c.sha(c.H/'MODEL.json');docs=raw['doc'];symbols=int(raw['symbols'].sum());generated=raw['noncopy'];sample=int(generated.sum())>=20 and len(set(map(int,docs[generated])))>=5;quality=sample
    for name,lp in pred.items():assert abs(r['metrics'][name]['BPC']+c.math.fsum(lp)/c.math.log(2)/symbols)<1e-10
    assert set(r['field_contrasts'])==set(pred)-{'FIELD_RELATION'} and set(r['metrics'])==set(pred)
    for name in sorted(set(pred)-{'FIELD_RELATION'}):
        diff=(pred['FIELD_RELATION']-pred[name])/c.math.log(2);record=r['field_contrasts'][name];per=c.np.array([c.math.fsum(diff[docs==doc]) for doc in c.DIAG]);rng=c.np.random.default_rng(10001);ci=c.np.quantile([c.math.fsum(per[ix]) for ix in rng.integers(0,13,(1000,13))],[.025,.975]);assert c.np.max(abs(ci-record['document_CI']))<1e-8
        for doc,item,value in zip(c.DIAG,record['per_document'],per):assert item['doc']==doc and abs(item['gain_bits']-value)<1e-8
        for field,take in [('gain_bits',c.np.ones(len(diff),dtype=bool)),('noncopy_gain_bits',generated),('outside_noncopy_gain_bits',~generated),('unregistered_gain_bits',raw['unseen'])]:assert abs(record[field]-c.math.fsum(diff[take]))<1e-8
        if name in c.PRIMARY:quality=quality and record['gain_bits']>=1 and ci[0]>0
    assert r['rows']==len(docs) and r['symbols']==symbols and r['DIAG_docs']==c.DIAG and r['generated_noncopy_rows']==int(generated.sum()) and r['generated_noncopy_docs']==len(set(map(int,docs[generated]))) and r['unregistered_rows']==int(raw['unseen'].sum())
    assert r['quality_gate']==quality and r['sample_gate']==sample and r['primary_contrasts']==list(c.PRIMARY) and r['fit_updates']==1 and r['inherited_fit_models']==4 and r['total_model_fits']==5
    assert r['status']==('LIMITED_FIELD_SHARE_DEVELOPMENT_GAIN' if quality else 'INCONCLUSIVE_GENERATED_SAMPLE' if not sample else 'NO_GAIN_IN_FIXED_REFERENCE_FIELD_SCOPE')
assert max_mass<1e-12 and max_normalization<1e-12 and max_gradient_rows<1e-12
c.save('AUDIT.json',dict(status='PASS_FULL_FIT_AND_DIAG_SCOPE' if quality_done else 'PASS_FULL_FIT_SCOPE' if allcert else 'PASS_PARTIAL_FIT_IMPLEMENTATION_SCOPE',all_five_rawgradient_certified=len(models)==5 and all(fit_errors[m['kind']]['rawgradient_certified'] for m in models),all_five_fit_certified=allcert,all_five_optimizer_success=len(models)==5 and all(m['optimizer_success'] for m in models),models_checked=len(models),checkpoint_checked=bool(checkpoint and not checkpoint['optimizer_finished']),FIT_dense_losses_gradients_predictions_and_penalty_replayed=False,FIT_new_dense_replayed_kinds=['FIELD_SHUFFLE'],FIT_inherited_certified_kinds=list(c.KINDS[:4]),FIT_inherited_snapshot_sha256=c.sha(c.H/'FROZEN_FOUR_MODEL.json'),FIT_certifications=fit_errors,finite_difference_errors=fd_errors,zero_initial_losses=initial_loss,max_projection_error=projection_error,max_normalization_error=max_normalization,max_mass_error=max_mass,max_Credit_row_sum=max_gradient_rows,empty_valid_rows_checked=True,DIAG_quality_replayed=quality_done,internal_seconds=c.time.perf_counter()-start,scope='Four immutable completed-model FIT certificates inherited from B106, new full dense SHUFFLE FIT certificate and exact kernel, all six DIAG distributions independently replayed if complete; no independent holdout/native58/Transformer proof'))
print('PASS independent matched Read, shared Credit, prior, projections and actual saved scope')
