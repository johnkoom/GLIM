import core as k
k.verify();start=k.time.perf_counter()
repair=k.load(k.H/'AUDIT_REPAIR_LOCK.json');assert k.sha(k.H/'audit_fit_scope.py')==repair['audit_fit_scope_sha256'];assert k.sha(k.H/'audit.py')==repair['original_audit_sha256']
for e in k.load(k.H/'AUDIT_LOCK.json')['files']:assert k.sha(e['path'])==e['sha256']
c=k.a
bank=c.c.bank();models=k.load(k.H/'MODEL.json');fit=k.np.isin(bank['doc'],k.FIT);diag=~fit
freeze=k.load(k.H/'MODEL_FREEZE.json');assert freeze['model_sha256']==k.sha(k.H/'MODEL.json')
with k.np.load(k.B100/'FEATURES.npz') as z:features={name:z[name] for name in z.files}
# Raw Unicode feature/causal history audit is inherited immutably from B100.
classes=k.MASKS
for name,channel in [('pair',0),('sc',1),('dc',2)]:
    expected=classes[channel,k.np.minimum(features['joint'],124)];expected[features['joint']==255]=255
    assert k.np.array_equal(expected,features[name])
def independent(x,kind,data,details=False):
    n=len(data['base']);g=c.np.zeros(len(x));loss=0.;logs=[];sumvalid=0.;sumpost=0.;penalty=0.
    for begin in range(0,n,193):
        end=min(n,begin+193);f=data['features'];V=data['valid'][begin:end];hit=data['hit'][begin:end]
        groups=[]
        if kind=='CONTEXT_GATE_ONLY':
            keys=f['gate'][begin:end];eta=x[keys];relative=c.np.exp(c.math.log(c.GG/c.NN)+eta);fraction=relative/(1+relative);gg=(1-c.CG)*fraction;nn=1-c.CG-gg;rho=c.np.broadcast_to(c.RHO,V.shape)
        else:
            u=c.np.zeros(V.shape)
            names=('pair','sc','dc') if kind=='ADDITIVE' else ('shuffle' if kind=='JOINT_SHUFFLE' else 'pair' if kind=='PAIR_ONLY' else 'joint',)
            for channel,name in enumerate(names):
                sig=f[name][begin:end];available=sig!=255;width=24 if kind=='ADDITIVE' else 8 if kind=='PAIR_ONLY' else 125
                ids=c.np.empty(V.shape,dtype=c.np.int64)
                for op in range(37):
                    sl=slice(op*56,(op+1)*56);ids[:,sl]=op*width+(8*channel if kind=='ADDITIVE' else 0)+c.np.minimum(sig[:,sl],7 if kind=='ADDITIVE' else width-1).astype(c.np.int64)
                u+=c.np.where(available,x[ids],0);groups.append((ids,available))
            center=u-u.sum(axis=1,keepdims=True)/c.G;logits=c.LOGRHO+u;top=c.np.max(logits,axis=1,keepdims=True);rho=c.np.exp(logits-top);rho/=rho.sum(axis=1,keepdims=True);gg=c.np.full(end-begin,c.GG);nn=c.np.full(end-begin,c.NN)
        invalid=(~V)*rho;valid=V*rho;matches=hit*rho
        fallback=nn+c.CG-data['copyvalid'][begin:end]+gg*invalid.sum(axis=1);match=data['copyhit'][begin:end]+gg*matches.sum(axis=1)
        with c.np.errstate(divide='ignore'):lp=c.np.logaddexp(data['base'][begin:end]+c.np.log(fallback),data['bd'][begin:end]+c.np.log(match))
        rr=c.np.exp(data['base'][begin:end]-lp);dd=c.np.zeros(len(lp));positive=match>0;dd[positive]=c.np.exp(data['bd'][begin:end][positive]-lp[positive])
        post=gg[:,None]*(invalid*rr[:,None]+matches*dd[:,None]);gp=post.sum(axis=1)
        loss-=float((lp-data['base'][begin:end]).sum());sumvalid+=float((gg*valid.sum(axis=1)).sum());sumpost+=float(gp.sum());logs.append(lp)
        assert c.np.max(abs(nn+c.CG+gg*rho.sum(axis=1)-1))<1e-12
        if kind=='CONTEXT_GATE_ONLY':
            part=fraction*(nn*rr+gp)-gp+eta/n;c.np.add.at(g,keys,part);penalty+=.5*float(c.np.sum(eta**2))/n
        else:
            derivative=rho*gp[:,None]-post+center/n
            for ids,available in groups:c.np.add.at(g,ids[available],derivative[available])
            penalty+=.5*float(c.np.sum(center**2))/n
    return loss+penalty,g,c.np.concatenate(logs),dict(mean_valid_GEN_mass=sumvalid/n,GEN_posterior_sum=sumpost,penalty=penalty)

FIT_FEATURES={name:value[fit] for name,value in features.items()};del features,expected;k.gc.collect()
FIT_BASE=dict(valid=bank['valid'][fit,9:],hit=bank['hit'][fit,9:],base=c.c.lodo(bank)[fit],bd=bank['bd'][fit],copyvalid=bank['valid'][fit,1:9]@c.COPY,copyhit=bank['hit'][fit,1:9]@c.COPY)
checks={};zero_error=0.;FULL_COMPILED=None;full_group=None
# Compile once per TRUE/SHUFFLE FIT group; independent dense equations unchanged.
for model in sorted(models,key=lambda m:m['kind']=='JOINT_SHUFFLE'):
    kind=model['kind'];x=k.np.array(model['parameters']);group=kind=='JOINT_SHUFFLE'
    if full_group is None or group!=full_group:
        if FULL_COMPILED is not None:del FULL_COMPILED;k.gc.collect()
        raw=dict(FIT_BASE,features={'joint':FIT_FEATURES['shuffle' if group else 'joint'],'gate':FIT_FEATURES['gate']});FULL_COMPILED=k.compile_data(raw);del raw;full_group=group
    dense=dict(FIT_BASE,features=FIT_FEATURES)
    left=k.objective(x,kind,FULL_COMPILED,True);right=independent(x,kind,dense)
    errg=float(k.np.max(abs(left[1]-right[1])));errlp=float(k.np.max(abs(left[2]-right[2])));errloss=abs(left[0]-right[0])
    assert errg<1e-8 and errlp<1e-10 and errloss<1e-8
    assert abs(float(k.np.max(abs(right[1])))-model['max_abs_gradient'])<1e-8 and model['certified']==(model['max_abs_gradient']<=.001)
    assert abs(right[0]-model['objective'])<1e-8
    for name,value in right[3].items():assert abs(value-model[name])<1e-8
    assert abs(float((right[2]-dense['base']).sum()/k.math.log(2))-model['FIT_gain_LODO_R_bits'])<1e-8
    del dense;k.gc.collect()
    ix=k.np.flatnonzero(fit);selected=ix[k.np.linspace(0,len(ix)-1,16,dtype=int)];take=k.np.zeros(len(fit),dtype=bool);take[selected]=True
    smalltake=take[fit];raw={name:value[smalltake] for name,value in FIT_BASE.items()};raw['features']={'joint':FIT_FEATURES['shuffle' if kind=='JOINT_SHUFFLE' else 'joint'][smalltake],'gate':FIT_FEATURES['gate'][smalltake]};d=k.compile_data(raw);_,g=k.objective(x,kind,d);probes=k.np.argsort(abs(g))[-min(12,len(x)):];fd_error=0.
    for j in probes:
        hi=x.copy();lo=x.copy();hi[j]+=1e-5;lo[j]-=1e-5;fd=(k.objective(hi,kind,d)[0]-k.objective(lo,kind,d)[0])/2e-5;fd_error=max(fd_error,abs(fd-g[j]))
    assert fd_error<1e-5
    original=c.b.dataset(bank,take,c.K);original['base']=c.c.lodo(bank)[take];z=k.objective(k.np.zeros_like(x),kind,d,True)[2];error=float(k.np.max(abs(z-c.c.logprobs(c.OLD,original))));zero_error=max(zero_error,error);assert error<1e-10
    checks[kind]=dict(full_gradient_error=errg,full_logprob_error=errlp,full_objective_error=errloss,finite_difference_error=fd_error,certified=model['certified'],max_abs_gradient=model['max_abs_gradient'])
    del raw,d,original;k.gc.collect()
del FULL_COMPILED;k.gc.collect()
result=k.load(k.H/'RESULT.json');certified=all(m['certified'] for m in models)
if result['status']=='INCONCLUSIVE_RESOURCE_LIMIT':
    stopped=k.load(k.H/'WATCH_01_run.json');assert stopped['stopped_for']=='TIME_LIMIT' and not (k.H/'DIAG_PREDICTIONS.npz').exists()
    assert all(m['certified'] for m in models) and result['DIAG_score_artifacts_completed'] is False
    k.save('AUDIT.json',dict(status='PASS_RESOURCE_INCONCLUSIVE_FIT_SCOPE',all_five_complete_FIT_models=True,all_five_rawgradient_certified=True,whole_joint_to_pair_and_additive_projection=True,full_FIT_checks=checks,zero_residual_error=zero_error,DIAG_quality_computed=False,DIAG_saved_score_artifacts=False,unsaved_DIAG_work_possible=True,EVAL_content_read=False,main_terminal_time_limit_verified=True,scope='All full-FIT grouped models and independent dense Credit; no post-stop DIAG scoring; immutable feature/parent/candidate audits inherited',internal_seconds=k.time.perf_counter()-start));print('PASS five certified FIT models; main resource stop; no DIAG score artifacts');raise SystemExit(0)

if not certified:
    assert result['status']=='INCONCLUSIVE_OPTIMIZATION' and result['DIAG_quality_computed'] is False
    assert not (k.H/'DIAG_PREDICTIONS.npz').exists()
    k.save('AUDIT.json',dict(status='PASS_OPTIMIZATION_INCONCLUSIVE',all_five_complete_FIT_models=True,whole_joint_to_pair_and_additive_projection=True,full_FIT_checks=checks,zero_residual_error=zero_error,DIAG_quality_computed=False,EVAL_content_read=False,scope='All full-FIT grouped models and independent dense Credit; feature/parent/candidate validation inherited',internal_seconds=k.time.perf_counter()-start));print('PASS five FIT models; no DIAG');raise SystemExit(0)
# Frozen whole DIAG via independently expanded dense equations, not grouped code.
del FIT_BASE,FIT_FEATURES;k.gc.collect()
with k.np.load(k.B100/'FEATURES.npz') as z:features={name:z[name] for name in z.files}
data=c.dataset(bank,features,diag,False);pred={'R':bank['base'][diag]};metrics={}
for model in models:
    vals=independent(k.np.array(model['parameters']),model['kind'],data);pred[model['kind']]=vals[2];metrics[model['kind']]=vals[3]
joint=next(m for m in models if m['kind']=='JOINT');x=k.np.array(joint['parameters']);intervention_errors={}
for mode in ('SELECT_ONLY','MASS_ONLY'):
    logs=[];sumvalid=0.;sumpost=0.;mass_error=0.
    for begin in range(0,len(data['base']),193):
        end=min(len(data['base']),begin+193);V=data['valid'][begin:end];hit=data['hit'][begin:end];sig=data['features']['joint'][begin:end];ids=c.OPS[None,:]*125+k.np.minimum(sig,124)
        u=k.np.where(sig!=255,x[ids],0);logits=c.LOGRHO+u;rho=k.np.exp(logits-logits.max(axis=1,keepdims=True));rho/=rho.sum(axis=1,keepdims=True)
        ov=V@c.RHO;oi=(~V)@c.RHO;jv=(rho*V).sum(axis=1);ji=(rho*(~V)).sum(axis=1)
        if mode=='SELECT_ONLY':
            av=k.np.divide(ov,jv,out=k.np.zeros_like(ov),where=jv>0);ai=k.np.divide(oi,ji,out=k.np.zeros_like(oi),where=ji>0);adjusted=k.np.where(V,rho*av[:,None],rho*ai[:,None]);expected=ov
        else:
            av=k.np.divide(jv,ov,out=k.np.zeros_like(ov),where=ov>0);ai=k.np.divide(ji,oi,out=k.np.zeros_like(oi),where=oi>0);adjusted=k.np.where(V,c.RHO*av[:,None],c.RHO*ai[:,None]);expected=jv
        pv=(adjusted*V).sum(axis=1);mass_error=max(mass_error,float(k.np.max(abs(pv-expected))));assert k.np.max(abs(adjusted.sum(axis=1)-1))<1e-12
        fallback=c.NN+c.CG-data['copyvalid'][begin:end]+c.GG*((~V)*adjusted).sum(axis=1);match=data['copyhit'][begin:end]+c.GG*(adjusted*hit).sum(axis=1)
        with k.np.errstate(divide='ignore'):lp=k.np.logaddexp(data['base'][begin:end]+k.np.log(fallback),data['bd'][begin:end]+k.np.log(match))
        rr=k.np.exp(data['base'][begin:end]-lp);dd=k.np.zeros(len(lp));has=match>0;dd[has]=k.np.exp(data['bd'][begin:end][has]-lp[has]);sumpost+=float((c.GG*adjusted*((~V)*rr[:,None]+hit*dd[:,None])).sum());sumvalid+=float(c.GG*pv.sum());logs.append(lp)
    assert mass_error<1e-12;pred[mode]=k.np.concatenate(logs);metrics[mode]=dict(mean_valid_GEN_mass=sumvalid/len(pred[mode]),GEN_posterior_sum=sumpost);intervention_errors[mode]=mass_error
with k.np.load(c.B99/'DIAG_PREDICTIONS.npz') as z:
    for new,old in [('GLOBAL','GATE_SHARED'),('FIXED','GATE_FIXED'),('COPY_ONLY','COPY_ONLY'),('UNIFORM_GEN','UNIFORM_GEN_INTERVENTION')]:pred[new]=z[old]
symbols=int(bank['symbols'][diag].sum());docs=bank['doc'][diag]
with k.np.load(k.H/'DIAG_PREDICTIONS.npz') as z:
    for name,lp in pred.items():assert k.np.max(abs(z[name]-lp))<1e-10,name
for name,lp in pred.items():
    assert abs(result['metrics'][name]['BPC']+k.math.fsum(lp)/k.math.log(2)/symbols)<1e-10
    for key,value in metrics.get(name,{}).items():assert abs(result['metrics'][name][key]-value)<1e-8
# Recompute all document comparisons using independent fsum rather than main sums.
def check_document(diff,record):
    pd=k.np.array([k.math.fsum(diff[docs==d]) for d in k.DIAG]);rng=k.np.random.default_rng(10001);ci=k.np.quantile([k.math.fsum(pd[ix]) for ix in rng.integers(0,13,(1000,13))],[.025,.975])
    assert k.np.max(abs(ci-record['document_CI']))<1e-8
    for doc,item,value in zip(k.DIAG,record['per_document'],pd):assert item['doc']==doc and abs(item['gain_bits']-value)<1e-8
for name,lp in pred.items():
    if name=='JOINT':continue
    diff=(pred['JOINT']-lp)/k.math.log(2);item=result['joint_contrasts'][name];assert abs(k.math.fsum(diff)-item['gain_bits'])<1e-8;check_document(diff,item)
generated=bank['noncopy'][diag];copied=bank['hit'][diag,9:].any(axis=1)&bank['hit'][diag,1:9].any(axis=1)
for name,take in [('generated_noncopy',generated),('GEN_target_also_COPY',copied),('outside_generated_noncopy',~generated),('FIT_unregistered_word',bank['unseen'][diag])]:
    assert result['strata'][name]['rows']==int(take.sum())
    for other in k.PRIMARY:assert abs(k.math.fsum(((pred['JOINT']-pred[other])/k.math.log(2))[take])-result['strata'][name]['gains'][other])<1e-8
sel=result['SELECT_ONLY_contrast'];diff=(pred['SELECT_ONLY']-pred['GLOBAL'])/k.math.log(2);check_document(diff,sel)
assert abs(k.math.fsum(diff)-sel['gain_GLOBAL_bits'])<1e-8 and abs(k.math.fsum(diff[generated])-sel['generated_noncopy_gain_bits'])<1e-8
selection=sel['gain_GLOBAL_bits']>=1 and sel['document_CI'][0]>0 and sel['generated_noncopy_gain_bits']>=1 and k.math.fsum(((pred['JOINT']-pred['MASS_ONLY'])/k.math.log(2))[generated])>=1
quality=selection and all(result['joint_contrasts'][name]['gain_bits']>=1 and result['joint_contrasts'][name]['document_CI'][0]>0 for name in k.PRIMARY);sample=int(generated.sum())>=20 and len(set(map(int,docs[generated])))>=5
assert result['primary_contrasts']==list(k.PRIMARY) and result['quality_gate']==bool(quality) and result['selection_gate']==bool(selection) and result['sample_gate']==sample
assert result['rows']==int(diag.sum()) and result['symbols']==symbols
assert result['status']==('INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_CANDIDATE_CONTEXT_GAIN' if quality else 'NO_GAIN_IN_CANDIDATE_CONTEXT_SCOPE')
k.save('AUDIT.json',dict(status='PASS',all_five_complete_FIT_models=True,whole_joint_to_pair_and_additive_projection=True,full_FIT_checks=checks,zero_residual_error=zero_error,SELECT_MASS_intervention_mass_errors=intervention_errors,all_DIAG_scores_metrics_strata_document_CI_gates_replayed=True,EVAL_content_read=False,scope='Grouped objective and projection vs independent dense all-FIT Credit, frozen DIAG; unchanged B100 feature/parent/candidate audits inherited',internal_seconds=k.time.perf_counter()-start));print('PASS grouped full-FIT and frozen DIAG')
