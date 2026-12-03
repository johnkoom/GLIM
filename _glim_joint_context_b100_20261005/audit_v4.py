import core as c
c.verify();start=c.time.perf_counter()
repair=c.load(c.H/'AUDIT_REPAIR_LOCK.json')
assert c.sha(c.H/'audit_v3.py')==repair['audit_v3_sha256']
repair4=c.load(c.H/'AUDIT_REPAIR4_LOCK.json')
for e in repair4['files']:assert c.sha(e['path'])==e['sha256']
patch=c.load(c.H/'AUDIT_PATCH_LOCK.json')
for e in patch['files']:assert c.sha(e['path'])==e['sha256']
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
bank=c.c.bank()
with c.np.load(c.H/'FEATURES.npz') as z:features={k:z[k] for k in z.files}
records=c.load(c.b.B77/'TRAIN_RECORDS.json');sources=[r['sources'] for r in records]
assert c.np.array_equal([r['doc'] for r in records],bank['doc']) and c.np.array_equal([r['pos'] for r in records],bank['pos'])
del records;c.gc.collect()
def unicode_relations(sources,permutation=None):
    n=len(sources);raw=c.np.full((n,8,6,3),-1,dtype=c.np.int16);length=c.np.zeros((n,8),dtype=c.np.int16)
    for row,words in enumerate(sources):
        for j,word in enumerate(words):
            if not (0<len(word)<=16 and all(0xac00<=ord(ch)<=0xd7a3 for ch in word)):continue
            length[row,j]=len(word)
            for slot,pos in enumerate((0,-1,-2,-3,-2,-3)):
                if pos < -len(word):continue
                ordinal=ord(word[pos])-0xac00
                if permutation is not None:ordinal=int(permutation[ordinal])
                raw[row,j,slot]=(ordinal//588,ordinal%588//28,ordinal%28)
    out={name:c.np.full((n,c.G),255,dtype=c.np.uint8) for name in ('joint','pair','sc','dc')};gate=c.np.full(n,8,dtype=c.np.uint8)
    same=raw[:,0,1]==raw[:,1,1];ok=(length[:,0]>0)&(length[:,1]>0);bits=same[:,0].astype(int)+same[:,1]*2+same[:,2]*4;gate[ok]=bits[ok]
    lookup=c.np.array([0,1,2,3,0,0,4],dtype=c.np.uint8)
    for action,p in enumerate(c.b.PROGRAMS):
        family,source,donor,*args=p;anchor=min(j for j in range(8) if j!=source and j!=donor)
        if family=='FIELD':
            ap,bp,mask=args;sp=int(ap=='LAST');dp=int(bp=='LAST');ok=(length[:,source]>0)&(length[:,donor]>0)
        else:
            remove,take=args;sp=remove+1;dp=1 if take==1 else take+2;ok=(length[:,source]>remove)&(length[:,donor]>=take)
        ok=ok&(length[:,anchor]>0);left=raw[:,source,sp];right=raw[:,donor,dp];query=raw[:,anchor,1]
        sd=left==right;sc=left==query;dc=right==query;cls=lookup[sd.astype(int)+2*sc+3*dc]
        value=cls[:,0]+5*cls[:,1]+25*cls[:,2];out['joint'][ok,action]=value[ok]
        for name,flags in (('pair',sd),('sc',sc),('dc',dc)):
            value=flags[:,0].astype(int)+2*flags[:,1]+4*flags[:,2];out[name][ok,action]=value[ok]
    out['gate']=gate;return out

jamo=unicode_relations(sources)
for name in ('joint','pair','sc','dc','gate'):assert c.np.array_equal(features[name],jamo[name]),name
del jamo;c.gc.collect()
permutation=c.np.random.default_rng(10001).permutation(11172);assert len(set(map(int,permutation)))==11172
shuffled=unicode_relations(sources,permutation);assert c.np.array_equal(features['shuffle'],shuffled['joint'])
del shuffled,sources;c.gc.collect()
# Same pair and the same first-two-word guard, but different third-word relation.
toy=c.relation_arrays([['가','나','가'],['가','나','나']]);assert toy['gate'][0]==toy['gate'][1] and toy['joint'][0,0]!=toy['joint'][1,0]
params=c.np.zeros(4625);params[int(toy['joint'][0,0])]=1.;params[int(toy['joint'][1,0])]=-1.
scores=c.residual(params,'JOINT',toy,0,2);assert scores[0,0]==1 and scores[1,0]==-1
fit=c.np.isin(bank['doc'],c.FIT);diag=~fit
models=c.load(c.H/'MODEL.json') if (c.H/'MODEL.json').exists() else [c.load(c.H/('FIT_'+kind+'.json')) for kind in c.KINDS if (c.H/('FIT_'+kind+'.json')).exists()]
checkpoint_count=0
if not models:
    for kind in c.KINDS:
        path=c.H/('FIT_PROGRESS_'+kind+'.json')
        if path.exists():
            item=c.load(path);models.append(dict(kind=kind,parameters=item['parameters'],max_abs_gradient=item['max_abs_gradient'],objective=item['loss'],certified=item['max_abs_gradient']<=.001,checkpoint_only=True,iterations=item['iteration']));checkpoint_count+=1
if (c.H/'MODEL.json').exists():
    freeze=c.load(c.H/'MODEL_FREEZE.json');assert freeze['model_sha256']==c.sha(c.H/'MODEL.json') and freeze['feature_sha256']==c.sha(c.H/'FEATURES.npz')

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

checks={};zero_equivalence=0.
for model in models:
    kind=model['kind'];x=c.np.array(model['parameters']);data=c.dataset(bank,features,fit,True)
    main=c.objective(x,kind,data,True);ind=independent(x,kind,data,True)
    gradient_error=float(c.np.max(abs(main[1]-ind[1])));lp_error=float(c.np.max(abs(main[2]-ind[2])))
    assert gradient_error<1e-8 and lp_error<1e-10 and abs(main[0]-ind[0])<1e-8
    assert abs(float(c.np.max(abs(ind[1])))-model['max_abs_gradient'])<1e-8 and model['certified']==(model['max_abs_gradient']<=.001)
    assert abs(ind[0]-model['objective'])<1e-8
    for name,value in ind[3].items():
        if name in model:assert abs(value-model[name])<1e-8
    if 'FIT_gain_LODO_R_bits' in model:assert abs(float((ind[2]-data['base']).sum()/c.math.log(2))-model['FIT_gain_LODO_R_bits'])<1e-8
    del data;c.gc.collect()
    choices=c.np.flatnonzero(fit);selected=choices[c.np.linspace(0,len(choices)-1,16,dtype=int)];take=c.np.zeros(len(fit),dtype=bool);take[selected]=True;small=c.dataset(bank,features,take,True)
    _,gsmall,_,_=independent(x,kind,small);probes=c.np.argsort(abs(gsmall))[-min(12,len(x)):];fd_error=0.
    for j in probes:
        hi=x.copy();lo=x.copy();hi[j]+=1e-5;lo[j]-=1e-5
        fd=(independent(hi,kind,small)[0]-independent(lo,kind,small)[0])/2e-5;fd_error=max(fd_error,abs(fd-gsmall[j]))
    assert fd_error<1e-5
    # Zero residual must restore the frozen policy, including fallback/duplicates.
    mask=c.np.zeros(len(fit),dtype=bool);mask[selected]=True;reference=c.b.dataset(bank,mask,c.K);reference['base']=c.c.lodo(bank)[mask]
    z=c.objective(c.np.zeros_like(x),kind,small,True)[2];err=float(c.np.max(abs(z-c.c.logprobs(c.OLD,reference))));zero_equivalence=max(zero_equivalence,err);assert err<1e-10
    checks[kind]=dict(full_FIT_gradient_error=gradient_error,full_FIT_logprob_error=lp_error,finite_difference_error=fd_error,rawgradient=float(c.np.max(abs(ind[1]))))
    del small,reference;c.gc.collect()

# Exact sparse relation grouping, independently compared at the checkpoint.
import compiled_v2 as compiled
compiled_check={}
for model in models:
    if model['kind']!='JOINT':continue
    data=c.dataset(bank,features,fit,True);data['features']={'joint':data['features']['joint']};del features;c.gc.collect();x=c.np.array(model['parameters']);c.save('AUDIT_PROGRESS.json',dict(stage='full_gradient_FD_and_relation_checks_passed',checks=checks));beg=c.time.perf_counter();compressed=compiled.compile(data,c.RHO);build_seconds=c.time.perf_counter()-beg
    beg=c.time.perf_counter();dense=c.objective(x,'JOINT',data,True);dense_seconds=c.time.perf_counter()-beg
    beg=c.time.perf_counter();grouped=compiled.objective(x,compressed,c.NN,c.CG,c.GG);grouped_seconds=c.time.perf_counter()-beg
    errg=float(c.np.max(abs(dense[1]-grouped[1])));errlp=float(c.np.max(abs(dense[2]-grouped[2])));errloss=abs(dense[0]-grouped[0]);assert errg<1e-8 and errlp<1e-10 and errloss<1e-8
    compiled_check=dict(status='PASS_AT_SAVED_CHECKPOINT',raw_action_cells=int(fit.sum())*c.G,grouped_score_nnz=int(compressed['Z'].nnz),sparse_matrix_bytes=sum(mat.data.nbytes+mat.indices.nbytes+mat.indptr.nbytes for mat in (compressed['Z'],compressed['V'],compressed['H'],compressed['C'])),compile_seconds=build_seconds,dense_single_objective_seconds=dense_seconds,grouped_single_objective_seconds=grouped_seconds,max_gradient_error=errg,max_logprob_error=errlp,max_objective_error=errloss,scope='one warm checkpoint comparison, no repeated timing or new solver/quality run')
    c.save('COMPILED_CHECKPOINT_AUDIT.json',compiled_check);del data,compressed;c.gc.collect()
result=c.load(c.H/'RESULT.json');certified=len(models)==5 and all(m['certified'] for m in models)
if not certified:
    assert result['status'] in ('INCONCLUSIVE_OPTIMIZATION','INCONCLUSIVE_RESOURCE_LIMIT') and result['DIAG_quality_computed'] is False
    assert not (c.H/'DIAG_PREDICTIONS.npz').exists()
    c.save('AUDIT.json',dict(status='PASS_INCONCLUSIVE_FIT_SCOPE',independent_JAMO_all_relation_cells=True,SHUFFLE_relation_only=True,causal_row_identity_verified=True,synthetic_same_pair_different_third_context=True,gradient_checks=checks,zero_residual_equivalence_error=zero_equivalence,models_completed=len(models)-checkpoint_count,checkpoints_audited=checkpoint_count,compiled_checkpoint_audit=compiled_check,DIAG_quality_computed=False,EVAL_content_read=False,internal_seconds=c.time.perf_counter()-start));print('PASS input/partial FIT audit; no DIAG');raise SystemExit(0)

data=c.dataset(bank,features,diag,False);pred={'R':bank['base'][diag]};metrics={}
for m in models:
    values=independent(c.np.array(m['parameters']),m['kind'],data);pred[m['kind']]=values[2];metrics[m['kind']]=values[3]
joint=next(m for m in models if m['kind']=='JOINT');x=c.np.array(joint['parameters']);intervention_checks={}
for mode in ('SELECT_ONLY','MASS_ONLY'):
    logs=[];mass_error=0.;sumvalid=0.;sumpost=0.
    for begin in range(0,len(data['base']),193):
        end=min(len(data['base']),begin+193);V=data['valid'][begin:end];hit=data['hit'][begin:end];sig=data['features']['joint'][begin:end]
        ids=c.OPS[None,:]*125+c.np.minimum(sig,124);u=c.np.where(sig!=255,x[ids],0);logits=c.LOGRHO+u;rho=c.np.exp(logits-logits.max(axis=1,keepdims=True));rho/=rho.sum(axis=1,keepdims=True)
        old_v=V@c.RHO;old_i=(~V)@c.RHO;joint_v=(V*rho).sum(axis=1);joint_i=((~V)*rho).sum(axis=1)
        if mode=='SELECT_ONLY':
            rv=c.np.divide(old_v,joint_v,out=c.np.zeros_like(old_v),where=joint_v>0);ri=c.np.divide(old_i,joint_i,out=c.np.zeros_like(old_i),where=joint_i>0);adjusted=c.np.where(V,rho*rv[:,None],rho*ri[:,None]);expected=old_v
        else:
            rv=c.np.divide(joint_v,old_v,out=c.np.zeros_like(old_v),where=old_v>0);ri=c.np.divide(joint_i,old_i,out=c.np.zeros_like(old_i),where=old_i>0);adjusted=c.np.where(V,c.RHO*rv[:,None],c.RHO*ri[:,None]);expected=joint_v
        av=(adjusted*V).sum(axis=1);mass_error=max(mass_error,float(c.np.max(abs(av-expected))));assert c.np.max(abs(adjusted.sum(axis=1)-1))<1e-12
        fallback=c.NN+c.CG-data['copyvalid'][begin:end]+c.GG*((~V)*adjusted).sum(axis=1);match=data['copyhit'][begin:end]+c.GG*(adjusted*hit).sum(axis=1)
        with c.np.errstate(divide='ignore'):lp=c.np.logaddexp(data['base'][begin:end]+c.np.log(fallback),data['bd'][begin:end]+c.np.log(match))
        logs.append(lp);rr=c.np.exp(data['base'][begin:end]-lp);dd=c.np.zeros(len(lp));has=match>0;dd[has]=c.np.exp(data['bd'][begin:end][has]-lp[has]);sumpost+=float((c.GG*adjusted*((~V)*rr[:,None]+hit*dd[:,None])).sum());sumvalid+=float(c.GG*av.sum())
    assert mass_error<1e-12;pred[mode]=c.np.concatenate(logs);intervention_checks[mode]=mass_error
    metrics[mode]=dict(mean_valid_GEN_mass=sumvalid/len(pred[mode]),GEN_posterior_sum=sumpost)
del data;c.gc.collect()
with c.np.load(c.B99/'DIAG_PREDICTIONS.npz') as z:
    for new,old in [('GLOBAL','GATE_SHARED'),('FIXED','GATE_FIXED'),('COPY_ONLY','COPY_ONLY'),('UNIFORM_GEN','UNIFORM_GEN_INTERVENTION')]:pred[new]=z[old]
symbols=int(bank['symbols'][diag].sum());docs=bank['doc'][diag]
with c.np.load(c.H/'DIAG_PREDICTIONS.npz') as z:
    for name,lp in pred.items():assert c.np.max(abs(z[name]-lp))<1e-10,name
for name,lp in pred.items():
    assert abs(result['metrics'][name]['BPC']+c.math.fsum(lp)/c.math.log(2)/symbols)<1e-10
    for key,value in metrics.get(name,{}).items():assert abs(result['metrics'][name][key]-value)<1e-8
def compare(diff,record):
    pd=c.np.array([c.math.fsum(diff[docs==d]) for d in c.DIAG]);rng=c.np.random.default_rng(10001);ci=c.np.quantile([c.math.fsum(pd[ix]) for ix in rng.integers(0,13,(1000,13))],[.025,.975])
    assert c.np.max(abs(ci-record['document_CI']))<1e-8
    for d,item,value in zip(c.DIAG,record['per_document'],pd):assert item['doc']==d and abs(item['gain_bits']-value)<1e-8
    return ci
for name,lp in pred.items():
    if name=='JOINT':continue
    diff=(pred['JOINT']-lp)/c.math.log(2);record=result['joint_contrasts'][name];assert abs(c.math.fsum(diff)-record['gain_bits'])<1e-8;compare(diff,record)
generated=bank['noncopy'][diag];copied=bank['hit'][diag,9:].any(axis=1)&bank['hit'][diag,1:9].any(axis=1)
for name,take in [('generated_noncopy',generated),('GEN_target_also_COPY',copied),('outside_generated_noncopy',~generated),('FIT_unregistered_word',bank['unseen'][diag])]:
    assert result['strata'][name]['rows']==int(take.sum())
    for other in c.PRIMARY:assert abs(c.math.fsum(((pred['JOINT']-pred[other])/c.math.log(2))[take])-result['strata'][name]['gains'][other])<1e-8
sel=result['SELECT_ONLY_contrast'];sel_diff=(pred['SELECT_ONLY']-pred['GLOBAL'])/c.math.log(2);compare(sel_diff,sel)
assert abs(c.math.fsum(sel_diff)-sel['gain_GLOBAL_bits'])<1e-8 and abs(c.math.fsum(sel_diff[generated])-sel['generated_noncopy_gain_bits'])<1e-8
selection=sel['gain_GLOBAL_bits']>=1 and sel['document_CI'][0]>0 and sel['generated_noncopy_gain_bits']>=1 and c.math.fsum(((pred['JOINT']-pred['MASS_ONLY'])/c.math.log(2))[generated])>=1
sample=int(generated.sum())>=20 and len(set(map(int,docs[generated])))>=5;quality=selection and all(result['joint_contrasts'][k]['gain_bits']>=1 and result['joint_contrasts'][k]['document_CI'][0]>0 for k in c.PRIMARY)
assert result['primary_contrasts']==list(c.PRIMARY) and result['quality_gate']==bool(quality) and result['selection_gate']==bool(selection) and result['sample_gate']==sample
assert result['rows']==int(diag.sum()) and result['symbols']==symbols
assert result['status']==('INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_CANDIDATE_CONTEXT_GAIN' if quality else 'NO_GAIN_IN_CANDIDATE_CONTEXT_SCOPE')
c.save('AUDIT.json',dict(status='PASS',independent_JAMO_all_relation_cells=True,SHUFFLE_relation_only=True,causal_row_identity_verified=True,synthetic_same_pair_different_third_context=True,gradient_checks=checks,zero_residual_equivalence_error=zero_equivalence,SELECT_MASS_intervention_valid_mass_errors=intervention_checks,all_DIAG_score_metrics_strata_document_CI_gates_replayed=True,EVAL_content_read=False,scope='JAMO feature decomposition independent; inherited B96 candidates/B98 parents; shared mixture contract but separately expanded likelihood and gradients',internal_seconds=c.time.perf_counter()-start));print('PASS candidate-context input, Credit, interventions and DIAG')
