import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
bank=c.bank();models=c.load(c.H/'MODEL.json');fit=c.np.isin(bank['doc'],c.FIT);diag=~fit
lodo=c.lodo(bank);input_record=c.load(c.H/'FIT_INPUT.json');certified=all(m['certified'] for m in models)
assert input_record['R_LODO_logprob_sha256']==c.hashlib.sha256(lodo[fit].tobytes()).hexdigest()
assert input_record['FIT_row_identity_sha256']==c.hashlib.sha256(c.np.c_[bank['doc'][fit],bank['pos'][fit]].tobytes()).hexdigest()
assert input_record['DIAG_R_sha256']==c.hashlib.sha256(bank['base'][diag].tobytes()).hexdigest()
assert input_record['D_sha256']==c.hashlib.sha256(bank['bd'].tobytes()).hexdigest()
assert c.load(c.H/'MODEL_FREEZE.json')['files']['MODEL.json']==c.sha(c.H/'MODEL.json')
old=next(m for m in c.load(c.B96/'MODEL.json') if m['kind']=='SHARED')
def components(model):
    kind=model['kind'];x=c.np.array(model['parameters']);ng=1 if kind=='COPY_ONLY' else 2;size=9 if ng==1 else c.K
    gate_logits=[0.,c.math.log(.25/1.25)+x[0]] if ng==1 else [0.,c.math.log(.25)+x[0],c.math.log(.25)+x[1]]
    top=max(gate_logits);weights=[c.math.exp(v-top) for v in gate_logits];gamma=c.np.array([v/sum(weights) for v in weights])
    shift=c.np.zeros(size);score=c.np.zeros(size);center=c.np.zeros(size)
    if kind in ('GATE_SHARED','GATE_FIXED','COPY_ONLY'):
        delta=x[ng:];shift[1:9]=delta[:8]
        if kind=='GATE_SHARED':
            for i,prog in enumerate(c.b.PROGRAMS):shift[9+i]=delta[8+i//56]+delta[45+prog[1]]+delta[53+prog[2]]
        elif kind=='GATE_FIXED':shift[9:]=delta[8:]
        score=shift.copy()
    elif kind=='GATE_FROZEN_B96':
        score[1:9]=c.np.log(old['pi'][1:9]);score[9:]=c.np.log(old['pi'][9:])
    else:assert kind=='GATE_ONLY'
    pi=c.np.zeros(size);pi[0]=gamma[0];conditional=[]
    for family,sl in enumerate([slice(1,9)]+([slice(9,None)] if ng==2 else []),1):
        relative=c.np.exp(score[sl]-score[sl].max());rho=relative/relative.sum();conditional.append(rho);pi[sl]=gamma[family]*rho
        center[sl]=shift[sl]-c.math.fsum(shift[sl])/len(shift[sl])
    return pi,gamma,conditional,center
# Probability factorization equals the original B96 model on every row.
flat=c.np.array(old['pi']);family=c.np.array([flat[0],flat[1:9].sum(),flat[9:].sum()]);eta=c.np.log(family[1:]/family[0])-c.math.log(.25)
restored={'kind':'GATE_SHARED','parameters':[*eta,*old['delta']]};restored_pi=components(restored)[0]
alldata=c.b.dataset(bank,c.np.ones(len(fit),dtype=bool),c.K)
pi_error=float(c.np.max(abs(flat-restored_pi)));lp_error=float(c.np.max(abs(c.logprobs(flat,alldata)-c.logprobs(restored_pi,alldata))))
assert pi_error<1e-13 and lp_error<1e-10
del alldata;c.gc.collect()
pred={'R':bank['base'][diag]};checks={};maxnorm=0.
for model in models:
    spec=c.spec_for(model['kind']);x=c.np.array(model['parameters']);pi,gamma,rho,center=components(model);size=len(pi);ng=spec['gates']
    assert c.np.max(abs(pi-c.np.array(model['pi'])))<1e-13
    data=c.b.dataset(bank,fit,size);data['base']=lodo[fit];loss,gradient,lp,_,_,_=c.objective(x,spec,data,True)
    invalid=1-data['valid'];fallback=invalid@pi;match=c.np.asarray(data['hit']@pi).ravel()
    with c.np.errstate(divide='ignore'):ind_lp=c.np.logaddexp(data['base']+c.np.log(fallback),data['bd']+c.np.log(match))
    assert c.np.max(abs(ind_lp-lp))<1e-10
    rR=c.np.exp(data['base']-ind_lp);rD=c.np.zeros(len(lp));hit_rows=c.np.asarray(data['hit'].sum(axis=1)).ravel()>0
    rD[hit_rows]=c.np.exp(data['bd'][hit_rows]-ind_lp[hit_rows])
    posterior=pi*(invalid.T@rR+c.np.asarray(data['hit'].T@rD).ravel())
    gcall=c.np.zeros(size);gates=[]
    for family,sl in enumerate([slice(1,9)]+([slice(9,None)] if ng==2 else []),1):
        responsibility=c.math.fsum(posterior[sl]);gates.append(len(lp)*gamma[family]-responsibility+x[family-1])
        gcall[sl]=rho[family-1]*responsibility-posterior[sl]+center[sl]
    independent=list(gates)
    if model['kind'] in ('GATE_SHARED','GATE_FIXED','COPY_ONLY'):
        delta_gradient=c.np.zeros(len(x)-ng);delta_gradient[:8]=gcall[1:9]
        if model['kind']=='GATE_FIXED':delta_gradient[8:]=gcall[9:]
        elif model['kind']=='GATE_SHARED':
            for i,prog in enumerate(c.b.PROGRAMS):
                for col in (8+i//56,45+prog[1],53+prog[2]):delta_gradient[col]+=gcall[9+i]
        independent.extend(delta_gradient)
    independent=c.np.array(independent);gerror=float(c.np.max(abs(independent-gradient)));assert gerror<1e-8
    penalty=.5*(c.np.dot(x[:ng],x[:ng])+c.np.dot(center,center));assert abs(loss-(-(ind_lp-data['base']).sum()+penalty))<1e-9
    assert abs(float(c.np.max(abs(gradient)))-model['max_abs_gradient'])<1e-9 and model['certified']==(c.np.max(abs(gradient))<=.001)
    choices=c.np.flatnonzero(fit);selected=choices[c.np.linspace(0,len(choices)-1,16,dtype=int)];mask=c.np.zeros(len(fit),dtype=bool);mask[selected]=True
    small=c.b.dataset(bank,mask,size);small['base']=lodo[mask];_,gsmall=c.objective(x,spec,small);fd_error=0.
    internal_probes=c.np.linspace(ng,len(x)-1,min(12,len(x)-ng),dtype=int) if len(x)>ng else c.np.array([],dtype=int)
    probes=c.np.unique(c.np.r_[c.np.arange(ng),internal_probes])
    for j in probes:
        hi=x.copy();lo=x.copy();hi[j]+=1e-5;lo[j]-=1e-5
        fd=(c.objective(hi,spec,small)[0]-c.objective(lo,spec,small)[0])/2e-5;fd_error=max(fd_error,abs(fd-gsmall[j]))
    assert fd_error<1e-5
    # Family-constant internal shifts must leave probabilities AND centered prior unchanged.
    invariance=0.
    if spec['F'] is not None:
        shifted=x.copy();shifted[ng:ng+8]+=1.7
        if model['kind']=='GATE_SHARED':shifted[ng+8:ng+45]-=.6
        elif model['kind']=='GATE_FIXED':shifted[ng+8:]-=.6
        a=c.probabilities(x,spec);b=c.probabilities(shifted,spec)
        invariance=max(float(c.np.max(abs(a[0]-b[0]))),float(c.np.max(abs(a[3]-b[3]))));assert invariance<1e-12
    if not certified:
        checks[model['kind']]=dict(full_gradient_error=gerror,gate_and_internal_finite_difference_error=fd_error,centered_constant_shift_error=invariance)
        del data,invalid,small;c.gc.collect();continue
    del data,invalid,small;c.gc.collect()
    data_diag=c.b.dataset(bank,diag,size);pi_ind,_,_,_=components(model)
    invalid_diag=1-data_diag['valid'];rest=invalid_diag@pi_ind;matches=c.np.asarray(data_diag['hit']@pi_ind).ravel()
    with c.np.errstate(divide='ignore'):pred[model['kind']]=c.np.logaddexp(data_diag['base']+c.np.log(rest),data_diag['bd']+c.np.log(matches))
    maxnorm=max(maxnorm,float(c.np.max(abs(rest+data_diag['valid']@pi_ind-1))))
    checks[model['kind']]=dict(full_gradient_error=gerror,gate_and_internal_finite_difference_error=fd_error,centered_constant_shift_error=invariance)
    del data_diag,invalid_diag;c.gc.collect()
# Missing and wrong-output observations have distinct negative Credit.
spec=c.spec_for('GATE_ONLY');zero=c.np.zeros(2);V=c.np.zeros((1,c.K));V[:,9:]=1;hit=c.b.csr_matrix(V.shape)
negative=dict(valid=V,hit=hit,base=c.np.array([c.math.log(.01)]),bd=c.np.array([c.math.log(.9)]))
g=c.objective(zero,spec,negative)[1];assert g[1]>0
negative['valid']=c.np.zeros_like(V);assert c.np.max(abs(c.objective(zero,spec,negative)[1]))<1e-12
# Two distinct actions may make the same output; their target masses add.
V=c.np.zeros((1,c.K));V[0,[1,9,10]]=1;hit=V.copy()
duplicate=dict(valid=V,hit=c.b.csr_matrix(hit),base=c.np.array([c.math.log(.01)]),bd=c.np.array([c.math.log(.9)]))
pi=c.probabilities(zero,spec)[0];expected=.01*(1-pi[[1,9,10]].sum())+.9*pi[[1,9,10]].sum()
assert abs(c.objective(zero,spec,duplicate,True)[2][0]-c.math.log(expected))<1e-12
result=c.load(c.H/'RESULT.json')
if not certified:
    assert result['status']=='INCONCLUSIVE_OPTIMIZATION' and result['DIAG_quality_computed'] is False
    assert not (c.H/'DIAG_PREDICTIONS.npz').exists()
    c.save('AUDIT.json',dict(status='PASS_OPTIMIZATION_INCONCLUSIVE',all_family_internal_gradient_checks=checks,DIAG_quality_computed=False,EVAL_content_read=False,internal_seconds=c.time.perf_counter()-start));print('PASS FIT gradients; no DIAG scoring');raise SystemExit(0)
# Uniform GEN intervention: preserve COPY/NONE and GEN gate exactly.
shared=next(m for m in models if m['kind']=='GATE_SHARED');newpi=components(shared)[0];uniform=c.np.r_[newpi[:9],c.np.full(c.K-9,c.math.fsum(newpi[9:])/(c.K-9))]
assert c.np.max(abs(uniform-c.np.array(c.load(c.H/'UNIFORM_GEN_INTERVENTION.json')['pi'])))<1e-13
assert c.np.array_equal(uniform[:9],newpi[:9]) and abs(c.math.fsum(uniform[9:])-c.math.fsum(newpi[9:]))<1e-13
data=c.b.dataset(bank,diag,c.K);invalid=1-data['valid'];fallback=invalid@uniform;hit=c.np.asarray(data['hit']@uniform).ravel()
with c.np.errstate(divide='ignore'):pred['UNIFORM_GEN_INTERVENTION']=c.np.logaddexp(data['base']+c.np.log(fallback),data['bd']+c.np.log(hit))
del data,invalid;c.gc.collect()
symbols=int(bank['symbols'][diag].sum());docs=bank['doc'][diag]
with c.np.load(c.H/'DIAG_PREDICTIONS.npz') as z:
    for name,lp in pred.items():assert c.np.max(abs(z[name]-lp))<1e-10
    for kind in c.KINDS:pred['B97_'+kind]=z['B97_'+kind]
with c.np.load(c.B97/'DIAG_PREDICTIONS.npz') as z:
    for kind in c.KINDS:assert c.np.array_equal(pred['B97_'+kind],z[kind])
for name,lp in pred.items():
    if name.startswith('B97_'):continue
    assert abs(result['metrics'][name]['BPC']+float(lp.sum()/c.math.log(2)/symbols))<1e-10
    assert abs(result['metrics'][name]['gain_R_bits']-float((lp-pred['R']).sum()/c.math.log(2)))<1e-8
for name,lp in pred.items():
    if name=='GATE_SHARED':continue
    diff=(pred['GATE_SHARED']-lp)/c.math.log(2);perdoc=c.np.array([c.math.fsum(diff[docs==doc]) for doc in c.DIAG]);rng=c.np.random.default_rng(9901)
    totals=[c.math.fsum(perdoc[ix]) for ix in rng.integers(0,13,size=(1000,13))];ci=c.np.quantile(totals,[.025,.975])
    assert c.np.max(abs(ci-result['shared_contrasts'][name]['document_CI']))<1e-8
    assert abs(c.math.fsum(diff)-result['shared_contrasts'][name]['gain_bits'])<1e-8
quality=all(result['shared_contrasts'][name]['gain_bits']>=1 and result['shared_contrasts'][name]['document_CI'][0]>0 for name in result['primary_contrasts'])
generated=bank['noncopy'][diag];sample=generated.sum()>=20 and len(set(map(int,docs[generated])))>=5
assert result['quality_gate']==quality and result['sample_gate']==bool(sample)
assert result['status']==('INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_SELECTION_GAIN' if quality else 'NO_GAIN_IN_CROSSFIT_ROLE_SCOPE')
# Independent per-row posterior partitions and strata, with original DIAG R/D.
credit_error=0.
for name in (*c.KINDS,'UNIFORM_GEN_INTERVENTION'):
    pi=uniform if name=='UNIFORM_GEN_INTERVENTION' else components(next(m for m in models if m['kind']==name))[0]
    data=c.b.dataset(bank,diag,len(pi));V=data['valid'];H=data['hit'];lp=pred[name];rr=c.np.exp(data['base']-lp);dd=c.np.zeros(len(lp));active=c.np.asarray(H.sum(axis=1)).ravel()>0;dd[active]=c.np.exp(data['bd'][active]-lp[active])
    values={'NONE':rr*pi[0]}
    for label,sl in [('COPY',slice(1,9)),('GEN',slice(9,None))]:
        values[label+'_matching']=dd*c.np.asarray(H[:,sl]@pi[sl]).ravel()
        values[label+'_invalid']=rr*((1-V[:,sl])@pi[sl])
    assert c.np.max(abs(sum(values.values())-1))<1e-10
    for key,value in values.items():credit_error=max(credit_error,abs(c.math.fsum(value)-result['posterior_sums'][name][key]))
    assert credit_error<1e-8
    if name in c.KINDS:
        assert abs(float((V[:,1:9]@pi[1:9]).mean())-result['metrics'][name]['mean_valid_COPY_mass'])<1e-12
        genmass=float((V[:,9:]@pi[9:]).mean()) if len(pi)>9 else 0.
        assert abs(genmass-result['metrics'][name]['mean_valid_GEN_mass'])<1e-12
    del data,V,H;c.gc.collect()
assert result['primary_contrasts']==list(c.PRIMARY) and result['rows']==int(diag.sum()) and result['symbols']==symbols
for name,take in [('generated_noncopy',generated),('outside_generated_noncopy',~generated),('FIT_unregistered_word',bank['unseen'][diag])]:
    assert result['strata'][name]['rows']==int(take.sum())
    for comp in c.PRIMARY:assert abs(c.math.fsum(((pred['GATE_SHARED']-pred[comp])/c.math.log(2))[take])-result['strata'][name]['gains'][comp])<1e-8
c.save('AUDIT.json',dict(status='PASS',B96_closure_verified=True,factorization_equivalent_rows=len(bank['base']),max_pi_equivalence_error=pi_error,
                         max_logprob_equivalence_error=lp_error,all_family_internal_gradient_checks=checks,normalization_max_error=maxnorm,
                         full_DIAG_score_CI_gate_replay=True,uniform_GEN_fixed_gate_COPY_verified=True,parent_row_identity_and_DIAG_D_unchanged=True,posterior_max_error=credit_error,negative_credit_and_invalid_controls=True,duplicate_target_mass_control=True,
                         EVAL_content_read=False,scope='FIT R_LODO gradients and frozen original-R DIAG; B98 parent and B96 candidate audits inherited',
                         internal_seconds=c.time.perf_counter()-start))
print('PASS hierarchical Credit, factorization and frozen DIAG')
