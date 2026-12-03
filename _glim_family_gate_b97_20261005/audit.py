import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
bank=c.bank();models=c.load(c.H/'MODEL.json');fit=c.np.isin(bank['doc'],c.FIT);diag=~fit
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
    data=c.b.dataset(bank,fit,size);loss,gradient,lp,_,_,_=c.objective(x,spec,data,True)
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
    assert abs(float(c.np.max(abs(gradient)))-model['max_abs_gradient'])<1e-9 and model['certified']
    choices=c.np.flatnonzero(fit);selected=choices[c.np.linspace(0,len(choices)-1,16,dtype=int)];mask=c.np.zeros(len(fit),dtype=bool);mask[selected]=True
    small=c.b.dataset(bank,mask,size);_,gsmall=c.objective(x,spec,small);fd_error=0.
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
    data_diag=c.b.dataset(bank,diag,size);pi_ind,_,_,_=components(model)
    invalid_diag=1-data_diag['valid'];rest=invalid_diag@pi_ind;matches=c.np.asarray(data_diag['hit']@pi_ind).ravel()
    with c.np.errstate(divide='ignore'):pred[model['kind']]=c.np.logaddexp(data_diag['base']+c.np.log(rest),data_diag['bd']+c.np.log(matches))
    maxnorm=max(maxnorm,float(c.np.max(abs(rest+data_diag['valid']@pi_ind-1))))
    checks[model['kind']]=dict(full_gradient_error=gerror,gate_and_internal_finite_difference_error=fd_error,centered_constant_shift_error=invariance)
    del data,invalid,data_diag,invalid_diag,small;c.gc.collect()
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
result=c.load(c.H/'RESULT.json');symbols=int(bank['symbols'][diag].sum());docs=bank['doc'][diag]
with c.np.load(c.H/'DIAG_PREDICTIONS.npz') as z:
    for name,lp in pred.items():assert c.np.max(abs(z[name]-lp))<1e-10
    pred['B96_SHARED']=z['B96_SHARED'];pred['B96_COPY_ONLY']=z['B96_COPY_ONLY']
with c.np.load(c.B96/'DIAG_PREDICTIONS.npz') as z:
    assert c.np.array_equal(pred['B96_SHARED'],z['SHARED']) and c.np.array_equal(pred['B96_COPY_ONLY'],z['COPY_ONLY'])
for name,lp in pred.items():
    if name.startswith('B96_'):continue
    assert abs(result['metrics'][name]['BPC']+float(lp.sum()/c.math.log(2)/symbols))<1e-10
    assert abs(result['metrics'][name]['gain_R_bits']-float((lp-pred['R']).sum()/c.math.log(2)))<1e-8
for name,lp in pred.items():
    if name=='GATE_SHARED':continue
    diff=(pred['GATE_SHARED']-lp)/c.math.log(2);perdoc=c.np.array([c.math.fsum(diff[docs==doc]) for doc in c.DIAG]);rng=c.np.random.default_rng(9701)
    totals=[c.math.fsum(perdoc[ix]) for ix in rng.integers(0,13,size=(1000,13))];ci=c.np.quantile(totals,[.025,.975])
    assert c.np.max(abs(ci-result['shared_contrasts'][name]['document_CI']))<1e-8
    assert abs(c.math.fsum(diff)-result['shared_contrasts'][name]['gain_bits'])<1e-8
quality=all(result['shared_contrasts'][name]['gain_bits']>=1 and result['shared_contrasts'][name]['document_CI'][0]>0 for name in result['primary_contrasts'])
generated=bank['noncopy'][diag];sample=generated.sum()>=20 and len(set(map(int,docs[generated])))>=5
assert result['quality_gate']==quality and result['sample_gate']==bool(sample)
assert result['status']==('INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_GAIN' if quality else 'NO_GAIN_IN_SEPARATED_FAMILY_ROLE_SCOPE')
c.save('AUDIT.json',dict(status='PASS',B96_closure_verified=True,factorization_equivalent_rows=len(bank['base']),max_pi_equivalence_error=pi_error,
                         max_logprob_equivalence_error=lp_error,all_family_internal_gradient_checks=checks,normalization_max_error=maxnorm,
                         full_DIAG_score_CI_gate_replay=True,negative_credit_and_invalid_controls=True,duplicate_target_mass_control=True,
                         EVAL_content_read=False,scope='New family/conditional Credit and objective only; canonical candidate bank inherited from verified B96 closure',
                         internal_seconds=c.time.perf_counter()-start))
print('PASS hierarchical Credit, factorization and frozen DIAG')
