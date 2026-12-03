import core as k
k.verify();start=k.time.perf_counter()
for e in k.load(k.H/'AUDIT_LOCK.json')['files']:assert k.sha(e['path'])==e['sha256']
d=k.dataset();models=k.load(k.B102/'MODEL.json');n=len(d['base']);logs={kind:[] for kind in k.KINDS};grad=k.np.zeros((13,k.G,k.STATES));counts=k.np.zeros_like(grad,dtype=k.np.int32);grad_noncopy=k.np.zeros_like(grad);counts_noncopy=k.np.zeros_like(counts);normal_error=mass_error=0.;active_rows=0;row_gradient_sum=0.
# Dense old-score expansion differs from the main joint-score projection lookup.
def independent_rho(kind,begin,end):
    V=d['valid'][begin:end]
    if kind=='FIXED':return k.np.broadcast_to(d['RF'],V.shape)
    if kind=='SHARED':return k.np.broadcast_to(k.u.a.RHO,V.shape)
    model=next(m for m in models if m['kind']==kind);score=k.u.a.residual(k.np.array(model['parameters']),kind,d['features'],begin,end)+k.u.a.LOGRHO
    rho=k.np.exp(score-score.max(axis=1,keepdims=True));return rho/rho.sum(axis=1,keepdims=True)

def independent_match(rho,V,hit,begin,end):
    jv=(rho*V).sum(axis=1);ji=(rho*(~V)).sum(axis=1)
    av=k.np.divide(d['pv'][begin:end],jv,out=k.np.zeros_like(jv),where=jv>0);ai=k.np.divide(d['iv'][begin:end],ji,out=k.np.zeros_like(ji),where=ji>0)
    adjusted=k.np.where(V,rho*av[:,None],rho*ai[:,None]);pv=(adjusted*V).sum(axis=1);iv=(adjusted*(~V)).sum(axis=1)
    fallback=d['NN']+d['CG']-d['copyvalid'][begin:end]+d['GG']*iv;match=d['copyhit'][begin:end]+d['GG']*(adjusted*hit).sum(axis=1)
    with k.np.errstate(divide='ignore'):lp=k.np.logaddexp(d['base'][begin:end]+k.np.log(fallback),d['bd'][begin:end]+k.np.log(match))
    return lp,adjusted,pv,iv
for begin in range(0,n,193):
    end=min(n,begin+193);V=d['valid'][begin:end];hit=d['hit'][begin:end]
    for kind in k.KINDS:
        lp,adjusted,pv,iv=independent_match(independent_rho(kind,begin,end),V,hit,begin,end);logs[kind].append(lp)
        normal_error=max(normal_error,float(k.np.max(abs(adjusted.sum(axis=1)-1))));mass_error=max(mass_error,float(k.np.max(abs(pv-d['pv'][begin:end]))),float(k.np.max(abs(iv-d['iv'][begin:end]))))
    lp,adjusted,pv,iv=independent_match(k.np.broadcast_to(d['RF'],V.shape),V,hit,begin,end)
    observed=d['GG']*adjusted*hit*k.np.exp(d['bd'][begin:end]-lp)[:,None];pg=observed.sum(axis=1);q=k.np.divide(adjusted*V,pv[:,None],out=k.np.zeros_like(adjusted),where=pv[:,None]>0);g=q*pg[:,None]-observed;active_rows+=int((pg>0).sum());row_gradient_sum=max(row_gradient_sum,float(k.np.max(abs(g.sum(axis=1)))))
    sig=d['features']['joint'][begin:end];state=k.np.where(sig==255,125,sig).astype(k.np.int64)
    for row in range(end-begin):
        doc=int(d['docindex'][begin+row]);k.np.add.at(grad[doc],(k.np.arange(k.G),state[row]),g[row]);support=V[row]&(pg[row]>0);k.np.add.at(counts[doc],(k.np.flatnonzero(support),state[row,support]),1)
        if d['noncopy'][begin+row]:
            k.np.add.at(grad_noncopy[doc],(k.np.arange(k.G),state[row]),g[row]);k.np.add.at(counts_noncopy[doc],(k.np.flatnonzero(support),state[row,support]),1)
logs={kind:k.np.concatenate(v) for kind,v in logs.items()}
with k.np.load(k.H/'FIT_PREDICTIONS.npz') as z:lp_error=max(float(k.np.max(abs(logs[kind]-z[kind]))) for kind in k.KINDS)
with k.np.load(k.H/'FIT_CREDIT.npz') as z:
    gradient_error=float(k.np.max(abs(grad-z['gradient_by_doc_call_state'])));assert k.np.array_equal(counts,z['active_action_row_counts']);assert k.np.array_equal(counts_noncopy,z['counts_noncopy']);gradient_error=max(gradient_error,float(k.np.max(abs(grad_noncopy-z['gradient_noncopy']))))
assert lp_error<1e-10 and gradient_error<1e-10 and mass_error<1e-12 and normal_error<1e-12
# At zero residual, matched FIXED is the independently computed original FIXED mixture.
reference=k.load(k.u.a.B99/'MODEL.json');pi=k.np.array(next(m for m in reference if m['kind']=='GATE_FIXED')['pi']);bank=k.u.a.c.bank();take=k.np.isin(bank['doc'],k.FIT);raw=k.u.a.b.dataset(bank,take,len(pi));raw['base']=k.u.a.c.lodo(bank)[take];original=k.u.a.c.logprobs(pi,raw);zero_error=float(k.np.max(abs(original-logs['FIXED'])));assert zero_error<1e-10;del bank,raw;k.gc.collect()
# Prespecified 16 evenly spaced generated FIT rows plus 16 uniform FIT rows.
generated=k.np.flatnonzero(d['noncopy']);selected=k.np.unique(k.np.concatenate((generated[k.np.linspace(0,len(generated)-1,16,dtype=int)],k.np.linspace(0,n-1,16,dtype=int))));V=d['valid'][selected];hit=d['hit'][selected];rho=k.np.broadcast_to(d['RF'],V.shape);pv=d['pv'][selected];iv=d['iv'][selected];base=d['base'][selected];bd=d['bd'][selected];cv=d['copyvalid'][selected];ch=d['copyhit'][selected];sig=d['features']['joint'][selected]
def fd_read(theta,action,state):
    score=k.np.zeros(V.shape);score[:,action]=theta*(sig[:,action]==state);w=rho*k.np.exp(score);w/=w.sum(axis=1,keepdims=True);jv=(w*V).sum(axis=1);ji=(w*(~V)).sum(axis=1);av=k.np.divide(pv,jv,out=k.np.zeros_like(jv),where=jv>0);ai=k.np.divide(iv,ji,out=k.np.zeros_like(ji),where=ji>0);adjusted=k.np.where(V,w*av[:,None],w*ai[:,None]);fallback=d['NN']+d['CG']-cv+d['GG']*(adjusted*(~V)).sum(axis=1);match=ch+d['GG']*(adjusted*hit).sum(axis=1)
    with k.np.errstate(divide='ignore'):lp=k.np.logaddexp(base+k.np.log(fallback),bd+k.np.log(match))
    return -k.math.fsum(lp-base)
ph=(rho*hit).sum(axis=1);match=ch+d['GG']*ph;fallback=d['NN']+d['CG']-cv+d['GG']*iv
with k.np.errstate(divide='ignore'):lp=k.np.logaddexp(base+k.np.log(fallback),bd+k.np.log(match))
post=d['GG']*rho*hit*k.np.exp(bd-lp)[:,None];pg=post.sum(axis=1);q=k.np.divide(rho*V,pv[:,None],out=k.np.zeros_like(post),where=pv[:,None]>0);g=q*pg[:,None]-post;small=k.np.zeros((k.G,126));states=k.np.where(sig==255,125,sig).astype(k.np.int64)
for row in range(len(selected)):k.np.add.at(small,(k.np.arange(k.G),states[row]),g[row])
probes=k.np.argsort(abs(small[:,:125].ravel()))[-8:];fd_error=0.
for flat in probes:
    action,state=divmod(int(flat),125);fd=(fd_read(1e-5,action,state)-fd_read(-1e-5,action,state))/2e-5;fd_error=max(fd_error,abs(fd-small[action,state]))
assert fd_error<1e-5
r=k.load(k.H/'RESULT.json');assert r['fit_updates']==0 and r['DIAG_scored'] is False and r['source_model_sha256']==k.sha(k.B102/'MODEL.json');symbols=int(d['symbols'].sum());active=0
for kind,lp in logs.items():
    diff=(lp-logs['FIXED'])/k.math.log(2);m=r['metrics'][kind];assert abs(m['BPC']+k.math.fsum(lp)/k.math.log(2)/symbols)<1e-10
    for field,value in [('gain_FIXED_bits',k.math.fsum(diff)),('noncopy_gain_FIXED_bits',k.math.fsum(diff[d['noncopy']])),('outside_noncopy_gain_FIXED_bits',k.math.fsum(diff[~d['noncopy']]))]:assert abs(m[field]-value)<1e-8
    for doc,item in zip(k.FIT,m['per_document']):assert item['doc']==doc and abs(item['gain_bits']-k.math.fsum(diff[d['doc']==doc]))<1e-8
# Independently enumerate all four prespecified gradient support views.
def check_view(gg,cc,record,details,grouping):
    total=gg.sum(axis=0);positive=(gg>1e-12).sum(axis=0);negative=(gg<-1e-12).sum(axis=0);rolecalls=0;qpairs=0;qgroups=0;qroles=set();pairs=0;pair=[];expected_calls=[];expected_queries=[]
    for state in range(125):
        cls=[state%5,state//5%5,state//25];pair.append(sum((1<<f) for f,v in enumerate(cls) if v in (1,4)))
    for action in range(gg.shape[1]):
        pos=[s for s in range(125) if total[action,s]>1e-12 and positive[action,s]>=3];neg=[s for s in range(125) if total[action,s]<-1e-12 and negative[action,s]>=3]
        if pos and neg:rolecalls+=1;pairs+=len(pos)*len(neg);expected_calls.append((action,pos,neg))
        for mask in range(8):
            ps=[s for s in pos if pair[s]==mask];ns=[s for s in neg if pair[s]==mask]
            if ps and ns:qgroups+=1;qpairs+=len(ps)*len(ns);qroles.add(action);expected_queries.append((action,mask,ps,ns))
    expected=dict(role_reversal_calls=rolecalls,role_state_pair_count=pairs,same_pairmask_reversal_calls=len(qroles),same_pairmask_groups=qgroups,same_pairmask_state_pair_count=qpairs);assert expected==record
    for key,value in expected.items():assert details[key]==value
    actual_calls=[(item['action'],[v['state'] for v in item['positive']],[v['state'] for v in item['negative']]) for item in details['calls']]
    actual_queries=[(item['action'],item['pairmask'],[v['state'] for v in item['positive']],[v['state'] for v in item['negative']]) for item in details['query_groups']]
    assert actual_calls==expected_calls and actual_queries==expected_queries
    for records in (details['calls'],details['query_groups']):
     for item in records:
        action=item['action'];program=k.u.a.b.PROGRAMS[action] if grouping=='role' else list(k.u.a.b.OPERATORS[action]);assert item['program']==program
        for side in ('positive','negative'):
         for cell in item[side]:
          s=cell['state'];assert abs(cell['gradient']-total[action,s])<1e-10 and cell['positive_docs']==int(positive[action,s]) and cell['negative_docs']==int(negative[action,s]) and cell['action_row_support']==int(cc[:,action,s].sum())
    return qgroups
rev=k.load(k.H/'REVERSALS.json');check_view(grad,counts,r['reversal_summary'],rev['all_roles'],'role');check_view(grad_noncopy,counts_noncopy,r['noncopy_role_reversal_summary'],rev['noncopy_roles'],'role')
check_view(grad.reshape(13,37,56,126).sum(axis=2),counts.reshape(13,37,56,126).sum(axis=2),r['operator_reversal_summary'],rev['all_operators'],'operator')
qgroups=check_view(grad_noncopy.reshape(13,37,56,126).sum(axis=2),counts_noncopy.reshape(13,37,56,126).sum(axis=2),r['noncopy_operator_reversal_summary'],rev['noncopy_operators'],'operator')
assert r['rows']==n and r['symbols']==symbols and r['FIT_docs']==k.FIT
assert r['active_GEN_target_rows']==active_rows and r['noncopy_generated_rows']==int(d['noncopy'].sum())
assert abs(r['max_row_gradient_sum']-row_gradient_sum)<1e-12 and r['matched_joint_positive']==(r['metrics']['JOINT']['gain_FIXED_bits']>0)
expected_next='DESIGN_FIXED_BASE_CONTEXT_RESIDUAL' if r['metrics']['JOINT']['gain_FIXED_bits']>0 and r['metrics']['JOINT']['noncopy_gain_FIXED_bits']>0 and qgroups>0 else 'INSPECT_CALL_OR_GLOBAL_PREFERENCE_WITHOUT_ADOPTION';assert r['next_action']==expected_next
k.save('AUDIT.json',dict(status='PASS_FIT_MATCHED_CREDIT_SCOPE',whole_FIT_matched_predictions_replayed=True,whole_FIT_gradient_and_count_table_replayed=True,reversal_summary_and_cells_replayed=True,all_four_support_lists_complete=True,activity_and_gradient_sum_metadata_replayed=True,zero_FIXED_error=zero_error,max_prediction_error=lp_error,max_gradient_error=gradient_error,max_normalization_error=normal_error,max_mass_error=mass_error,FD_rows=len(selected),finite_difference_error=fd_error,fit_updates=0,DIAG_scored=False,scope='FIT only, independent dense action adjustment and add.at plus numerical matched-read gradient; no transfer or ownership claim',internal_seconds=k.time.perf_counter()-start));print('PASS whole FIT matched distributions, Credit and direction support')
