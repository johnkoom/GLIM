import core as c
c.verify();start=c.time.perf_counter();models=c.load(c.B102/'MODEL.json');assert all(m['certified'] for m in models)
assert c.load(c.B102/'AUDIT.json')['all_five_rawgradient_certified'];d=c.dataset();n=len(d['base']);logs={name:[] for name in c.KINDS}
grad=c.np.zeros((13,c.G,c.STATES));counts=c.np.zeros_like(grad,dtype=c.np.int32);grad_noncopy=c.np.zeros_like(grad);counts_noncopy=c.np.zeros_like(counts);active=0;maxsum=0.
for begin in range(0,n,256):
    end=min(n,begin+256)
    for kind in c.KINDS:logs[kind].append(c.matched_lp(c.latent_rho(kind,models,d,begin,end),d,begin,end))
    g,pg,lp=c.credit(d,begin,end);active+=int((pg>0).sum());maxsum=max(maxsum,float(c.np.max(abs(g.sum(axis=1)))))
    sig=d['features']['joint'][begin:end];state=c.np.where(sig==255,125,sig).astype(c.np.int64);ix=d['docindex'][begin:end,None]*c.G*c.STATES+c.np.arange(c.G)[None,:]*c.STATES+state
    # Per-document bins avoid allocating all13 documents for every chunk.
    support=d['valid'][begin:end]&(pg[:,None]>0)
    local=c.np.arange(c.G)[None,:]*c.STATES+state
    for doc in c.np.unique(d['docindex'][begin:end]):
        rows=d['docindex'][begin:end]==doc;key=local[rows];value=g[rows];nz=value!=0;has=support[rows]
        grad[doc].ravel()[:]+=c.np.bincount(key[nz],weights=value[nz],minlength=c.G*c.STATES)
        counts[doc].ravel()[:]+=c.np.bincount(key[has],minlength=c.G*c.STATES).astype(c.np.int32)
        rows=rows&d['noncopy'][begin:end];key=local[rows];value=g[rows];nz=value!=0;has=support[rows]
        grad_noncopy[doc].ravel()[:]+=c.np.bincount(key[nz],weights=value[nz],minlength=c.G*c.STATES)
        counts_noncopy[doc].ravel()[:]+=c.np.bincount(key[has],minlength=c.G*c.STATES).astype(c.np.int32)
logs={k:c.np.concatenate(v) for k,v in logs.items()};c.np.savez(c.H/'FIT_PREDICTIONS.npz',**logs);c.np.savez(c.H/'FIT_CREDIT.npz',gradient_by_doc_call_state=grad,active_action_row_counts=counts,gradient_noncopy=grad_noncopy,counts_noncopy=counts_noncopy)
rev=c.reversals(grad,counts);noncopy_rev=c.reversals(grad_noncopy,counts_noncopy);op_rev=c.reversals(grad.reshape(13,37,56,c.STATES).sum(axis=2),counts.reshape(13,37,56,c.STATES).sum(axis=2),grouping='operator');op_noncopy_rev=c.reversals(grad_noncopy.reshape(13,37,56,c.STATES).sum(axis=2),counts_noncopy.reshape(13,37,56,c.STATES).sum(axis=2),grouping='operator');c.save('REVERSALS.json',dict(all_roles=rev,noncopy_roles=noncopy_rev,all_operators=op_rev,noncopy_operators=op_noncopy_rev));metrics={};symbols=int(d['symbols'].sum())
for kind,lp in logs.items():
    diff=(lp-logs['FIXED'])/c.math.log(2);metrics[kind]=dict(BPC=float(-lp.sum()/c.math.log(2)/symbols),gain_FIXED_bits=float(diff.sum()),noncopy_gain_FIXED_bits=float(diff[d['noncopy']].sum()),outside_noncopy_gain_FIXED_bits=float(diff[~d['noncopy']].sum()),per_document=[dict(doc=doc,gain_bits=float(diff[d['doc']==doc].sum())) for doc in c.FIT])
matched_positive=metrics['JOINT']['gain_FIXED_bits']>0;query_repeat=op_noncopy_rev['same_pairmask_groups']>0;noncopy_positive=metrics['JOINT']['noncopy_gain_FIXED_bits']>0
next_action='DESIGN_FIXED_BASE_CONTEXT_RESIDUAL' if matched_positive and noncopy_positive and query_repeat else 'INSPECT_CALL_OR_GLOBAL_PREFERENCE_WITHOUT_ADOPTION'
c.save('RESULT.json',dict(status='FIT_DIAGNOSTIC_COMPLETE',rows=n,symbols=symbols,FIT_docs=c.FIT,fit_updates=0,DIAG_scored=False,active_GEN_target_rows=active,noncopy_generated_rows=int(d['noncopy'].sum()),max_row_gradient_sum=maxsum,metrics=metrics,matched_joint_positive=matched_positive,reversal_summary={k:v for k,v in rev.items() if k not in ('calls','query_groups','scope')},noncopy_role_reversal_summary={k:v for k,v in noncopy_rev.items() if k not in ('calls','query_groups','scope')},operator_reversal_summary={k:v for k,v in op_rev.items() if k not in ('calls','query_groups','scope')},noncopy_operator_reversal_summary={k:v for k,v in op_noncopy_rev.items() if k not in ('calls','query_groups','scope')},next_action=next_action,source_model_sha256=c.sha(c.B102/'MODEL.json'),main_internal_seconds=c.time.perf_counter()-start,scope='FIT in-sample reference-matched read and gradient support; no natural heldout gain, ownership, global optimality or Transformer claim'))
print(c.json.dumps(dict(status='FIT_DIAGNOSTIC_COMPLETE',matched_JOINT_gain=metrics['JOINT']['gain_FIXED_bits'],all_role_same_pairmask_groups=rev['same_pairmask_groups'],noncopy_operator_same_pairmask_groups=op_noncopy_rev['same_pairmask_groups'],next_action=next_action),ensure_ascii=False))
