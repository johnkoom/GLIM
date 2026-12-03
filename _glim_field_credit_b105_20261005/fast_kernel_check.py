import core as c
import fast_kernel as f
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'FAST_KERNEL_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
raw=c.dataset(True);d=c.compile_data(raw);model=c.load(c.H/'MODEL.json')[0];cp=c.load(c.H/'CHECKPOINT.json');saved={'GLOBAL_OPERATOR':c.np.array(model['parameters']),'FIELD_RELATION':c.np.array(cp['parameters'])};cases={};metadata={}
for kind in c.KINDS:
    x=saved.get(kind,.01*c.np.cos(c.np.arange(c.SIZES[kind])+1));nd=f.prepare(d,kind);meta=dict(active_loss_rows=nd['n'],all_prior_rows=nd['full_n'],active_score_nnz=int(nd['V'].nnz),full_score_nnz=int(d['V'].nnz),prepare_seconds=nd['prepare_seconds'],bytes=nd['bytes'],prior_mode=nd['prior_mode']);a=c.objective(x,kind,d,True);b=f.objective(x,kind,nd,True);err=dict(loss=abs(a[0]-b[0]),gradient=float(c.np.max(abs(a[1]-b[1]))),logprob=float(c.np.max(abs(a[2]-b[2]))),penalty=abs(a[3]['penalty']-b[3]['penalty']))
    assert err['loss']<1e-7 and err['gradient']<1e-8 and err['logprob']<1e-10 and err['penalty']<1e-8,kind
    # Common global score shift is a gauge; preserve its variance cancellation.
    offset=x.copy();offset[:37]+=100;shift=f.objective(offset,kind,nd,True);err['large_common_shift_loss']=abs(shift[0]-b[0]);err['large_common_shift_penalty']=abs(shift[3]['penalty']-b[3]['penalty']);assert err['large_common_shift_loss']<1e-7 and err['large_common_shift_penalty']<1e-7
    cases[kind]=err;metadata[kind]=meta;del nd;c.gc.collect()
# Prespecified same saved FIELD state, repeated calls only, no fit or DIAG.
kind='FIELD_RELATION';x=saved[kind];nd=f.prepare(d,kind);old=[];new=[]
for _ in range(3):
    t=c.time.perf_counter();c.objective(x,kind,d);old.append(c.time.perf_counter()-t)
    t=c.time.perf_counter();f.objective(x,kind,nd);new.append(c.time.perf_counter()-t)
r=dict(status='PASS_EXACT_FIT_KERNEL_SCOPE',all_five_representation_cases=cases,compile_metadata=metadata,benchmark=dict(old_seconds=old,new_seconds=new,old_median=float(c.np.median(old)),new_median=float(c.np.median(new)),ratio_new_over_old=float(c.np.median(new)/c.np.median(old)),same_saved_FIELD_state=True),fit_updates=0,DIAG_scored=False,scope='Exact target-known FIT likelihood calculation and all-row prior caching; not target-dependent generation gate, native58 ownership or whole-LM speed. All valid actions kept in active-row denominator, structural zero only.',internal_seconds=c.time.perf_counter()-start)
c.save('FAST_KERNEL_AUDIT.json',r);print(c.json.dumps(dict(status=r['status'],rows=metadata[kind]['active_loss_rows'],full_rows=metadata[kind]['all_prior_rows'],old=r['benchmark']['old_median'],new=r['benchmark']['new_median'],ratio=r['benchmark']['ratio_new_over_old'])))
