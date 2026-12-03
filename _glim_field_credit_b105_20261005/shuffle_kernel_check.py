import core as c
import fast_kernel as f
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'SHUFFLE_KERNEL_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
raw=c.dataset(True);d=c.compile_data(raw,True);kind='FIELD_SHUFFLE';x=.01*c.np.cos(c.np.arange(c.SIZES[kind])+1);nd=f.prepare(d,kind)
a=c.objective(x,kind,d,True);b=f.objective(x,kind,nd,True)
errors=dict(loss=abs(a[0]-b[0]),gradient=float(c.np.max(abs(a[1]-b[1]))),logprob=float(c.np.max(abs(a[2]-b[2]))),penalty=abs(a[3]['penalty']-b[3]['penalty']))
assert errors['loss']<1e-7 and errors['gradient']<1e-8 and errors['logprob']<1e-10 and errors['penalty']<1e-8
changed=int(c.np.count_nonzero(raw['features']['joint']!=raw['features']['shuffle']));assert changed>0
shift=x.copy();shift[:37]+=100;s=f.objective(shift,kind,nd,True);errors['common_shift_loss']=abs(s[0]-b[0]);assert errors['common_shift_loss']<1e-7
c.save('SHUFFLE_KERNEL_AUDIT.json',dict(status='PASS_EXACT_SHUFFLED_FIT_KERNEL_SCOPE',errors=errors,changed_feature_cells=changed,rows=d['n'],active_rows=nd['n'],prior_rows=nd['full_n'],compile_seconds=d['compile_seconds'],compile_bytes=d['bytes'],prepare_seconds=nd['prepare_seconds'],prepare_bytes=nd['bytes'],fit_updates=0,DIAG_scored=False,scope='Actual SHUFFLE FIT compilation compared to unchanged grouped objective at fixed cosine probe; not independent full candidate replay or learned shuffled-model certification',internal_seconds=c.time.perf_counter()-start))
print('PASS actual SHUFFLE compile exact objective')
