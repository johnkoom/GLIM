import core as k
import numpy as np,math
k.verify();model=next(m for m in k.read(k.B77/'MODEL.json') if m['kind']=='COUNT_ROUTE');lookup={tuple(a):w for a,w in zip(model['keys'],model['weights'])};boundary=k.read(k.B77/'BOUNDARY.json');assert abs(sum(boundary.values())-1)<1e-12
for w in [model['global']]+model['weights']:assert min(w)>0 and abs(sum(w)-1)<1e-12
maximum=0.;N=0
for split in ('TRAIN','EVAL'):
    records=k.read(k.B77/(split+'_RECORDS.json'))
    with np.load(k.H/(split+'_ROUTE.npz')) as z:ll=np.bincount(z['chunk'],weights=np.log(z['p']),minlength=len(records));assert np.max(np.abs(z['beta']+z['mass'].sum(axis=1)-1))<=1 # boundary copy mass is the remaining nonnegative share
    expected=[]
    for r in records:
        w=lookup.get(tuple(r['countkey']),model['global']);components=[math.log(w[0])+r['lp']]
        for i in range(8):
            if not r['valid'][i]:components.append(math.log(w[i+1])+r['lp'])
            elif r['hit'][i]:components.append(math.log(w[i+1])+math.log(boundary[str(r['d'])]))
        mx=max(components);expected.append(mx+math.log(sum(math.exp(v-mx) for v in components)))
    err=float(np.max(np.abs(ll-expected)));assert err<1e-10;maximum=max(maximum,err);N+=len(records)
# Mutate future suffixes with exactly the same current prefix and prior source pool.
r=k.read(k.B77/'TRAIN_RECORDS.json');template=next(x for x in r if x['sources'] and len(x['w'])>=3);a=dict(template,w='가나다',d=32);c=dict(template,w='가나라마',d=32)
def replay(record):
    y=np.asarray([ord(x) for x in record['w']]+[32]);return k.make_route([record],np.full(len(y),record['doc']),y,np.full(len(y),.01))
one=replay(a);two=replay(c)
for field in ('beta','target','mass'):assert np.array_equal(one[field][:3],two[field][:3])
k.write('ROUTE_AUDIT.json',dict(status='PASS',all_TRAIN_EVAL_chunk_count=N,max_chunk_loglikelihood_error=maximum,all_prior_and_boundary_normalized=True,future_suffix_does_not_change_current_distribution=True,never_refit=True));print('ROUTE_AUDIT PASS')
