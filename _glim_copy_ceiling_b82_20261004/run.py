import core as b
import numpy as np
import json
b.verify();result={};arrays={};coverage={}
for split in ['TRAIN','EVAL']:
    records=b.read(b.B77/(split+'_RECORDS.json'));rows=b.c.trace(records);p=b.c.common(records);hit=np.array([r['hit'] for r in records]);time,readers=b.temporal(rows)
    with np.load(b.B77/(split+'_L.npz')) as z:L=z['L']
    with np.load(b.B79/(split+'_MATCHES.npz')) as z:
        for kind in b.KINDS:
            if split=='TRAIN' and kind=='TRUE_SWAP':continue
            M=z[kind];allowed=M.any(axis=1);assert not allowed[:,0].any();ll,root=b.ceiling(p,L,allowed);arrays[split+'__'+kind]=ll;coverage[split+'__'+kind]=allowed
            if kind=='TRUE':result[split+'_TRUE']=b.summary(ll,root,records,allowed,hit,readers,time)
        assert np.array_equal(coverage[split+'__TRUE'],coverage[split+'__SINGLE_FIELD'])
        assert np.array_equal(arrays[split+'__TRUE'],arrays[split+'__SINGLE_FIELD']) and np.array_equal(arrays[split+'__TRUE'],arrays[split+'__JAMO'])
    valid=np.array([r['valid'] for r in records]);ll,root=b.ceiling(p,L,valid);arrays[split+'__FREE_POOL']=ll;arrays[split+'__COUNT_ROUTE']=root;coverage[split+'__FREE_POOL']=valid
    # FREE_POOL is a wider comparison, not a native programme access category.
    result[split+'_FREE_POOL']=b.summary(ll,root,records,valid,hit,np.ones(len(records),bool),valid)
    for kind in b.KINDS:
        if split+'__'+kind not in arrays:continue
        assert np.all(ll>=arrays[split+'__'+kind]-1e-10)
        result[split+'_'+kind+'_upper_gain_bits']=float(((arrays[split+'__'+kind]-root)/np.log(2)).sum())
np.savez_compressed(b.H/'ORACLE_POINT_LIKELIHOODS.npz',**arrays);np.savez_compressed(b.H/'ACCESS.npz',**coverage)
pred_bounds={}
for label,folder in [('B79',b.B79),('B80',b.B80),('B81',b.B81)]:
    with np.load(folder/'PREDICTIONS.npz') as z:
        for k in z.files:
            owner='TRUE' if k in ('GLOBAL_TRUE','TRUE_SHUF_GUARD','GUARD_REMOVED9') else k
            if owner=='COUNT_ROUTE':continue
            assert owner in b.KINDS,k
            bound=arrays['EVAL__'+owner];actual=z[k];assert np.all(actual<=bound+1e-10),(label,k)
            pred_bounds[label+'__'+k]=dict(actual_gain_bits_vs_COUNT=float(((actual-arrays['EVAL__COUNT_ROUTE'])/np.log(2)).sum()),remaining_target_aware_upper_gap_bits=float(((bound-actual)/np.log(2)).sum()))
result.update(status='OUTPUT_SCOPE_CEILING_VERIFIED',current_model_bounds=pred_bounds,scope='target-aware nonnormalized maximum upper bound for B79-81 fixed COUNT BASE/COPY mass wholeword experts on exposed development data; no learned predictor or general GLIM/Transformer limit',stage2_checklist_percent=83,goal_percent=0)
b.save('RESULT.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('current_model_bounds','scope')}))
