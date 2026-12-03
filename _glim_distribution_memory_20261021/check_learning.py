import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,time,json,math,copy
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.append(str(ROOT/'_glim_bound_transform_20261021'))
from pipeline import learn_prior
from snapshots import SnapshotEngine
from records import document
from learning import PairFeatures,prepare,parameters,objective,predictions

def main():
    started=time.perf_counter();cpu=time.process_time()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    train=[{'pageid':i,'text':s} for i,s in enumerate(('가수는 가수를. 나도 간다.','다수는 다수를? 너도 간다.','마수는 마수를. 우리도 간다.'))]
    saved,fit=learn_prior(train,book,5);engine=SnapshotEngine(book,saved)
    values=engine.codec.encode('너라는 너라를.  나도? 간다. 가수는 간다.')
    records,constant,base,diagnostic=document(engine,values)
    assert len(records)>2 and any(r['donors'][0]['full']==[r['p0']]*8 for r in records)
    gradient_checks=[];bits_error=0.
    for kind in ('NATIVE','SHUFFLE','FREE','NO_BIT'):
        features=PairFeatures(book,kind);data=prepare(records,features,'full',len(values),constant)
        theta=np.random.default_rng(91).normal(0,.02,parameters(data));theta[-1]=-2.
        loss,gradient=objective(theta,data,.00001)
        if kind=='FREE':
            coordinates={*range(8),len(theta)-2,len(theta)-1}
            coordinates.update(8+8*int(f)+m for f in set(data['F'].indices) for m in range(8))
            coordinates.update(int(i) for i in np.random.default_rng(33).integers(0,len(theta),10))
            coordinates=sorted(coordinates)
        else:coordinates=range(len(theta))
        error=0.
        for i in coordinates:
            plus=theta.copy();minus=theta.copy();plus[i]+=1e-5;minus[i]-=1e-5
            numeric=(objective(plus,data,.00001)[0]-objective(minus,data,.00001)[0])/2e-5
            error=max(error,abs(numeric-gradient[i]))
        assert error<1e-7
        q=predictions(theta,data);unpenalized=(constant-float(np.log2(q).sum()))/len(values)
        bits_error=max(bits_error,abs(objective(theta,data,0.)[0]-unpenalized))
        changed=copy.deepcopy(records)
        for r in changed:
            r['p0']=.17
            for donor in r['donors']:donor['full']=[.03]*8
        other=prepare(changed,features,'full',len(values),constant)
        assert (data['F']!=other['F']).nnz==0 and np.array_equal(data['pair_index'],other['pair_index'])
        # Each duplicate pair shares its score computation; accumulation gradients must agree.
        gradient_checks.append({'kind':kind,'parameters':len(theta),'coordinates_checked':len(coordinates),'max_error':error,'unique_pairs':data['F'].shape[0],'source_rows':len(data['pair_index']),'feature_nnz':data['F'].nnz})
    mechanisms={}
    for mechanism in ('full','current','identity','point_with_predictive_fallback'):
        data=prepare(records,PairFeatures(book,'NATIVE'),mechanism,len(values),constant)
        theta=np.zeros(parameters(data));theta[-1]=-2.
        q=predictions(theta,data);loss,g=objective(theta,data)
        assert np.isfinite(g).all() and np.isfinite(loss)
        for i,record in enumerate(records):
            if record['donors'][0]['full']==[record['p0']]*8:assert abs(q[i]-record['p0'])<1e-15
        mechanisms[mechanism]={'loss':loss,'events':len(values),'groups':len(records)}
    result={'status':'PASS_SYNTHETIC_CAUSAL_RECORDS_SHARED_PAIR_GRADIENT_AND_CONTROL_PIPELINE','gradient_checks':gradient_checks,'whole_loss_error':bits_error,'mechanisms':mechanisms,'diagnostic':diagnostic,'scope':'synthetic only; not a natural language gain','wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu}
    with (HERE/'CHECK_LEARNING.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
