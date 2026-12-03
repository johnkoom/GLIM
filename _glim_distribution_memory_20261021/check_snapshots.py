import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,json,time,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.append(str(ROOT/'_glim_bound_transform_20261021'))
from pipeline import learn_prior
from snapshots import SnapshotEngine,FrozenBelief

def main():
    started=time.perf_counter();cpu=time.process_time()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    training=[{'pageid':i,'text':text} for i,text in enumerate(('가수는 가수를. 나도 간다.','다수는 다수를? 너도 간다.','마수는 마수를. 우리도 간다.'))]
    saved,fit=learn_prior(training,book,5)
    text='너라는 너라를.  나도? 간다. 가수는 간다.'
    engine=SnapshotEngine(book,saved);values=engine.codec.encode(text)
    reference=FrozenBelief(book,'GLIM',saved,'EXACT_ACTIVE')
    rows,expected,diagnostic=reference.predict([(91,values)])
    probabilities=[];dense_error=0.;mass_error=0.;query_error=0.;query_mass_error=0.;snapshots=0;full_scalar_checks=0;trace=[]
    for position,y in enumerate(values):
        before=list(engine.memory);anchor=engine.anchor
        snapshot=engine.begin_snapshot()
        assert engine.memory==before
        eligible=position>=2 and not engine.codec.han(values[position-1]) and engine.codec.han(values[position-2])
        assert (snapshot is not None)==eligible
        if snapshot is not None:
            snapshots+=1;assert snapshot.anchor==anchor and snapshot.observed is None
            assert snapshot.array_bytes==12760*8
            dense=snapshot.projections[0];h=engine.base.parent(engine.parent_state,int(engine.legal[0]))[1]
            mass_error=max(mass_error,abs(float(dense.sum())-1))
            if snapshots<=2:
                # Original scalar implementation, no dense helper or grid reuse.
                actual=[];read=engine.read_gate()
                for value in engine.legal:
                    value=int(value);m=engine.base.parent(engine.parent_state,value)
                    routes=[engine.base.route(value,m,s,{}, {'route_lookups':0,'route_cache_hits':0,'route_computations':0}) for s in range(29)]
                    actual.append(read*m[0]+(1-read)*float(engine.state@routes))
                dense_error=max(dense_error,float(np.max(abs(dense.ravel()*h-np.asarray(actual)))))
                full_scalar_checks+=11172
            a=engine.fields(anchor)
            # Independently push every source cell forward, accumulating aliases.
            indices=np.indices((19,21,28)).reshape(3,-1)
            for mask in range(8):
                destination=indices.copy()
                for f in range(3):
                    if mask&(1<<f):destination[f]=a[f]
                packed=destination[0]*588+destination[1]*28+destination[2]
                independent=np.bincount(packed,weights=dense.ravel(),minlength=11172)
                queried=np.array([snapshot.probability(tuple(map(int,z)),a,mask) for z in indices.T])
                query_error=max(query_error,float(np.max(abs(independent-queried))))
                query_mass_error=max(query_mass_error,abs(float(queried.sum())-1))
        q=engine.observe(y);probabilities.append(q)
        if snapshot is not None:
            assert engine.memory[-1] is snapshot and snapshot.observed==y
            assert np.array_equal(snapshot.projections[0],dense)
        trace.append({'position':position,'eligible':eligible,'past_memory_before':len(before),'published_after':len(engine.memory)})
    probability_error=float(np.max(abs(np.array(probabilities)-expected)))
    assert probability_error<1e-12 and dense_error<1e-12 and query_error<1e-12 and mass_error<1e-10 and query_mass_error<1e-10
    assert snapshots>=4 and any(not engine.codec.han(values[r['position']]) for r in trace if r['eligible'])
    result={'status':'PASS_SYNTHETIC_EXACT_FULL_SNAPSHOT_CAUSAL_MEMORY_AND_PUSHFORWARD','events':len(values),'snapshots':snapshots,'full_scalar_probability_checks':full_scalar_checks,'whole_prior_probability_error':probability_error,'full_han_vs_original_scalar_error':dense_error,'snapshot_mass_error':mass_error,'independent_pushforward_error':query_error,'query_mass_error':query_mass_error,'donor_array_bytes':12760*8,'prior_fit':fit,'trace':trace,'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu}
    with (HERE/'CHECK_SNAPSHOTS.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('trace','prior_fit')}))
if __name__=='__main__':main()
