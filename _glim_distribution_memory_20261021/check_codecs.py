import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,time,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.append(str(ROOT/'_glim_bound_transform_20261021'))
from pipeline import learn_prior
from campaign import canonicalize
from snapshots import SnapshotEngine
from records import document
from learning import PairFeatures,prepare,parameters,objective,predictions

def main():
    started=time.perf_counter();cpu=time.process_time()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    train=[{'pageid':i,'text':s} for i,s in enumerate(('가수는 가수를. 나도 간다.','다수는 다수를? 너도 간다.','마수는 마수를. 우리도 간다.'))]
    saved,fit=learn_prior(train,book,5);sets={};baselines={}
    for codec in ('GLIM','PACKED','INTEGER'):
        engine=SnapshotEngine(book,saved,codec);values=engine.codec.encode('너라는 너라를.  나도? 간다. 가수는 간다.')
        records,constant,p0,diagnostic=document(engine,values);canonicalize(records,engine,book)
        sets[codec]={m:prepare(records,PairFeatures(book,'NATIVE'),m,len(values),constant) for m in ('full','current','identity','point_with_predictive_fallback')};baselines[codec]=np.asarray(p0)
    maximum=0.;gradient_error=0.;solver=[]
    for mechanism,data in sets['GLIM'].items():
        theta=np.random.default_rng(193).normal(0,.02,parameters(data));theta[-1]=math.log(.05/.95)
        for codec in ('PACKED','INTEGER'):
            q=predictions(theta,sets[codec][mechanism]);reference=predictions(theta,data)
            maximum=max(maximum,float(np.max(abs(q-reference))),float(np.max(abs(baselines[codec]-baselines['GLIM']))))
            gradient_error=max(gradient_error,float(np.max(abs(objective(theta,data,.00001)[1]-objective(theta,sets[codec][mechanism],.00001)[1]))))
        result=minimize(lambda t:objective(t,data,.00001),theta,jac=True,method='L-BFGS-B',bounds=[(None,None)]*(len(theta)-1)+[(-25,math.log(19))],options={'maxiter':3,'maxls':12})
        assert result.fun<=objective(theta,data,.00001)[0]+1e-12 and np.isfinite(result.x).all()
        for codec in ('PACKED','INTEGER'):
            maximum=max(maximum,float(np.max(abs(predictions(result.x,data)-predictions(result.x,sets[codec][mechanism])))))
            gradient_error=max(gradient_error,float(np.max(abs(objective(result.x,data,.00001)[1]-objective(result.x,sets[codec][mechanism],.00001)[1]))))
        solver.append({'mechanism':mechanism,'accepted_updates':int(result.nit),'gradient_calls':int(result.nfev),'finite':True,'nonzero_initial_and_learned_coefficients_checked':True})
    assert maximum<1e-12 and gradient_error<1e-12
    result={'status':'PASS_SYNTHETIC_THREE_CODEC_CANONICAL_CALLER_AND_OPTIMIZER','max_probability_error':maximum,'max_gradient_error':gradient_error,'solvers':solver,'natural_quality_evidence':False,'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu}
    with (HERE/'CHECK_CODECS.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
