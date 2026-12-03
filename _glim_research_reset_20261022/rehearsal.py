"""Integrated synthetic rehearsal, not a natural-language quality trial."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from typed_edges import Features,compile_document,objective,read,EPS
from math_kernel import independent

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def run():
    begin=time.perf_counter();cpu=time.process_time()
    out=HERE/'rehearsal_output_v2';out.mkdir(exist_ok=False)
    book_path=ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json'
    book=json.loads(book_path.read_text(encoding='utf-8'))
    # Hand-written sequences deliberately include shared hubs, unseen contexts,
    # non-Hangul, spaces and EOS. This is not a corpus or evidence of transfer.
    text='가나 다나 가라 다마 가나 다나 가라 다마! 가나 다나 가라 다마?'
    p0=np.full(len(text)+1,1/1112065.)
    results={};rng=np.random.default_rng(20261022)
    for kind in ('NATIVE','SHUFFLE','FREE','NO_BIT'):
        feature=Features(book,kind);d=compile_document(text,feature)
        init=rng.normal(0,.03,feature.width+1);init[-1]=-2.
        variants=('FBF','DIRECT','CACHE','UNTYPED','RANDOM') if kind=='NATIVE' else ('FBF',)
        for variant in variants:
            mechanism=variant if variant in ('DIRECT','CACHE') else 'FBF'
            from scipy.special import expit
            random_theta=np.random.default_rng(1701).normal(0,.1,feature.width)
            fixed=.5 if variant=='UNTYPED' else EPS+(1-2*EPS)*expit(d['F']@random_theta) if variant=='RANDOM' else None
            def fun(x):
                value,gradient,_=objective(x,d,p0,mechanism,fixed)
                return value,gradient
            before,g=fun(init)
            coords=range(len(init)) if kind!='FREE' else np.unique(np.r_[d['F'].indices,len(init)-1])
            maxerr=0.
            for j in coords:
                delta=np.zeros_like(init);delta[j]=1e-5
                num=(fun(init+delta)[0]-fun(init-delta)[0])/2e-5
                maxerr=max(maxerr,abs(num-g[j]))
            assert maxerr<1e-7,(kind,variant,maxerr)
            fit=minimize(fun,init,jac=True,method='L-BFGS-B',options={'maxiter':12,'maxls':20})
            assert np.isfinite(fit.fun) and fit.fun<=before+1e-10
            model=out/f'{kind}_{variant}.npz'
            np.savez(model,parameters=fit.x,fixed=np.array([]) if fixed is None else np.asarray(fixed))
            with np.load(model,allow_pickle=False) as archive:
                loaded=archive['parameters'];fixed_saved=archive['fixed']
            fixed=None if fixed_saved.size==0 else fixed_saved
            value,_,pred=objective(loaded,d,p0,mechanism,fixed,True)
            assert abs(value-fit.fun)<1e-12
            # Independent dense path enumeration after fitting for FBF arms.
            maxprob=0.
            if mechanism=='FBF':
                from scipy.special import expit
                rho=EPS+(1-2*EPS)*expit(d['F']@loaded[:-1])
                if fixed is not None:rho=np.broadcast_to(fixed,rho.shape)
                matrix=np.full((d['nu'],d['nv']),.5)
                matrix[d['u'],d['v']]=rho
                counts=np.zeros_like(matrix);lam=float(expit(loaded[-1]))
                for t,(u,y,e) in enumerate(zip(d['query'],d['targets'],d['writes'])):
                    q=independent(counts,matrix,u) if counts.sum() else None
                    expected=p0[t] if q is None else (1-lam)*p0[t]+lam*q[y]
                    maxprob=max(maxprob,abs(expected-pred[t]));counts[d['u'][e],d['v'][e]]+=1
                assert maxprob<1e-12
            else:
                # Separate Python row-count reference for direct/cache paths.
                rho=EPS+(1-2*EPS)*expit(d['F']@loaded[:-1]);counts={}
                lam=float(expit(loaded[-1]))
                for t,(u,y,e) in enumerate(zip(d['query'],d['targets'],d['writes'])):
                    if not counts:expected=p0[t]
                    else:
                        rows=[(edge,n) for edge,n in counts.items() if d['u'][edge]==u]
                        if not rows:rows=list(counts.items())
                        weights=[(edge,n*(1-rho[edge]) if mechanism=='DIRECT' else n) for edge,n in rows]
                        q=sum(w for edge,w in weights if d['v'][edge]==y)/sum(w for _,w in weights)
                        expected=(1-lam)*p0[t]+lam*q
                    maxprob=max(maxprob,abs(expected-pred[t]));counts[e]=counts.get(e,0)+1
                assert maxprob<1e-12
            # Codec identity is checked using nonzero fitted parameters.
            for codec in ('PACKED','INTEGER'):
                alt=compile_document(text,Features(book,kind,codec))
                val,ga,pa=objective(loaded,alt,p0,mechanism,fixed,True)
                _,gg,_=objective(loaded,d,p0,mechanism,fixed)
                assert abs(val-value)<1e-12 and np.max(np.abs(ga-gg))<1e-12
                assert np.max(np.abs(np.asarray(pa)-pred))<1e-12
            results[f'{kind}_{variant}']={'gradient_max_error':maxerr,'gradient_coordinates':len(list(coords)),
                'fit_iterations':int(fit.nit),'optimizer_success':bool(fit.success),
                'independent_audit_executed':True,'independent_audit_max_error':maxprob,'serialized_bytes':model.stat().st_size,
                'edges':len(d['u']),'feature_nnz':d['F'].nnz}
    result={'status':'SYNTHETIC_INTEGRATION_PASS','results':results,
            'wall_seconds':time.perf_counter()-begin,'cpu_seconds':time.process_time()-cpu,
            'codec_sha256':hashlib.sha256(book_path.read_bytes()).hexdigest(),
            'natural_documents':0,'real_background_model_tested':False,
            'representative_resource_profile_complete':False}
    (out/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':run()
