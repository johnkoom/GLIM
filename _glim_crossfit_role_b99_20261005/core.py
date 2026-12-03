import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,math,hashlib,time,importlib.util,gc
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent;B97=ROOT/'_glim_family_gate_b97_20261005';B98=ROOT/'_glim_credit_separation_b98_20261005'
s=importlib.util.spec_from_file_location('b99_ancestor',B97/'core.py');a=importlib.util.module_from_spec(s);sys.modules[s.name]=a;s.loader.exec_module(a)
b=a.b;B96=a.B96;FIT=b.FIT;DIAG=b.DIAG;K=b.K
spec_for=a.spec_for;probabilities=a.probabilities;objective=a.objective;logprobs=a.logprobs
KINDS=('GATE_ONLY','GATE_SHARED','GATE_FIXED','COPY_ONLY','GATE_FROZEN_B96')
PRIMARY=('R','COPY_ONLY','GATE_ONLY','GATE_FIXED','GATE_FROZEN_B96','UNIFORM_GEN_INTERVENTION')
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,x):(H/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for n,v in lock['code'].items():assert sha(H/n)==v,n
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for folder in (B97,B98):
        for e in load(folder/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    a.verify();assert all(t['num_threads']==1 for t in threadpool_info())
def bank():return a.bank()
def lodo(bank):
    with np.load(B98/'PARENT_LOGPROBS.npz') as z:lp=z['lodo'];full=z['full']
    assert lp.shape==full.shape==bank['base'].shape
    fit=np.isin(bank['doc'],FIT);assert np.all(np.isfinite(lp[fit])) and np.all(np.isnan(lp[~fit]))
    assert np.all(np.isnan(full[~fit])) and set(map(int,bank['doc']))==set(FIT+DIAG)
    assert np.max(abs(full[fit]-bank['base'][fit]))<1e-10;return lp
def fit_dataset(bank,size):
    mask=np.isin(bank['doc'],FIT);data=b.dataset(bank,mask,size);data['base']=lodo(bank)[mask];return data
def fit(kind,bank):
    spec=spec_for(kind);data=fit_dataset(bank,spec['size']);iteration=0
    def callback(x):
        nonlocal iteration;iteration+=1;loss,g=objective(x,spec,data)
        save('FIT_PROGRESS_'+kind+'.json',dict(iteration=iteration,objective=loss,max_abs_gradient=float(np.max(abs(g))),parameters=x.tolist()))
    result=minimize(lambda x:objective(x,spec,data),np.zeros(spec['dim']),jac=True,method='L-BFGS-B',callback=callback,
                    options=dict(maxiter=80,maxfun=250,maxls=30,gtol=.0005,ftol=1e-12))
    loss,g,lp,pi,gate,post=objective(result.x,spec,data,True);maxg=float(np.max(abs(g)))
    model=dict(kind=kind,parameters=result.x.tolist(),dimensions=spec['dim'],pi=pi.tolist(),gate=gate.tolist(),max_abs_gradient=maxg,certified=maxg<=.001,
               optimizer_success=bool(result.success),message=str(result.message),iterations=int(result.nit),calls=int(result.nfev),objective=loss,
               FIT_gain_LODO_R_bits=float((lp-data['base']).sum()/math.log(2)),FIT_mean_valid_GEN_mass=float((data['valid'][:,9:]@pi[9:]).mean()) if spec['size']>9 else 0.,
               FIT_mean_valid_COPY_mass=float((data['valid'][:,1:9]@pi[1:9]).mean()),GEN_posterior_total=float(post[9:].sum()) if spec['size']>9 else 0.)
    save('FIT_'+kind+'.json',model);return model
def bootstrap(diff,docs):
    perdoc=np.array([diff[docs==d].sum() for d in DIAG]);rng=np.random.default_rng(9901)
    ci=np.quantile(perdoc[rng.integers(0,len(DIAG),size=(1000,len(DIAG)))].sum(axis=1),[.025,.975])
    return ci.tolist(),[{'doc':d,'gain_bits':float(v)} for d,v in zip(DIAG,perdoc)]
def uniform_gen(model):
    pi=np.array(model['pi']);out=pi.copy();out[9:]=pi[9:].sum()/(K-9)
    assert np.array_equal(out[:9],pi[:9]) and abs(out.sum()-1)<1e-13;return out
def responsibility(pi,data,lp):
    vg=data['valid'][:,9:]@pi[9:] if len(pi)>9 else np.zeros(len(lp));vc=data['valid'][:,1:9]@pi[1:9]
    hg=np.asarray(data['hit'][:,9:]@pi[9:]).ravel() if len(pi)>9 else np.zeros(len(lp));hc=np.asarray(data['hit'][:,1:9]@pi[1:9]).ravel()
    rr=np.exp(data['base']-lp);dd=np.zeros(len(lp));has=hg+hc>0;dd[has]=np.exp(data['bd'][has]-lp[has])
    out=dict(GEN_matching=dd*hg,COPY_matching=dd*hc,GEN_invalid=rr*(pi[9:].sum()-vg) if len(pi)>9 else np.zeros(len(lp)),COPY_invalid=rr*(pi[1:9].sum()-vc),NONE=rr*pi[0])
    assert np.max(abs(sum(out.values())-1))<1e-10;return out
def report(models,bank):
    mask=np.isin(bank['doc'],DIAG);base=bank['base'][mask];docs=bank['doc'][mask];symbols=int(bank['symbols'][mask].sum())
    pred={'R':base};metrics={};credit={}
    for model in models:
        pi=np.array(model['pi']);data=b.dataset(bank,mask,len(pi));lp=logprobs(pi,data);pred[model['kind']]=lp
        metrics[model['kind']]=dict(BPC=float(-lp.sum()/math.log(2)/symbols),gain_R_bits=float((lp-base).sum()/math.log(2)),mean_valid_GEN_mass=float((data['valid'][:,9:]@pi[9:]).mean()) if len(pi)>9 else 0.,mean_valid_COPY_mass=float((data['valid'][:,1:9]@pi[1:9]).mean()))
        credit[model['kind']]={k:float(v.sum()) for k,v in responsibility(pi,data,lp).items()};del data;gc.collect()
    shared=next(m for m in models if m['kind']=='GATE_SHARED');pi=uniform_gen(shared);data=b.dataset(bank,mask,K)
    pred['UNIFORM_GEN_INTERVENTION']=logprobs(pi,data);save('UNIFORM_GEN_INTERVENTION.json',dict(pi=pi.tolist(),gate_COPY_fixed=True,fit_updates=0))
    credit['UNIFORM_GEN_INTERVENTION']={k:float(v.sum()) for k,v in responsibility(pi,data,pred['UNIFORM_GEN_INTERVENTION']).items()}
    metrics['UNIFORM_GEN_INTERVENTION']=dict(BPC=float(-pred['UNIFORM_GEN_INTERVENTION'].sum()/math.log(2)/symbols),gain_R_bits=float((pred['UNIFORM_GEN_INTERVENTION']-base).sum()/math.log(2)))
    metrics['R']=dict(BPC=float(-base.sum()/math.log(2)/symbols),gain_R_bits=0.)
    with np.load(B97/'DIAG_PREDICTIONS.npz') as z:
        for kind in KINDS:pred['B97_'+kind]=z[kind]
    contrasts={}
    for name,lp in pred.items():
        if name=='GATE_SHARED':continue
        diff=(pred['GATE_SHARED']-lp)/math.log(2);ci,perdoc=bootstrap(diff,docs)
        contrasts[name]=dict(gain_bits=float(diff.sum()),document_CI=ci,per_document=perdoc)
    generated=bank['noncopy'][mask];sample=int(generated.sum())>=20 and len(set(map(int,docs[generated])))>=5
    quality=all(contrasts[k]['gain_bits']>=1 and contrasts[k]['document_CI'][0]>0 for k in PRIMARY)
    strata={}
    for name,take in [('generated_noncopy',generated),('outside_generated_noncopy',~generated),('FIT_unregistered_word',bank['unseen'][mask])]:
        strata[name]={'rows':int(take.sum()),'gains':{k:float(((pred['GATE_SHARED']-pred[k])/math.log(2))[take].sum()) for k in PRIMARY}}
    np.savez(H/'DIAG_PREDICTIONS.npz',**pred)
    return dict(status='INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_SELECTION_GAIN' if quality else 'NO_GAIN_IN_CROSSFIT_ROLE_SCOPE',quality_gate=bool(quality),sample_gate=bool(sample),rows=int(mask.sum()),symbols=symbols,metrics=metrics,shared_contrasts=contrasts,primary_contrasts=list(PRIMARY),strata=strata,posterior_sums=credit,noncopy_generated_events=int(generated.sum()),noncopy_generated_documents=len(set(map(int,docs[generated]))),EVAL_content_read=False,FIT_parent='other twelve FIT documents per row',DIAG_parent='original FIT thirteen',D='original FIT thirteen',stage2_checklist_percent=83,goal_percent=0,scope='FIT-parent crossfit only; exposed TRAIN-internal DIAG, no strict full-model OOF or independent quality/ownership/total-cost/Transformer claim')
