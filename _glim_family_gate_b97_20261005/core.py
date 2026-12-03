import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,math,hashlib,time,importlib.util,gc
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent;B96=ROOT/'_glim_role_policy_b96_20261004'
spec=importlib.util.spec_from_file_location('b97_ancestor',B96/'core.py');b=importlib.util.module_from_spec(spec);sys.modules[spec.name]=b;spec.loader.exec_module(b)
FIT=b.FIT;DIAG=b.DIAG;K=b.K
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for name,digest in lock['code'].items():assert sha(H/name)==digest,name
    for e in load(B96/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    b.verify();assert all(t['num_threads']==1 for t in threadpool_info())
def bank():
    with np.load(B96/'BANK.npz') as z:return {name:z[name] for name in z.files}
def spec_for(kind):
    size=9 if kind=='COPY_ONLY' else K;gates=1 if kind=='COPY_ONLY' else 2;F=None;fixed=np.zeros(size)
    if kind in ('GATE_SHARED','GATE_FIXED','COPY_ONLY'):
        F,_=b.design({'GATE_SHARED':'SHARED','GATE_FIXED':'FIXED','COPY_ONLY':'COPY_ONLY'}[kind])
    elif kind=='GATE_FROZEN_B96':
        old=next(m for m in load(B96/'MODEL.json') if m['kind']=='SHARED');fixed[1:9]=np.log(old['pi'][1:9]);fixed[9:]=np.log(old['pi'][9:])
    else:assert kind=='GATE_ONLY'
    return dict(kind=kind,size=size,gates=gates,F=F,fixed=fixed,dim=gates+(F.shape[1] if F is not None else 0))
def probabilities(x,spec):
    ng=spec['gates'];base=np.array([0.,math.log(.25/1.25)]) if ng==1 else np.array([0.,math.log(.25),math.log(.25)])
    gate_logit=base.copy();gate_logit[1:]+=x[:ng];gate=np.exp(gate_logit-logsumexp(gate_logit))
    score=spec['fixed'].copy();shift=np.zeros(spec['size'])
    if spec['F'] is not None:shift=np.asarray(spec['F']@x[ng:]);score+=shift
    pi=np.zeros(spec['size']);pi[0]=gate[0];rho=[];center=np.zeros(spec['size'])
    for family,sl in enumerate([slice(1,9)]+([slice(9,None)] if ng==2 else []),1):
        conditional=np.exp(score[sl]-logsumexp(score[sl]));rho.append(conditional);pi[sl]=gate[family]*conditional
        center[sl]=shift[sl]-shift[sl].mean()
    return pi,gate,rho,center
def objective(x,spec,data,details=False):
    pi,gate,rho,center=probabilities(x,spec);fallback=1-data['valid']@pi;match=np.asarray(data['hit']@pi).ravel()
    assert np.all(fallback>0) and np.all(match>=0)
    with np.errstate(divide='ignore'):lp=np.logaddexp(data['base']+np.log(fallback),data['bd']+np.log(match))
    ratioR=np.exp(data['base']-lp);ratioD=np.zeros(len(lp));has=np.asarray(data['hit'].sum(axis=1)).ravel()>0
    ratioD[has]=np.exp(data['bd'][has]-lp[has])
    posterior=pi*(ratioR.sum()-data['valid'].T@ratioR+np.asarray(data['hit'].T@ratioD).ravel())
    ng=spec['gates'];g_internal=np.zeros(spec['size']);g_gate=[]
    for family,sl in enumerate([slice(1,9)]+([slice(9,None)] if ng==2 else []),1):
        amount=posterior[sl].sum();g_gate.append(len(lp)*gate[family]-amount+x[family-1])
        g_internal[sl]=rho[family-1]*amount-posterior[sl]+center[sl]
    gradient=np.array(g_gate)
    if spec['F'] is not None:gradient=np.concatenate((gradient,np.asarray(spec['F'].T@g_internal).ravel()))
    penalty=.5*(np.dot(x[:ng],x[:ng])+np.dot(center,center));loss=float(-(lp-data['base']).sum()+penalty)
    if details:return loss,gradient,lp,pi,gate,posterior
    return loss,gradient
def logprobs(pi,data):
    fallback=1-data['valid']@pi;match=np.asarray(data['hit']@pi).ravel()
    with np.errstate(divide='ignore'):return np.logaddexp(data['base']+np.log(fallback),data['bd']+np.log(match))
def equivalence(bank):
    old=next(m for m in load(B96/'MODEL.json') if m['kind']=='SHARED');pi=np.array(old['pi']);spec=spec_for('GATE_SHARED')
    family=np.array([pi[0],pi[1:9].sum(),pi[9:].sum()]);eta=np.log(family[1:]/family[0])-math.log(.25)
    x=np.concatenate((eta,np.array(old['delta'])));newpi,_,_,_=probabilities(x,spec)
    data=b.dataset(bank,np.ones(len(bank['base']),dtype=bool),K)
    error_pi=float(np.max(abs(pi-newpi)));error_lp=float(np.max(abs(logprobs(pi,data)-logprobs(newpi,data))))
    assert error_pi<1e-13 and error_lp<1e-10
    save('EQUIVALENCE.json',dict(status='PASS',all_rows=len(bank['base']),max_pi_error=error_pi,max_logprob_error=error_lp,
                                 scope='Same probability representation; prior/objective intentionally different'))
    del data;gc.collect()
def fit(kind,bank):
    spec=spec_for(kind);data=b.dataset(bank,np.isin(bank['doc'],FIT),spec['size']);iteration=0
    def callback(x):
        nonlocal iteration;iteration+=1;loss,g=objective(x,spec,data)
        save('FIT_PROGRESS_'+kind+'.json',dict(iteration=iteration,loss=loss,max_abs_gradient=float(np.max(abs(g))),parameters=x.tolist()))
    result=minimize(lambda x:objective(x,spec,data),np.zeros(spec['dim']),jac=True,method='L-BFGS-B',callback=callback,
                    options=dict(maxiter=80,maxfun=250,maxls=30,gtol=.0005,ftol=1e-12))
    loss,g,lp,pi,gate,_=objective(result.x,spec,data,True);maxg=float(np.max(abs(g)))
    model=dict(kind=kind,parameters=result.x.tolist(),dimensions=spec['dim'],pi=pi.tolist(),gate=gate.tolist(),max_abs_gradient=maxg,
               certified=maxg<=.001,optimizer_success=bool(result.success),message=str(result.message),iterations=int(result.nit),calls=int(result.nfev),
               objective=loss,FIT_gain_R_bits=float((lp-data['base']).sum()/math.log(2)),
               FIT_mean_valid_GEN_mass=float((data['valid'][:,9:]@pi[9:]).mean()) if spec['size']>9 else 0.,
               FIT_mean_valid_COPY_mass=float((data['valid'][:,1:9]@pi[1:9]).mean()))
    save('FIT_'+kind+'.json',model);return model
def bootstrap(diff,docs):
    perdoc=np.array([diff[docs==doc].sum() for doc in DIAG]);rng=np.random.default_rng(9701)
    totals=perdoc[rng.integers(0,13,size=(1000,13))].sum(axis=1)
    return np.quantile(totals,[.025,.975]).tolist()
def report(models,bank):
    mask=np.isin(bank['doc'],DIAG);base=bank['base'][mask];symbols=int(bank['symbols'][mask].sum());docs=bank['doc'][mask];pred={'R':base};metrics={}
    for m in models:
        spec=spec_for(m['kind']);data=b.dataset(bank,mask,spec['size']);lp=objective(np.array(m['parameters']),spec,data,True)[2];pred[m['kind']]=lp
        pi=np.array(m['pi']);metrics[m['kind']]=dict(BPC=float(-lp.sum()/math.log(2)/symbols),gain_R_bits=float((lp-base).sum()/math.log(2)),
                                                  mean_valid_GEN_mass=float((data['valid'][:,9:]@pi[9:]).mean()) if spec['size']>9 else 0.,
                                                  mean_valid_COPY_mass=float((data['valid'][:,1:9]@pi[1:9]).mean()))
    metrics['R']=dict(BPC=float(-base.sum()/math.log(2)/symbols),gain_R_bits=0.)
    with np.load(B96/'DIAG_PREDICTIONS.npz') as z:old={name:z[name] for name in z.files}
    for name in ('SHARED','COPY_ONLY'):pred['B96_'+name]=old[name]
    contrasts={name:dict(gain_bits=float((pred['GATE_SHARED']-lp).sum()/math.log(2)),document_CI=bootstrap((pred['GATE_SHARED']-lp)/math.log(2),docs)) for name,lp in pred.items() if name!='GATE_SHARED'}
    primary=('R','COPY_ONLY','GATE_ONLY','GATE_FIXED','GATE_FROZEN_B96');quality=all(contrasts[k]['gain_bits']>=1 and contrasts[k]['document_CI'][0]>0 for k in primary)
    generated=bank['noncopy'][mask];sample=generated.sum()>=20 and len(set(map(int,docs[generated])))>=5
    strata={}
    for name,take in [('generated_noncopy',generated),('outside_generated_noncopy',~generated),('FIT_unregistered_word',bank['unseen'][mask])]:
        strata[name]=dict(events=int(take.sum()),shared_gain_COPY_bits=float(((pred['GATE_SHARED']-pred['COPY_ONLY'])[take]).sum()/math.log(2)),
                          shared_gain_gate_only_bits=float(((pred['GATE_SHARED']-pred['GATE_ONLY'])[take]).sum()/math.log(2)))
    np.savez(H/'DIAG_PREDICTIONS.npz',**pred)
    return dict(status='INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_GAIN' if quality else 'NO_GAIN_IN_SEPARATED_FAMILY_ROLE_SCOPE',
                rows=int(mask.sum()),symbols=symbols,metrics=metrics,shared_contrasts=contrasts,primary_contrasts=list(primary),
                sample_gate=bool(sample),quality_gate=bool(quality),noncopy_generated_events=int(generated.sum()),
                noncopy_generated_documents=len(set(map(int,docs[generated]))),strata=strata,
                EVAL_content_read=False,stage2_checklist_percent=83,goal_percent=0,
                scope='Repeated exposed TRAIN-internal development DIAG; prior change plus global family/role preference; no independent quality or ownership claim')
