import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,math,time,hashlib,gc,importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent;B100=ROOT/'_glim_joint_context_b100_20261005'
s=importlib.util.spec_from_file_location('b103_dense',B100/'core.py');a=importlib.util.module_from_spec(s);sys.modules[s.name]=a;s.loader.exec_module(a)
s=importlib.util.spec_from_file_location('b103_group',B100/'compiled_v2.py');kernel=importlib.util.module_from_spec(s);s.loader.exec_module(kernel)
KINDS=a.KINDS;FIT=a.FIT;DIAG=a.DIAG;PRIMARY=a.PRIMARY;SIZES=a.SIZES
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for n,v in lock['code'].items():assert sha(H/n)==v,n
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for e in load(B100/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    for e in load(ROOT/'_glim_grouped_learning_b101_20261005'/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    for e in load(ROOT/'_glim_joint_completion_b102_20261005'/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    a.verify();assert all(t['num_threads']==1 for t in threadpool_info())
def masks():
    classes=np.array([[p%5,p//5%5,p//25] for p in range(125)])
    return np.array([((classes==v)|(classes==4))@np.array([1,2,4]) for v in (1,2,3)],dtype=np.int16)
MASKS=masks()
def projection(kind):
    if kind in ('JOINT','JOINT_SHUFFLE'):return None
    assert kind in ('PAIR_ONLY','ADDITIVE');rr=[];cc=[]
    for op in range(37):
        for state in range(125):
            for channel in range(1 if kind=='PAIR_ONLY' else 3):
                rr.append(op*125+state);cc.append(op*(8 if kind=='PAIR_ONLY' else 24)+8*channel+int(MASKS[channel,state]))
    return csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(4625,SIZES[kind]))
MAPS={k:projection(k) for k in KINDS if k!='CONTEXT_GATE_ONLY'}
def tau(x,kind):return x if MAPS[kind] is None else np.asarray(MAPS[kind]@x).ravel()
def raw_data(bank,features,mask,training,shuffle=False):
    return dict(valid=bank['valid'][mask,9:],hit=bank['hit'][mask,9:],base=a.c.lodo(bank)[mask] if training else bank['base'][mask],bd=bank['bd'][mask],copyvalid=bank['valid'][mask,1:9]@a.COPY,copyhit=bank['hit'][mask,1:9]@a.COPY,features={'joint':features['shuffle' if shuffle else 'joint'][mask],'gate':features['gate'][mask]})
def compile_data(raw):
    start=time.perf_counter();d=kernel.compile(raw,a.RHO);d['IZ']=d['Z']-d['V'];d['gate']=raw['features']['gate']
    d['oldpv']=np.asarray(d['V'].sum(axis=1)).ravel()+d['zero'][:,1];d['oldph']=np.asarray(d['H'].sum(axis=1)).ravel()+d['zero'][:,2]
    d['compile_seconds']=time.perf_counter()-start
    return d
def footprint(d):return sum(v.data.nbytes+v.indices.nbytes+v.indptr.nbytes for v in (d['Z'],d['V'],d['H'],d['C'],d['IZ']))+sum(v.nbytes for v in d.values() if isinstance(v,np.ndarray))
def lp_from_mass(d,pv,ph,gg,nn):
    fallback=nn+a.CG-d['copyvalid']+gg*(1-pv);match=d['copyhit']+gg*ph
    assert np.all(fallback>0) and np.all(match>=0)
    with np.errstate(divide='ignore'):lp=np.logaddexp(d['base']+np.log(fallback),d['bd']+np.log(match))
    rr=np.exp(d['base']-lp);dd=np.zeros(len(lp));has=match>0;dd[has]=np.exp(d['bd'][has]-lp[has]);pg=gg*(rr*(1-pv)+dd*ph)
    return lp,rr,dd,pg
def objective(x,kind,d,details=False):
    n=d['n']
    if kind=='CONTEXT_GATE_ONLY':
        eta=x[d['gate']];frac=expit(math.log(a.GG/a.NN)+eta);gg=(1-a.CG)*frac;nn=1-a.CG-gg;pv=d['oldpv'];ph=d['oldph'];lp,rr,dd,pg=lp_from_mass(d,pv,ph,gg,nn)
        penalty=.5*float(eta@eta)/n;gradient=np.bincount(d['gate'],weights=frac*(nn*rr+pg)-pg+eta/n,minlength=9)
    else:
        t=tau(x,kind);top=max(0.,float(np.max(t)));w=np.exp(t-top);fixed=math.exp(-top)
        Z=d['Z']@w+d['zero'][:,0]*fixed;V=d['V']@w+d['zero'][:,1]*fixed;hit=d['H']@w+d['zero'][:,2]*fixed
        assert np.all(Z>0);pv=V/Z;ph=hit/Z;gg=a.GG;lp,rr,dd,pg=lp_from_mass(d,pv,ph,gg,a.NN)
        gt=w*(np.asarray(d['Z'].T@(pg/Z)).ravel()-np.asarray(d['IZ'].T@(gg*rr/Z)).ravel()-np.asarray(d['H'].T@(gg*dd/Z)).ravel())
        total=d['C']@t;penalty=.5*float(d['count']@(t*t)-total@total/d['G'])/n
        gt+=(d['count']*t-np.asarray(d['C'].T@total).ravel()/d['G'])/n
        gradient=gt if MAPS[kind] is None else np.asarray(MAPS[kind].T@gt).ravel()
    loss=float(-(lp-d['base']).sum()+penalty)
    if details:return loss,gradient,lp,dict(penalty=penalty,mean_valid_GEN_mass=float(np.mean(gg*pv)),GEN_posterior_sum=float(pg.sum()))
    return loss,gradient
def intervention(x,d,mode):
    t=tau(x,'JOINT');top=max(0.,float(np.max(t)));w=np.exp(t-top);fixed=math.exp(-top);Z=d['Z']@w+d['zero'][:,0]*fixed
    pv=(d['V']@w+d['zero'][:,1]*fixed)/Z;ph=(d['H']@w+d['zero'][:,2]*fixed)/Z
    if mode=='SELECT_ONLY':ph*=np.divide(d['oldpv'],pv,out=np.zeros_like(pv),where=pv>0);pv=d['oldpv']
    else:
        assert mode=='MASS_ONLY';ph=d['oldph']*np.divide(pv,d['oldpv'],out=np.zeros_like(pv),where=d['oldpv']>0)
    lp,_,_,pg=lp_from_mass(d,pv,ph,a.GG,a.NN)
    return lp,dict(mean_valid_GEN_mass=float(np.mean(a.GG*pv)),GEN_posterior_sum=float(pg.sum()),derived=True,fit_updates=0)
def fit(kind,d):
    cached=None;iteration=0;start=time.perf_counter()
    def fun(x):
        nonlocal cached
        if cached is None or not np.array_equal(cached[0],x):cached=(x.copy(),objective(x,kind,d))
        return cached[1]
    def callback(x):
        nonlocal iteration;iteration+=1;loss,g=fun(x);save('FIT_PROGRESS_'+kind+'.json',dict(iteration=iteration,loss=loss,max_abs_gradient=float(np.max(abs(g))),parameters=x.tolist()))
    r=minimize(fun,np.zeros(SIZES[kind]),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=10000,maxfun=30000,maxls=30,gtol=.0005,ftol=1e-12))
    loss,g,lp,extra=objective(r.x,kind,d,True);mg=float(np.max(abs(g)))
    model=dict(kind=kind,parameters=r.x.tolist(),dimensions=len(r.x),certified=mg<=.001,max_abs_gradient=mg,iterations=int(r.nit),calls=int(r.nfev),optimizer_success=bool(r.success),message=str(r.message),objective=loss,FIT_gain_LODO_R_bits=float((lp-d['base']).sum()/math.log(2)),fit_internal_seconds=time.perf_counter()-start,**extra)
    save('FIT_'+kind+'.json',model);return model
def equivalence_before_fit(bank):
    fit=np.flatnonzero(np.isin(bank['doc'],FIT));selected=fit[np.linspace(0,len(fit)-1,16,dtype=int)];mask=np.zeros(len(bank['base']),dtype=bool);mask[selected]=True
    with np.load(B100/'FEATURES.npz') as z:features={k:z[k][mask] for k in z.files}
    small_bank={k:v[mask] for k,v in bank.items()};checks={}
    for kind in KINDS:
        raw=a.b.dataset(small_bank,np.ones(len(selected),dtype=bool),a.K);raw=dict(valid=raw['valid'][:,9:].astype(bool),hit=raw['hit'][:,9:].toarray().astype(bool),base=a.c.lodo(bank)[mask],bd=small_bank['bd'],copyvalid=small_bank['valid'][:,1:9]@a.COPY,copyhit=small_bank['hit'][:,1:9]@a.COPY,features={'joint':features['shuffle' if kind=='JOINT_SHUFFLE' else 'joint'],'gate':features['gate']})
        d=compile_data(raw);dense=dict(raw,features=features)
        errors=[]
        for x in (np.zeros(SIZES[kind]),.05*np.sin(np.arange(SIZES[kind])+1)):
            left=objective(x,kind,d,True);right=a.objective(x,kind,dense,True)
            e=dict(loss=abs(left[0]-right[0]),gradient=float(np.max(abs(left[1]-right[1]))),logprob=float(np.max(abs(left[2]-right[2]))));assert e['loss']<1e-8 and e['gradient']<1e-8 and e['logprob']<1e-10;errors.append(e)
        checks[kind]=errors;del d,raw,dense;gc.collect()
    save('EQUIVALENCE_BEFORE_FIT.json',dict(status='PASS',rows=16,zero_and_fixed_sine_probe=True,checks=checks))
def bootstrap(diff,docs):return a.bootstrap(diff,docs)
def report(pred,extra,bank):
    mask=np.isin(bank['doc'],DIAG);docs=bank['doc'][mask];symbols=int(bank['symbols'][mask].sum());pred['R']=bank['base'][mask]
    with np.load(a.B99/'DIAG_PREDICTIONS.npz') as z:
        for new,old in [('GLOBAL','GATE_SHARED'),('FIXED','GATE_FIXED'),('COPY_ONLY','COPY_ONLY'),('UNIFORM_GEN','UNIFORM_GEN_INTERVENTION')]:pred[new]=z[old]
    metrics={name:dict(BPC=float(-lp.sum()/math.log(2)/symbols),**extra.get(name,{})) for name,lp in pred.items()};contrasts={}
    for name,lp in pred.items():
        if name=='JOINT':continue
        diff=(pred['JOINT']-lp)/math.log(2);ci,pd=bootstrap(diff,docs);contrasts[name]=dict(gain_bits=float(diff.sum()),document_CI=ci,per_document=pd)
    generated=bank['noncopy'][mask];copied=bank['hit'][mask,9:].any(axis=1)&bank['hit'][mask,1:9].any(axis=1);sample=int(generated.sum())>=20 and len(set(map(int,docs[generated])))>=5
    diff=(pred['SELECT_ONLY']-pred['GLOBAL'])/math.log(2);ci,pd=bootstrap(diff,docs);selector=dict(gain_GLOBAL_bits=float(diff.sum()),document_CI=ci,per_document=pd,generated_noncopy_gain_bits=float(diff[generated].sum()))
    selection=selector['gain_GLOBAL_bits']>=1 and ci[0]>0 and selector['generated_noncopy_gain_bits']>=1 and float(((pred['JOINT']-pred['MASS_ONLY'])/math.log(2))[generated].sum())>=1
    quality=selection and all(contrasts[k]['gain_bits']>=1 and contrasts[k]['document_CI'][0]>0 for k in PRIMARY)
    strata={name:dict(rows=int(take.sum()),gains={k:float(((pred['JOINT']-pred[k])/math.log(2))[take].sum()) for k in PRIMARY}) for name,take in [('generated_noncopy',generated),('GEN_target_also_COPY',copied),('outside_generated_noncopy',~generated),('FIT_unregistered_word',bank['unseen'][mask])]}
    np.savez(H/'DIAG_PREDICTIONS.npz',**pred)
    return dict(status='INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_CANDIDATE_CONTEXT_GAIN' if quality else 'NO_GAIN_IN_CANDIDATE_CONTEXT_SCOPE',quality_gate=bool(quality),selection_gate=bool(selection),sample_gate=bool(sample),SELECT_ONLY_contrast=selector,rows=int(mask.sum()),symbols=symbols,noncopy_generated_events=int(generated.sum()),noncopy_generated_documents=len(set(map(int,docs[generated]))),metrics=metrics,joint_contrasts=contrasts,primary_contrasts=list(PRIMARY),strata=strata,EVAL_content_read=False,stage2_percent=83,goal_percent=0,scope='B103 frozen B102 exact grouped relation learner quality; same exposed developer DIAG, no full-model OOF, canonical ownership, whole-LM cost or Transformer claim')
