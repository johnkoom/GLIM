import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,math,time,hashlib,gc,importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent;B99=ROOT/'_glim_crossfit_role_b99_20261005'
s=importlib.util.spec_from_file_location('b100_ancestor',B99/'core.py');c=importlib.util.module_from_spec(s);sys.modules[s.name]=c;s.loader.exec_module(c)
b=c.b;K=c.K;G=K-9;FIT=c.FIT;DIAG=c.DIAG;OPS=np.repeat(np.arange(37),56)
KINDS=('JOINT','PAIR_ONLY','ADDITIVE','JOINT_SHUFFLE','CONTEXT_GATE_ONLY')
PRIMARY=('PAIR_ONLY','ADDITIVE','JOINT_SHUFFLE','CONTEXT_GATE_ONLY','GLOBAL','FIXED','COPY_ONLY','R','MASS_ONLY')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for n,v in lock['code'].items():assert sha(H/n)==v,n
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for e in load(B99/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    c.verify();assert all(t['num_threads']==1 for t in threadpool_info())
def original():return next(m for m in load(B99/'MODEL.json') if m['kind']=='GATE_SHARED')
OLD=np.array(original()['pi']);COPY=OLD[1:9];CG=float(COPY.sum());GG=float(OLD[9:].sum());NN=float(OLD[0]);RHO=OLD[9:]/GG;LOGRHO=np.log(RHO)
SIZES={'JOINT':4625,'PAIR_ONLY':296,'ADDITIVE':888,'JOINT_SHUFFLE':4625,'CONTEXT_GATE_ONLY':9}
def partitions(u,v,q):
    uv=u==v;uq=u==q;vq=v==q
    return np.where(uv&uq,4,np.where(uv,1,np.where(uq,2,np.where(vq,3,0)))).astype(np.uint8)
def prepare_sources(sources,kind='NATIVE',permutation=None):
    # Only a causal source list is accepted; no target/label is available here.
    out=np.full((len(sources),8,7,3),-1,dtype=np.int64);length=np.zeros((len(sources),8),dtype=np.int16);memo={}
    for i,words in enumerate(sources):
        for j,word in enumerate(words):
            if not 1<=len(word)<=16 or not all('가'<=ch<='힣' for ch in word):continue
            length[i,j]=len(word)
            positions=[0,-1,-2,-3,-4,-2,-3] # slot0 FIRST,1 LAST,2..4 retained-last;5/6 donor start.
            for slot,pos in enumerate(positions):
                if pos>=len(word) or pos < -len(word):continue
                ch=word[pos];idx=ord(ch)-0xac00
                if permutation is not None:idx=int(permutation[idx]);ch=chr(0xac00+idx)
                if kind=='JAMO':values=(idx//588,idx//28%21,idx%28)
                else:
                    if ch not in memo:
                        code=int(b.p.tilt.enc.encode_syllable(ch),2)
                        memo[ch]=tuple(code&(((1<<width)-1)<<shift) for shift,width,_ in b.p.tilt.FIELDS.values())
                    values=memo[ch]
                out[i,j,slot]=values
    return out,length
def relation_arrays(sources,kind='NATIVE',permutation=None):
    field,length=prepare_sources(sources,kind,permutation);n=len(sources);row=np.arange(n)
    result={k:np.full((n,G),255,dtype=np.uint8) for k in ('joint','pair','sc','dc')}
    gate=np.full(n,8,dtype=np.uint8);ok=(length[:,0]>0)&(length[:,1]>0)
    eq=field[:,0,1]==field[:,1,1];gate[ok]=(eq[:,0]+2*eq[:,1]+4*eq[:,2])[ok]
    for i,prog in enumerate(b.PROGRAMS):
        family,source,donor,*args=prog;q=next(j for j in range(8) if j not in (source,donor))
        if family=='FIELD':ap,bp,_=args;ss=0 if ap=='FIRST' else 1;ds=0 if bp=='FIRST' else 1;eligible=(length[:,source]>0)&(length[:,donor]>0)
        else:
            remove,take=args;ss=1+remove;ds=1 if take==1 else take+3
            eligible=(length[:,source]>remove)&(length[:,donor]>=take)
        eligible&=(length[:,q]>0)
        u=field[:,source,ss];v=field[:,donor,ds];query=field[:,q,1]
        cls=partitions(u,v,query);joint=cls[:,0]+5*cls[:,1]+25*cls[:,2]
        for name,left,right in [('pair',u,v),('sc',u,query),('dc',v,query)]:
            eq=left==right;value=eq[:,0]+2*eq[:,1]+4*eq[:,2];result[name][eligible,i]=value[eligible]
        result['joint'][eligible,i]=joint[eligible]
    result['gate']=gate;return result
def build_features(bank):
    records=load(b.B77/'TRAIN_RECORDS.json');assert len(records)==len(bank['base'])
    assert np.array_equal([r['doc'] for r in records],bank['doc']) and np.array_equal([r['pos'] for r in records],bank['pos'])
    sources=[r['sources'] for r in records];del records;gc.collect()
    true=relation_arrays(sources);permutation=np.random.default_rng(10001).permutation(11172)
    shuffled=relation_arrays(sources,permutation=permutation);true['shuffle']=shuffled['joint'];del shuffled;gc.collect()
    np.savez(H/'FEATURES.npz',**true)
    save('FEATURE_METADATA.json',dict(rows=len(sources),actions=G,available_joint_cells=int((true['joint']!=255).sum()),array_bytes=sum(v.nbytes for v in true.values()),target_blind=True,permutation_seed=10001))
    return true
def residual(x,kind,f,start,end):
    op=OPS[None,:]
    if kind in ('JOINT','JOINT_SHUFFLE','PAIR_ONLY'):
        sig=f['shuffle' if kind=='JOINT_SHUFFLE' else 'pair' if kind=='PAIR_ONLY' else 'joint'][start:end];width=8 if kind=='PAIR_ONLY' else 125
        ids=op*width+np.minimum(sig,width-1);score=x[ids];score[sig==255]=0;return score
    assert kind=='ADDITIVE';score=np.zeros((end-start,G))
    for offset,name in enumerate(('pair','sc','dc')):
        sig=f[name][start:end];ids=op*24+8*offset+np.minimum(sig,7);part=x[ids];part[sig==255]=0;score+=part
    return score
def accumulate(g,kind,f,start,end,weight):
    op=OPS[None,:]
    groups=[('shuffle' if kind=='JOINT_SHUFFLE' else 'pair' if kind=='PAIR_ONLY' else 'joint',8 if kind=='PAIR_ONLY' else 125,0)] if kind!='ADDITIVE' else [(name,24,8*i) for i,name in enumerate(('pair','sc','dc'))]
    for name,width,offset in groups:
        sig=f[name][start:end];available=sig!=255;ids=op*width+offset+np.minimum(sig,7 if kind=='ADDITIVE' else width-1)
        g+=np.bincount(ids[available],weights=weight[available],minlength=len(g))
def dataset(bank,features,mask,training):
    return dict(valid=bank['valid'][mask,9:],hit=bank['hit'][mask,9:],base=c.lodo(bank)[mask] if training else bank['base'][mask],bd=bank['bd'][mask],copyvalid=bank['valid'][mask,1:9]@COPY,copyhit=bank['hit'][mask,1:9]@COPY,features={k:v[mask] for k,v in features.items()})
def objective(x,kind,data,details=False,intervention=None):
    n=len(data['base']);g=np.zeros_like(x);loss=0.;logs=[];sumgenvalid=0.;sumgenpost=0.;penalty=0.
    for start in range(0,n,256):
        end=min(n,start+256);V=data['valid'][start:end];HIT=data['hit'][start:end];f=data['features'];cv=data['copyvalid'][start:end];ch=data['copyhit'][start:end]
        if kind=='CONTEXT_GATE_ONLY':
            eta=x[f['gate'][start:end]];frac=expit(math.log(GG/NN)+eta);gg=(1-CG)*frac;nn=1-CG-gg;rho=np.broadcast_to(RHO,V.shape);center=None
        else:
            score=residual(x,kind,f,start,end);center=score-score.mean(axis=1,keepdims=True)
            score+=LOGRHO;score-=score.max(axis=1,keepdims=True);np.exp(score,out=score);score/=score.sum(axis=1,keepdims=True);rho=score;gg=np.full(end-start,GG);nn=np.full(end-start,NN)
        if intervention is not None:
            assert details and kind=='JOINT'
            jv=(rho*V).sum(axis=1);ji=(rho*(~V)).sum(axis=1);ov=V@RHO;oi=(~V)@RHO
            if intervention=='SELECT_ONLY':
                sv=np.divide(ov,jv,out=np.zeros_like(jv),where=jv>0);si=np.divide(oi,ji,out=np.zeros_like(ji),where=ji>0)
                rho=rho*(V*sv[:,None]+(~V)*si[:,None])
            else:
                assert intervention=='MASS_ONLY'
                sv=np.divide(jv,ov,out=np.zeros_like(ov),where=ov>0);si=np.divide(ji,oi,out=np.zeros_like(oi),where=oi>0)
                rho=RHO[None,:]*(V*sv[:,None]+(~V)*si[:,None])
            assert np.max(abs(rho.sum(axis=1)-1))<1e-12
        vg=(rho*V).sum(axis=1);hg=(rho*HIT).sum(axis=1);fallback=nn+CG-cv+gg*(1-vg);match=ch+gg*hg
        assert np.all(fallback>0) and np.all(match>=0)
        base=data['base'][start:end];bd=data['bd'][start:end]
        with np.errstate(divide='ignore'):lp=np.logaddexp(base+np.log(fallback),bd+np.log(match))
        rr=np.exp(base-lp);dd=np.zeros(len(lp));has=match>0;dd[has]=np.exp(bd[has]-lp[has])
        post=rho*((~V)*rr[:,None]+HIT*dd[:,None]);post*=gg[:,None];genpost=post.sum(axis=1)
        loss-=float((lp-base).sum());sumgenvalid+=float((gg*vg).sum());sumgenpost+=float(genpost.sum())
        if kind=='CONTEXT_GATE_ONLY':
            grad=frac*(nn*rr+genpost)-genpost+eta/n
            g+=np.bincount(f['gate'][start:end],weights=grad,minlength=9);penalty+=.5*float(eta@eta)/n
        else:
            grad=rho*genpost[:,None]-post+center/n;accumulate(g,kind,f,start,end,grad);penalty+=.5*float((center*center).sum())/n
        if details:logs.append(lp)
    loss+=penalty
    if details:return loss,g,np.concatenate(logs),dict(mean_valid_GEN_mass=sumgenvalid/n,GEN_posterior_sum=sumgenpost,penalty=penalty)
    return loss,g
def fit(kind,bank,features):
    mask=np.isin(bank['doc'],FIT);data=dataset(bank,features,mask,True);cached=None;iteration=0
    def fun(x):
        nonlocal cached
        if cached is None or not np.array_equal(cached[0],x):cached=(x.copy(),objective(x,kind,data))
        return cached[1]
    def callback(x):
        nonlocal iteration;iteration+=1;loss,g=fun(x);save('FIT_PROGRESS_'+kind+'.json',dict(iteration=iteration,loss=loss,max_abs_gradient=float(np.max(abs(g))),parameters=x.tolist()))
    r=minimize(fun,np.zeros(SIZES[kind]),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=80,maxfun=250,maxls=30,gtol=.0005,ftol=1e-12))
    loss,g,lp,extra=objective(r.x,kind,data,True);maxg=float(np.max(abs(g)))
    m=dict(kind=kind,parameters=r.x.tolist(),dimensions=len(r.x),certified=maxg<=.001,max_abs_gradient=maxg,optimizer_success=bool(r.success),message=str(r.message),iterations=int(r.nit),calls=int(r.nfev),objective=loss,FIT_gain_LODO_R_bits=float((lp-data['base']).sum()/math.log(2)),**extra)
    save('FIT_'+kind+'.json',m);return m
def bootstrap(diff,docs):
    pd=np.array([diff[docs==d].sum() for d in DIAG]);rng=np.random.default_rng(10001);ci=np.quantile(pd[rng.integers(0,len(DIAG),(1000,len(DIAG)))].sum(axis=1),[.025,.975])
    return ci.tolist(),[dict(doc=d,gain_bits=float(v)) for d,v in zip(DIAG,pd)]
def report(models,bank,features):
    mask=np.isin(bank['doc'],DIAG);data=dataset(bank,features,mask,False);pred={'R':data['base']};metrics={};docs=bank['doc'][mask];symbols=int(bank['symbols'][mask].sum())
    for m in models:
        _,_,lp,extra=objective(np.array(m['parameters']),m['kind'],data,True);pred[m['kind']]=lp;metrics[m['kind']]=dict(BPC=float(-lp.sum()/math.log(2)/symbols),**extra)
    joint=next(m for m in models if m['kind']=='JOINT')
    for mode in ('SELECT_ONLY','MASS_ONLY'):
        _,_,lp,extra=objective(np.array(joint['parameters']),'JOINT',data,True,mode);pred[mode]=lp;metrics[mode]=dict(BPC=float(-lp.sum()/math.log(2)/symbols),**extra,derived=True,fit_updates=0)
    with np.load(B99/'DIAG_PREDICTIONS.npz') as z:
        for new,old in [('GLOBAL','GATE_SHARED'),('FIXED','GATE_FIXED'),('COPY_ONLY','COPY_ONLY'),('UNIFORM_GEN','UNIFORM_GEN_INTERVENTION')]:pred[new]=z[old]
    for name,lp in pred.items():metrics.setdefault(name,dict(BPC=float(-lp.sum()/math.log(2)/symbols)))
    contrasts={}
    for name,lp in pred.items():
        if name=='JOINT':continue
        diff=(pred['JOINT']-lp)/math.log(2);ci,pd=bootstrap(diff,docs);contrasts[name]=dict(gain_bits=float(diff.sum()),document_CI=ci,per_document=pd)
    generated=bank['noncopy'][mask];sample=int(generated.sum())>=20 and len(set(map(int,docs[generated])))>=5
    sel_diff=(pred['SELECT_ONLY']-pred['GLOBAL'])/math.log(2);sel_ci,sel_pd=bootstrap(sel_diff,docs)
    selector=dict(gain_GLOBAL_bits=float(sel_diff.sum()),document_CI=sel_ci,per_document=sel_pd,generated_noncopy_gain_bits=float(sel_diff[generated].sum()))
    selection_gate=selector['gain_GLOBAL_bits']>=1 and sel_ci[0]>0 and selector['generated_noncopy_gain_bits']>=1 and float(((pred['JOINT']-pred['MASS_ONLY'])/math.log(2))[generated].sum())>=1
    quality=all(contrasts[k]['gain_bits']>=1 and contrasts[k]['document_CI'][0]>0 for k in PRIMARY) and selection_gate
    copied=bank['hit'][mask,9:].any(axis=1)&bank['hit'][mask,1:9].any(axis=1)
    strata={name:dict(rows=int(take.sum()),gains={k:float(((pred['JOINT']-pred[k])/math.log(2))[take].sum()) for k in PRIMARY}) for name,take in [('generated_noncopy',generated),('GEN_target_also_COPY',copied),('outside_generated_noncopy',~generated),('FIT_unregistered_word',bank['unseen'][mask])]}
    np.savez(H/'DIAG_PREDICTIONS.npz',**pred)
    return dict(status='INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_CANDIDATE_CONTEXT_GAIN' if quality else 'NO_GAIN_IN_CANDIDATE_CONTEXT_SCOPE',quality_gate=bool(quality),selection_gate=bool(selection_gate),SELECT_ONLY_contrast=selector,sample_gate=bool(sample),rows=int(mask.sum()),symbols=symbols,noncopy_generated_events=int(generated.sum()),noncopy_generated_documents=len(set(map(int,docs[generated]))),metrics=metrics,joint_contrasts=contrasts,primary_contrasts=list(PRIMARY),strata=strata,EVAL_content_read=False,stage2_percent=83,goal_percent=0,scope='candidate-conditioned relational GEN only; exposed developer DIAG, no strict full-model OOF, canonical ownership, total-cost or Transformer claim')
