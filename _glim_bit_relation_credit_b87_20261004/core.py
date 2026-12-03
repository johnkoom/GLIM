import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import json,hashlib,math,importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
H=Path(__file__).resolve().parent;R=H.parent;B85=R/'_glim_conditional_templates_b85_20261004';B86R=R/'_glim_relative_rules_b86r_20261004'
s=importlib.util.spec_from_file_location('b87_offset_basis',R/'_glim_relative_rules_b86_20261004'/'core.py');basis=importlib.util.module_from_spec(s);s.loader.exec_module(basis)
old=basis.old;FAMILIES=('TRUE','SHUFFLE','TOKEN','JAMO');CURRENT_ARM='UNSET'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for e in read(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
    for e in read(B86R/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']

def codebooks():
    true=np.asarray([int(old.enc.encode_syllable(chr(0xac00+i)),2) for i in range(11172)],dtype=np.uint64)
    permutation=np.random.default_rng(8701).permutation(11172)
    j=np.arange(11172);jamo=((j//588)<<10)|(((j//28)%21)<<5)|(j%28)
    return dict(TRUE=true,SHUFFLE=true[permutation],TOKEN=np.arange(11172,dtype=np.uint64),JAMO=jamo.astype(np.uint64))
WIDTH=dict(TRUE=58,SHUFFLE=58,TOKEN=14,JAMO=15)

def input_state(parent,rows,books):
    _,_,_,pri=basis.sources(parent,rows)
    active=[];wordchars=np.zeros((len(rows),2,2),dtype=int)
    for i,r in enumerate(rows):
        a,b=old.args(r);valid=bool(a and b) and all('가'<=x<='힣' for x in a+b);active.append(valid)
        if valid:
            for role,w in enumerate((b,a)):wordchars[i,role]=[ord(w[0])-0xac00,ord(w[-1])-0xac00]
    active=np.asarray(active,bool)
    codes={f:books[f][wordchars] for f in FAMILIES}
    return active,pri,codes

def bits(codes,family,descriptor):
    role,pos,bit=descriptor
    return ((codes[family][:,role,pos]>>np.uint64(bit))&np.uint64(1)).astype(int)
def route(codes,family,descriptor):
    if not descriptor:return np.zeros(len(codes[family]),int),1
    if len(descriptor)==1:return bits(codes,family,descriptor[0]),2
    return 2*bits(codes,family,descriptor[0])+bits(codes,family,descriptor[1]),4

def shortlist(codes,family,role):
    candidates=[];seen=set();N=len(codes[family])
    for pos in range(2):
        for bit in range(WIDTH[family]):
            d=[role,pos,bit];x=bits(codes,family,d).astype(bool);count=int(x.sum());balanced=min(count,N-count)
            if balanced<64:continue
            sig=min(np.packbits(x).tobytes(),np.packbits(~x).tobytes())
            if sig in seen:continue
            seen.add(sig);candidates.append(dict(descriptor=d,minimum_branch=balanced))
    candidates.sort(key=lambda p:(-p['minimum_branch'],p['descriptor']))
    return candidates[:12],len(candidates)

def credit(pri,ca):
    ref=basis.logs(np.zeros((1,pri.shape[1]-1)),np.zeros(len(pri),int),pri,ca)
    resp=np.zeros_like(pri);resp[:,0]=np.exp(ca['lp0']+np.log(pri[:,0])-ref);at=np.flatnonzero(ca['cat']>0)
    resp[at,ca['cat'][at]]=1-resp[at,0]
    return resp[:,1:]-pri[:,1:],pri[:,1:]*(1-pri[:,1:])

def select(codes,family,G,Hh,fold,mode):
    source,totalS=shortlist(codes,family,0);context,totalC=shortlist(codes,family,1)
    pools={'SOURCE':[[s['descriptor']] for s in source], 'CONTEXT':[[c['descriptor']] for c in context],
           'PAIR':[[s['descriptor'],c['descriptor']] for s in source for c in context]}
    eligible=[];trace=[]
    for descriptor in [None]+pools[mode]:
        ids,ng=route(codes,family,descriptor);count=[];S=[];V=[]
        for f in (0,1):
            take=fold==f;cnt=np.bincount(ids[take],minlength=ng);count.append(cnt)
            gg=np.zeros((ng,G.shape[1]));hh=np.zeros_like(gg);np.add.at(gg,ids[take],G[take]);np.add.at(hh,ids[take],Hh[take]);S.append(gg);V.append(hh)
        if descriptor and min(int(x.min()) for x in count)<64:continue
        value=0.
        for f in (0,1):
            theta=np.clip(S[f]/(V[f]+4),-1,1);value+=float(np.sum(theta*S[1-f]-.5*theta*theta*V[1-f]))
        item=dict(descriptor=descriptor,groups=ng,raw_crossfold_surrogate=value,half_leaf_counts=[x.tolist() for x in count]);trace.append(item)
        if descriptor:eligible.append(item)
    penalty=math.log(len(eligible)+1);constant=trace[0];constant['penalized_score']=constant['raw_crossfold_surrogate']
    for item in eligible:item['penalized_score']=item['raw_crossfold_surrogate']-penalty
    best=constant
    for item in eligible:
        if round(item['penalized_score'],9)>round(best['penalized_score'],9):best=item
    return dict(selected=best,eligible_candidates=len(eligible),search_penalty_nats=penalty,source_shortlist=source,context_shortlist=context,
                unique_source_partitions=totalS,unique_context_partitions=totalC,all_candidate_scores=trace)

def expand(x,G,D,kind):
    if kind=='MASS':return np.tile(x[:,None],(1,D-1))
    if kind=='ADDITIVE':
        b,u,v=x.reshape(3,D-1)
        return np.stack((b,b+v,b+u,b+u+v))
    return x.reshape(G,D-1)

def centerfun(ids,pri,ca,G,kind):
    D=pri.shape[1];ref=basis.logs(np.zeros((1,D-1)),np.zeros(len(pri),int),pri,ca)
    def fun(x):
        theta=expand(x,G,D,kind);_,grad=basis.objective(theta.ravel(),ids,pri,ca,G,0 if kind=='MASS' else 4)
        if kind=='MASS':grad=grad.reshape(G,D-1).sum(axis=1)+4*x;penalty=2*float(np.sum(x*x))
        else:
            penalty=2*float(np.sum(theta*theta))
            if kind=='ADDITIVE':
                g=grad.reshape(4,D-1);grad=np.stack((g.sum(axis=0),g[2]+g[3],g[1]+g[3])).ravel()
        ll=basis.logs(theta,ids,pri,ca)
        return -float(np.sum(ll-ref))+penalty,grad
    return fun

def fit(ids,pri,ca,G,kind='FULL'):
    D=pri.shape[1];size=G if kind=='MASS' else (3 if kind=='ADDITIVE' else G)*(D-1);fun=centerfun(ids,pri,ca,G,kind)
    res=minimize(fun,np.zeros(size),jac=True,method='L-BFGS-B',options=dict(maxiter=200,maxfun=10000,maxls=30,ftol=1e-12,gtol=1e-6))
    val,grad=fun(res.x);theta=expand(res.x,G,D,kind);err=float(np.max(abs(grad)))
    cert=dict(iterations=int(res.nit),calls=int(res.nfev),centered_objective=float(val),max_abs_gradient=err,kind=kind,
              local_stationarity_only=True,optimizer_success=bool(res.success),message=str(res.message),free_coefficients=size)
    output=dict(theta=theta.tolist(),free_parameters=res.x.tolist(),certificate=cert)
    write('FIT_ATTEMPT_'+CURRENT_ARM+'.json',output)
    assert np.all(np.isfinite(res.x)) and np.all(np.isfinite(grad)) and err<=.001,cert
    write('FIT_CHECKPOINT_'+CURRENT_ARM+'.json',output)
    return output

def fit_routes(pri,ca,codes,fold,scope):
    global CURRENT_ARM
    G,Hh=credit(pri,ca);CURRENT_ARM=scope+'_CONST';constant=fit(np.zeros(len(pri),int),pri,ca,1)
    models={'CONST':dict(family='TRUE',descriptor=None,**constant)};selection={}
    for family in FAMILIES:
        for mode in ('SOURCE','CONTEXT','PAIR'):
            arm=family+'_'+mode;sel=select(codes,family,G,Hh,fold,mode);selection[arm]=sel;descriptor=sel['selected']['descriptor'];ids,ng=route(codes,family,descriptor)
            CURRENT_ARM=scope+'_'+arm
            result=fit(ids,pri,ca,ng) if descriptor else constant
            models[arm]=dict(family=family,descriptor=descriptor,**result)
    descriptor=models['TRUE_PAIR']['descriptor'];ids,ng=route(codes,'TRUE',descriptor);CURRENT_ARM=scope+'_TRUE_MASS'
    models['TRUE_MASS']=dict(family='TRUE',descriptor=descriptor,**fit(ids,pri,ca,ng,'MASS'))
    CURRENT_ARM=scope+'_ADDITIVE_SAME_PAIR'
    result=fit(ids,pri,ca,ng,'ADDITIVE') if descriptor and len(descriptor)==2 else {n:models['TRUE_PAIR'][n] for n in ('theta','free_parameters','certificate')}
    models['ADDITIVE_SAME_PAIR']=dict(family='TRUE',descriptor=descriptor,**result)
    return dict(models=models,selection=selection)

def predict(parent,new,rows,books):
    active,pri,codes=input_state(parent,rows,books);ca=old.cache(rows,parent['base'],parent['vocab']);ref=basis.logs(np.zeros((1,pri.shape[1]-1)),np.zeros(len(rows),int),pri,ca)
    out={'REF':ref};take=old.subset(ca,active);xc={f:codes[f][active] for f in FAMILIES}
    for arm,m in new['models'].items():
        ids,_=route(xc,m['family'],m['descriptor']);lp=ref.copy();lp[active]=basis.logs(m['theta'],ids,pri[active],take);out[arm]=lp
    assert all(np.all(np.isfinite(x)) and np.max(x)<=1e-12 for x in out.values())
    return out,active,codes,pri

PRIMARY_CONTROLS=('REF','CONST','TRUE_MASS','ADDITIVE_SAME_PAIR')+tuple(f+'_'+m for f in FAMILIES for m in ('SOURCE','CONTEXT','PAIR') if f+'_'+m!='TRUE_PAIR')
