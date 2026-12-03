import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,math,hashlib,time,importlib.util
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
from scipy.optimize import minimize
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent
B71=ROOT/'_glim_natural_transport_b71_20261003';B77=ROOT/'_glim_binding_partition_b77_20261004'
B89=ROOT/'_glim_virtual_word_parent_b89_20261004';B92=ROOT/'_glim_program_compile_b92_20261004'
spec=importlib.util.spec_from_file_location('b96_parent',B89/'core.py');p=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p;spec.loader.exec_module(p)
sys.path.insert(0,str(B92));import compiler
FIT=[0,9,13,24,28,32,38,49,53,69,80,84,88];DIAG=[2,11,22,26,30,34,47,51,55,78,82,86,90]
OPERATORS=[('FIELD',ap,bp,mask) for ap in ('FIRST','LAST') for bp in ('FIRST','LAST') for mask in range(1,8)]+[('SPLICE',remove,take) for remove in range(3) for take in range(1,4)]
PROGRAMS=[[op[0],a,b,*op[1:]] for op in OPERATORS for a in range(8) for b in range(8) if a!=b]
JOBS=[(prog,False) for prog in PROGRAMS];K=1+8+len(PROGRAMS)
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for name,value in lock['code'].items():assert sha(H/name)==value,name
    assert all(t['num_threads']==1 for t in threadpool_info())
    assert load(B71/'REGISTRY.json')['parent_docs']==[FIT,DIAG]
def fresh_parent():
    with np.load(B71/'TRAIN_ROWS.npz') as z:ds=z['doc'];ys=z['y']
    raw={name:{} for name,_ in p.LAYERS};D=Counter();char_count=0
    for doc in FIT:
        state=p.State();seq=ys[ds==doc]
        assert int(seq[-1])==p.EOS
        for y in map(int,seq):
            active=p.active(state)
            for name,_ in p.LAYERS:
                if name in ('u','RECENT') and not active:continue
                raw[name].setdefault(p.address(state,name),Counter())[y]+=1
            if y==p.EOS or chr(y).isspace():D[y]+=1
            state=p.advance(state,y);char_count+=1
    boundary=[i for i in range(p.EOS) if not 0xd800<=i<=0xdfff and chr(i).isspace()]+[p.EOS]
    norm=sum(D.values())+len(boundary);dist={d:(D[d]+1)/norm for d in boundary}
    return p.Parent([raw]),raw,dist,char_count
def make_bank(parent,D):
    records=load(B77/'TRAIN_RECORDS.json');n=len(records);engine=compiler.Engine('NATIVE',JOBS)
    valid=np.zeros((n,K),dtype=np.bool_);hit=valid.copy();base=np.empty(n);bd=np.empty(n)
    docs=np.empty(n,dtype=np.int32);positions=docs.copy();symbols=docs.copy();noncopy=np.zeros(n,dtype=np.bool_)
    seen_fit={r['w'] for r in records if r['doc'] in FIT};unseen=np.zeros(n,dtype=np.bool_)
    generation_hash=hashlib.sha256();state=None;current=None;charpos=0;generated=0
    for i,r in enumerate(records):
        if current!=r['doc']:current=r['doc'];state=p.State();charpos=0
        assert r['pos']==charpos and list(reversed(state.copy_history))==r['sources']
        # This generator accepts only causal history, not the record or target.
        outputs=[None,*engine.execute(r['sources'])]
        assert len(outputs)==K
        generation_hash.update(json.dumps(outputs,ensure_ascii=False,separators=(',',':')).encode('utf8'));generation_hash.update(b'\n')
        # Observe target only after the candidate list has been made.
        valid[i]=[w is not None for w in outputs];hit[i]=[w==r['w'] if w is not None else False for w in outputs]
        noncopy[i]=r['w'] not in r['sources'] and any(hit[i,9:]);unseen[i]=r['w'] not in seen_fit
        lp=0.
        for y in [*map(ord,r['w']),r['d']]:lp+=math.log(parent.scalar(state,int(y),0));state=p.advance(state,int(y))
        base[i]=lp;bd[i]=math.log(D[r['d']]);docs[i]=r['doc'];positions[i]=r['pos'];symbols[i]=len(r['w'])+1
        generated+=int(valid[i,9:].sum());charpos+=len(r['w'])+1
        if i%512==0:save('BUILD_PROGRESS.json',dict(rows_completed=i+1,generated_calls=generated))
    save('BANK_METADATA.json',dict(rows=n,actions=K,operators=len(OPERATORS),programs=len(PROGRAMS),generated_valid_calls=generated,
                                  generation_sha256=generation_hash.hexdigest(),engine_memory=engine.memory(),engine_build_seconds=engine.build_seconds,
                                  causal_history_verified=True,target_blind_generator=True,EVAL_content_read=False))
    bank=dict(valid=valid,hit=hit,base=base,bd=bd,doc=docs,pos=positions,symbols=symbols,noncopy=noncopy,unseen=unseen)
    np.savez(H/'BANK.npz',**bank);return bank
def design(kind):
    if kind=='COPY_ONLY':
        size=9;F=np.zeros((9,8));F[1:]=np.eye(8);F=csr_matrix(F)
    else:
        size=K;rr=[];cc=[]
        for j in range(8):rr.append(1+j);cc.append(j)
        for i,prog in enumerate(PROGRAMS):
            row=9+i;op=i//56
            if kind=='FIXED':columns=[8+i]
            elif kind=='SHARED':columns=[8+op,8+37+prog[1],8+37+8+prog[2]]
            else:assert kind=='DISTANCE_ONLY';columns=[8+prog[1],8+8+prog[2]]
            for col in columns:rr.append(row);cc.append(col)
        dim={'FIXED':8+2072,'SHARED':8+37+16,'DISTANCE_ONLY':24}[kind]
        F=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(size,dim))
    initial=np.full(size,math.log(.25/2072));initial[0]=math.log(1.25) if kind=='COPY_ONLY' else 0.;initial[1:9]=math.log(.25/8)
    return F,initial
def dataset(bank,mask,size):
    return dict(valid=np.asarray(bank['valid'][mask,:size],dtype=np.float64),hit=csr_matrix(bank['hit'][mask,:size],dtype=np.float64),
                base=bank['base'][mask],bd=bank['bd'][mask])
def objective(delta,F,initial,data,details=False):
    shift=np.asarray(F@delta);logits=initial+shift;logpi=logits-logsumexp(logits);pi=np.exp(logpi)
    fallback=1-data['valid']@pi;matches=np.asarray(data['hit']@pi).ravel()
    assert np.all(fallback>0) and np.all(matches>=0)
    with np.errstate(divide='ignore'):lp=np.logaddexp(data['base']+np.log(fallback),data['bd']+np.log(matches))
    base_ratio=np.exp(data['base']-lp);d_ratio=np.zeros(len(lp));has=np.asarray(data['hit'].sum(axis=1)).ravel()>0
    d_ratio[has]=np.exp(data['bd'][has]-lp[has])
    posterior=pi*(base_ratio.sum()-data['valid'].T@base_ratio+np.asarray(data['hit'].T@d_ratio).ravel())
    g_logits=len(lp)*pi-posterior+shift
    gradient=np.asarray(F.T@g_logits).ravel();loss=float(-(lp-data['base']).sum()+.5*np.dot(shift,shift))
    if details:return loss,gradient,lp,pi,posterior
    return loss,gradient
def fit(kind,bank):
    F,initial=design(kind);data=dataset(bank,np.isin(bank['doc'],FIT),len(initial));iteration=0
    def callback(delta):
        nonlocal iteration;iteration+=1;loss,gradient=objective(delta,F,initial,data)
        save('FIT_PROGRESS_'+kind+'.json',dict(iteration=iteration,loss=loss,max_abs_gradient=float(np.max(abs(gradient))),delta=delta.tolist()))
    result=minimize(lambda d:objective(d,F,initial,data),np.zeros(F.shape[1]),jac=True,method='L-BFGS-B',callback=callback,
                    options=dict(maxiter=80,maxfun=250,maxls=30,gtol=.0005,ftol=1e-12))
    loss,gradient,lp,pi,posterior=objective(result.x,F,initial,data,True)
    maxgrad=float(np.max(abs(gradient)));model=dict(kind=kind,delta=result.x.tolist(),initial=initial.tolist(),pi=pi.tolist(),dimensions=F.shape[1],
                     final_objective=loss,max_abs_gradient=maxgrad,certified=maxgrad<=.001,optimizer_success=bool(result.success),message=str(result.message),
                     iterations=int(result.nit),calls=int(result.nfev),FIT_gain_bits=float((lp-data['base']).sum()/math.log(2)),
                     program_prior_mass=float(pi[9:].sum()),copy_prior_mass=float(pi[1:9].sum()),none_prior_mass=float(pi[0]),ridge='1/2 sum action_score_delta^2; same functional penalty')
    save('FIT_'+kind+'.json',model);return model
def predict(model,bank):
    F,initial=design(model['kind']);data=dataset(bank,np.isin(bank['doc'],DIAG),len(initial))
    return objective(np.array(model['delta']),F,initial,data,True)[2]
def bootstrap(diff,docs):
    values=np.array([diff[docs==doc].sum() for doc in DIAG]);rng=np.random.default_rng(9601)
    totals=values[rng.integers(0,len(values),size=(1000,len(values)))].sum(axis=1)
    return np.quantile(totals,[.025,.975]).tolist()
def report(models,bank):
    mask=np.isin(bank['doc'],DIAG);base=bank['base'][mask];symbols=int(bank['symbols'][mask].sum());doc=bank['doc'][mask]
    predictions={'R':base}
    for model in models:predictions[model['kind']]=predict(model,bank)
    out={kind:dict(BPC=float(-lp.sum()/math.log(2)/symbols),gain_R_bits=float((lp-base).sum()/math.log(2))) for kind,lp in predictions.items()}
    differences={kind:dict(gain_bits=float((predictions['SHARED']-lp).sum()/math.log(2)),document_CI=bootstrap((predictions['SHARED']-lp)/math.log(2),doc)) for kind,lp in predictions.items() if kind!='SHARED'}
    generated=mask & bank['noncopy'];events=int(generated.sum());support_docs=len(set(map(int,bank['doc'][generated])))
    sample=events>=20 and support_docs>=5;quality=all(x['gain_bits']>0 and x['document_CI'][0]>0 for x in differences.values())
    status='INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_GAIN' if quality else 'NO_GAIN_IN_SHARED_ROLE_POLICY_SCOPE'
    strata={}
    for name,take in [('generated_noncopy',bank['noncopy'][mask]),('outside_generated_noncopy',~bank['noncopy'][mask]),('FIT_unregistered_word',bank['unseen'][mask])]:
        strata[name]=dict(events=int(take.sum()),SHARED_gain_R_bits=float(((predictions['SHARED']-base)[take]).sum()/math.log(2)),
                          SHARED_gain_COPY_bits=float(((predictions['SHARED']-predictions['COPY_ONLY'])[take]).sum()/math.log(2)))
    np.savez(H/'DIAG_PREDICTIONS.npz',**predictions)
    return dict(status=status,rows=int(mask.sum()),symbols=symbols,FIT_docs=FIT,DIAG_docs=DIAG,metrics=out,SHARED_contrasts=differences,
                noncopy_generated_support_events=events,noncopy_generated_support_documents=support_docs,sample_gate=sample,quality_gate=quality,
                strata=strata,EVAL_content_read=False,stage2_checklist_percent=83,goal_percent=0,
                scope='Exposed TRAIN-internal frozen DIAG; global role preference and full chunk likelihood, no GLIM ownership/online generator/Transformer claim')
