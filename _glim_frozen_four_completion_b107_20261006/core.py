import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import sys,json,math,time,hashlib,gc,importlib.util
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,vstack
from scipy.optimize import minimize
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent;B104=ROOT/'_glim_fixed_matched_credit_b104_20261005'
s=importlib.util.spec_from_file_location('b107_parent',B104/'core.py');v=importlib.util.module_from_spec(s);sys.modules[s.name]=v;s.loader.exec_module(v)
FIT=v.FIT;DIAG=v.u.DIAG;OPS=np.repeat(np.arange(37),56);G=2072;STATES=126;DIM=4662
KINDS=('GLOBAL_OPERATOR','FIELD_RELATION','ADDITIVE_PAIR_MASK','JOINT125','FIELD_SHUFFLE');SIZES=dict(GLOBAL_OPERATOR=37,FIELD_RELATION=592,FIELD_SHUFFLE=592,ADDITIVE_PAIR_MASK=925,JOINT125=4662);PRIMARY=('FIXED','GLOBAL_OPERATOR','FIELD_SHUFFLE')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
    temp=H/(n+'.tmp');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');temp.replace(H/n)
def save_npz(n,**x):
    temp=H/(n+'.tmp.npz');np.savez(temp,**x);temp.replace(H/n)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for n,value in lock['code'].items():assert sha(H/n)==value,n
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for e in load(B104/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    parent=ROOT/'_glim_exact_learning_b106_20261006'
    for e in load(parent/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    v.verify();assert all(t['num_threads']==1 for t in threadpool_info())
def projection(kind):
    rr=[];cc=[]
    for op in range(37):
        for state in range(126):
            row=op*126+state;rr.append(row);cc.append(op)
            if state==125 or kind=='GLOBAL_OPERATOR':continue
            if kind in ('FIELD_RELATION','FIELD_SHUFFLE'):
                cls=(state%5,state//5%5,state//25)
                for f,sig in enumerate(cls):rr.append(row);cc.append(37+op*15+f*5+sig)
            elif kind=='ADDITIVE_PAIR_MASK':
                for channel in range(3):rr.append(row);cc.append(37+op*24+channel*8+int(v.u.MASKS[channel,state]))
            else:assert kind=='JOINT125';rr.append(row);cc.append(37+op*125+state)
    p=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(DIM,SIZES[kind]));local=p[:126,np.r_[0,np.arange(37,37+(SIZES[kind]-37)//37)]].toarray() if kind!='GLOBAL_OPERATOR' else np.ones((126,1))
    return p,int(np.linalg.matrix_rank(local))*37
MAPS={};RANKS={}
for kind in KINDS:MAPS[kind],RANKS[kind]=projection(kind)
def dataset(training):
    if training:return v.dataset()
    bank=v.u.a.c.bank();mask=np.isin(bank['doc'],DIAG)
    with np.load(v.u.B100/'FEATURES.npz') as z:features={name:z[name][mask] for name in ('joint','pair','sc','dc','shuffle')}
    ref=next(m for m in load(v.u.a.B99/'MODEL.json') if m['kind']=='GATE_FIXED');pi=np.array(ref['pi']);GG=float(pi[9:].sum());RF=pi[9:]/GG
    d=dict(valid=bank['valid'][mask,9:],hit=bank['hit'][mask,9:],base=bank['base'][mask],bd=bank['bd'][mask],copyvalid=bank['valid'][mask,1:9]@pi[1:9],copyhit=bank['hit'][mask,1:9]@pi[1:9],doc=bank['doc'][mask],pos=bank['pos'][mask],symbols=bank['symbols'][mask],noncopy=bank['noncopy'][mask],unseen=bank['unseen'][mask],features=features,RF=RF,NN=pi[0],GG=GG,CG=float(pi[1:9].sum()))
    d['pv']=d['valid']@RF;d['iv']=(~d['valid'])@RF;d['ph']=d['hit']@RF;d['fallback']=d['NN']+d['CG']-d['copyvalid']+GG*d['iv'];assert np.all(d['fallback']>0) and np.all(~d['hit']|d['valid']);del bank;gc.collect();return d
def compile_data(raw,shuffle=False):
    start=time.perf_counter();sig=raw['features']['shuffle' if shuffle else 'joint'];n=len(raw['base']);parts=[[],[]]
    for begin in range(0,n,256):
        end=min(n,begin+256);state=np.where(sig[begin:end]==255,125,sig[begin:end]).astype(np.int64);key=OPS[None,:]*126+state;rows=np.broadcast_to(np.arange(end-begin)[:,None],key.shape)
        for j,name in enumerate(('valid','hit')):
            active=raw[name][begin:end];weight=np.broadcast_to(raw['RF'],key.shape);part=csr_matrix((weight[active],(rows[active],key[active])),shape=(end-begin,DIM));part.eliminate_zeros();parts[j].append(part)
    V=vstack(parts[0],format='csr');parts[0].clear();HIT=vstack(parts[1],format='csr');parts[1].clear();V.sort_indices();HIT.sort_indices();assert np.max(abs(np.asarray(V.sum(axis=1)).ravel()-raw['pv']))<1e-12
    slots=V.copy();slots.data=np.arange(V.nnz,dtype=np.int64)+1;present=HIT.copy();present.data=np.ones_like(present.data);index=present.multiply(slots).tocsr();assert np.array_equal(index.indices,HIT.indices) and np.array_equal(index.indptr,HIT.indptr)
    hitfrac=np.zeros(V.nnz);where=index.data.astype(np.int64)-1;hitfrac[where]=HIT.data/V.data[where];assert np.all(hitfrac>=0) and np.max(hitfrac,initial=0)<=1+1e-12;del slots,present,index,HIT
    rowids=np.repeat(np.arange(n,dtype=np.int32),np.diff(V.indptr));q0=np.divide(V.data,raw['pv'][rowids],out=np.zeros(V.nnz),where=raw['pv'][rowids]>0);nonempty=np.flatnonzero(np.diff(V.indptr)>0)
    d=dict(V=V,rows=rowids,q0=q0,logV=np.log(V.data),hitfrac=hitfrac,nonempty=nonempty,n=n,base=raw['base'],bd=raw['bd'],fallback=raw['fallback'],copyhit=raw['copyhit'],pv=raw['pv'],GG=raw['GG'],compile_seconds=time.perf_counter()-start)
    d['bytes']=V.data.nbytes+V.indices.nbytes+V.indptr.nbytes+sum(x.nbytes for x in d.values() if isinstance(x,np.ndarray));gc.collect();return d
def objective(x,kind,d,details=False):
    tau=np.asarray(MAPS[kind]@x).ravel();V=d['V'];rows=d['rows'];logits=d['logV']+tau[V.indices];top=np.zeros(d['n']);ne=d['nonempty'];top[ne]=np.maximum.reduceat(logits,V.indptr[ne])
    w=np.exp(logits-top[rows]);normal=np.bincount(rows,weights=w,minlength=d['n']);q=w/normal[rows];del logits,w
    fraction=np.bincount(rows,weights=q*d['hitfrac'],minlength=d['n']);match=d['copyhit']+d['GG']*d['pv']*fraction
    with np.errstate(divide='ignore'):lp=np.logaddexp(d['base']+np.log(d['fallback']),d['bd']+np.log(match))
    dd=np.zeros(d['n']);hasgen=fraction>0;dd[hasgen]=np.exp(d['bd'][hasgen]-lp[hasgen]);post=d['GG']*d['pv'][rows]*dd[rows]*q*d['hitfrac'];pg=np.bincount(rows,weights=post,minlength=d['n']);derivative=q*pg[rows]-post;del q,post
    mu=np.bincount(rows,weights=d['q0']*tau[V.indices],minlength=d['n']);center=tau[V.indices]-mu[rows];penalty=.5*float(d['q0']@(center*center))/d['n'];derivative+=d['q0']*center/d['n'];gt=np.bincount(V.indices,weights=derivative,minlength=DIM);g=np.asarray(MAPS[kind].T@gt).ravel();loss=float(-(lp-d['base']).sum()+penalty)
    stats=dict(penalty=penalty,GEN_valid_target_posterior_sum=float(pg.sum()),mean_fixed_valid_GEN_mass=float((d['GG']*d['pv']).mean()))
    return (loss,g,lp,stats) if details else (loss,g)
def fit(kind,d,completed):
    start=time.perf_counter();iteration=0
    import fast_kernel as fast
    source_nnz=d['V'].nnz;d=fast.prepare(d,kind)
    metadata=load(H/'KERNEL_METADATA.json') if (H/'KERNEL_METADATA.json').exists() else {}
    metadata[kind]=dict(active_loss_rows=d['n'],all_prior_rows=d['full_n'],active_score_nnz=int(d['V'].nnz),full_score_nnz=int(source_nnz),prepare_seconds=d['prepare_seconds'],prepare_bytes=d['bytes'],prior_mode=d['prior_mode'])
    save('KERNEL_METADATA.json',metadata)
    def checkpoint(x):
        nonlocal iteration
        iteration+=1
        if iteration%20==0:
            loss,g=objective(x,kind,d);save('CHECKPOINT.json',dict(kind=kind,parameters=x.tolist(),iteration=iteration,objective=loss,max_abs_gradient=float(np.max(abs(g))),optimizer_finished=False,completed_kinds=[m['kind'] for m in completed]))
    save('CHECKPOINT.json',dict(kind=kind,parameters=np.zeros(SIZES[kind]).tolist(),iteration=0,optimizer_finished=False,completed_kinds=[m['kind'] for m in completed]))
    res=minimize(lambda x:objective(x,kind,d),np.zeros(SIZES[kind]),jac=True,method='L-BFGS-B',callback=checkpoint,options=dict(gtol=.001,ftol=2.22e-16,maxiter=10000,maxfun=30000))
    loss,g,lp,stats=objective(res.x,kind,d,True);rawcert=bool(np.max(abs(g))<=.001);cert=bool(res.success and rawcert);model=dict(kind=kind,parameters=res.x.tolist(),dimensions=SIZES[kind],projection_rank=RANKS[kind],objective=loss,max_abs_gradient=float(np.max(abs(g))),rawgradient_certified=rawcert,optimizer_success=bool(res.success),optimizer_message=str(res.message),iterations=int(res.nit),evaluations=int(res.nfev),certified=cert,seconds=time.perf_counter()-start,stats=stats)
    completed.append(model);save('MODEL.json',completed);save('CHECKPOINT.json',dict(**model,optimizer_finished=True,completed_kinds=[m['kind'] for m in completed]));return lp

def report(pred,raw):
    docs=raw['doc'];symbols=int(raw['symbols'].sum());generated=raw['noncopy'];base=pred['FIELD_RELATION'];metrics={name:dict(BPC=float(-lp.sum()/math.log(2)/symbols)) for name,lp in pred.items()};contrasts={}
    for name,lp in pred.items():
        if name=='FIELD_RELATION':continue
        diff=(base-lp)/math.log(2);per=np.array([diff[docs==doc].sum() for doc in DIAG]);rng=np.random.default_rng(10001);ci=np.quantile(per[rng.integers(0,13,(1000,13))].sum(axis=1),[.025,.975]);contrasts[name]=dict(gain_bits=float(diff.sum()),document_CI=ci.tolist(),per_document=[dict(doc=doc,gain_bits=float(x)) for doc,x in zip(DIAG,per)],noncopy_gain_bits=float(diff[generated].sum()),outside_noncopy_gain_bits=float(diff[~generated].sum()),unregistered_gain_bits=float(diff[raw['unseen']].sum()))
    sample=int(generated.sum())>=20 and len(set(map(int,docs[generated])))>=5;quality=sample and all(contrasts[name]['gain_bits']>=1 and contrasts[name]['document_CI'][0]>0 for name in PRIMARY)
    return dict(status='LIMITED_FIELD_SHARE_DEVELOPMENT_GAIN' if quality else 'INCONCLUSIVE_GENERATED_SAMPLE' if not sample else 'NO_GAIN_IN_FIXED_REFERENCE_FIELD_SCOPE',rows=len(docs),symbols=symbols,DIAG_docs=DIAG,generated_noncopy_rows=int(generated.sum()),generated_noncopy_docs=len(set(map(int,docs[generated]))),unregistered_rows=int(raw['unseen'].sum()),metrics=metrics,field_contrasts=contrasts,primary_contrasts=list(PRIMARY),sample_gate=sample,quality_gate=quality,fit_updates=5,DIAG_scored=True,stage2_percent=83,goal_percent=0,scope='New FIXED-reference matched learner, same exposed TRAIN DIAG; no independent holdout, canonical58 ownership, whole-LM-cost or Transformer claim')

# The original grouped objective remains the unchanged DIAG and exactness reference.
grouped_objective=objective
def objective(x,kind,d,details=False):
    if 'prior' in d:
        import fast_kernel as fast
        return fast.objective(x,kind,d,details)
    return grouped_objective(x,kind,d,details)
