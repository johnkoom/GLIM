import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,hashlib,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B80=ROOT/'_glim_certified_binding_b80_20261004';B79=ROOT/'_glim_joint_binding_b79_20261004';B77=ROOT/'_glim_binding_partition_b77_20261004'
spec=importlib.util.spec_from_file_location('frozen_b80',B80/'optim.py');o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o);c=o.legacy
KINDS=c.KINDS+['TRUE_SHUF_GUARD','GUARD_REMOVED9']
CONTROLS=['COUNT_ROUTE','GLOBAL_TRUE','GUARD_REMOVED9','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','TRUE_SHUF_GUARD','TRUE_SWAP']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def save(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def verify():
    lock=read(H/'LOCK.json')
    for n,v in lock['inputs'].items():assert sha(ROOT/n)==v,n
    for n,v in lock['code'].items():assert sha(H/n)==v,n
def matchkind(kind):return 'TRUE' if kind in ('TRUE_SHUF_GUARD','GUARD_REMOVED9') else kind
def guard(rows,books,kind):
    if kind=='GUARD_REMOVED9':return np.zeros(len(rows),dtype=np.int8)
    name='JAMO' if kind=='JAMO' else 'SHUFFLE' if kind in ('SHUFFLE','TRUE_SHUF_GUARD') else 'TRUE'
    q,qv,s,sv,before=c.frame_arrays(rows,books[name]);valid=qv[:,0,1]&qv[:,1,1];diff=q[:,0,1]^q[:,1,1]
    masks=c.JM if name=='JAMO' else c.MASKS
    key=sum((((diff&np.uint64(m))==0).astype(np.int8)<<j) for j,m in enumerate(masks))
    return np.where(valid,key,8).astype(np.int8)
def prior_for(kind,experts):
    a=np.r_[.5,np.full(experts-1,.5/(experts-1))]
    return a*(9 if kind=='GUARD_REMOVED9' else 1)
def expert_matrix(M,p,L):
    if len(M)==0:return np.empty((0,1+M.shape[1]*8),dtype=float)
    return o.expert_matrix(M,p,L)
def fit(F,prior,warm,callback,available,accuracy):
    reduced,a,x,inv=o.reduce_columns(F,prior,warm);updates=0;initial=o.direct(reduced,a,x)[0]
    fullobj,fullg,fullgap=o.direct(F,prior,warm)
    if fullgap<=accuracy:
        callback(dict(iteration=0,objective=initial,gap_nats=fullgap,groups=len(x),update=False,certified_checkpoint_reused=True))
        return warm.copy(),inv,dict(certified=True,gap_nats=fullgap,accuracy_nats=accuracy,groups=len(x),experts=len(warm),updates=0,positive_rows=len(F),full_positive_objective=fullobj,group_objective_improvement=0.,certified_checkpoint_reused=True)
    for iteration in range(min(100,available)+1):
        obj,g,gap=o.direct(reduced,a,x);callback(dict(iteration=iteration,objective=obj,gap_nats=gap,groups=len(x),update=False))
        if gap<=accuracy or updates>=min(100,available):break
        d,residual=o.direction(reduced,a,x);slope=float(g@d);assert slope>0
        neg=d<0;alpha=min(1.,.99*float(np.min(-x[neg]/d[neg]))) if np.any(neg) else 1.;accepted=False
        for backtrack in range(40):
            trial=x+alpha*d
            if np.all(trial>0):
                trial/=trial.sum();new=o.direct(reduced,a,trial)[0]
                if new>=obj+1e-4*alpha*slope:accepted=True;break
            alpha*=.5
        assert accepted,'TRAIN line search failed'
        callback(dict(iteration=iteration,update=True,alpha=alpha,Hsolve_residual=residual,direction_sum=float(d.sum()),slope=slope,objective_after=new));x=trial;updates+=1
    pi=x[inv]*prior/a[inv];fullobj,fullg,fullgap=o.direct(F,prior,pi)
    assert np.all(pi>0) and abs(pi.sum()-1)<1e-12
    return pi,inv,dict(certified=fullgap<=accuracy,gap_nats=fullgap,accuracy_nats=accuracy,groups=len(x),experts=len(pi),updates=updates,positive_rows=len(F),full_positive_objective=fullobj,group_objective_improvement=obj-initial)
def distribution(model,M,p,g):
    out=np.empty_like(p)
    for key in range(len(model)):
        selected=g==key
        if selected.any():out[selected]=c.distribution(model[key],M[selected],p[selected])
    assert np.allclose(out.sum(axis=1),1) and np.all(out>=0)
    return out
def metrics(pred,ev,guards,certs):
    root=pred['COUNT_ROUTE'];ln2=math.log(2);hits=np.array([any(r['hit']) for r in ev]);unseen=np.array([r['unseen_pool'] for r in ev]);doc=np.array([r['doc'] for r in ev]);docs=sorted(set(doc.tolist()));scores={}
    for k,ll in pred.items():
        gain=(ll-root)/ln2;row=dict(BPC=float(-ll.sum()/ln2/40088),gain_bits_vs_COUNT=float(gain.sum()),loss_bits=float(-ll.sum()/ln2),unseen_pool_gain_bits_vs_COUNT=float(gain[unseen].sum()),positive_gain_bits_vs_COUNT=float(gain[hits].sum()),negative_gain_bits_vs_COUNT=float(gain[~hits].sum()),per_doc_gain_bits_vs_COUNT=[float(gain[doc==d].sum()) for d in docs]);assert np.max(np.abs(gain[~hits]))<1e-10
        if k in guards:
            zero=np.array([certs[k][str(int(key))]['positive_rows']==0 for key in guards[k]]);row.update(untrained_cell_gain_bits_vs_COUNT=float(gain[zero].sum()),trained_cell_gain_bits_vs_COUNT=float(gain[~zero].sum()),untrained_cell_eval_rows=int(zero.sum()))
        scores[k]=row
    perdoc=np.array([scores['TRUE']['per_doc_gain_bits_vs_COUNT']])-np.array([scores[k]['per_doc_gain_bits_vs_COUNT'] for k in CONTROLS]);ix=np.random.default_rng(7901).integers(0,len(docs),(2000,len(docs)));draws=perdoc[:,ix].sum(axis=2);ci_count=np.quantile(draws[0],[.025,.975]).tolist();ci_best=np.quantile(draws.min(axis=0),[.025,.975]).tolist();nw={r['w'] for r in ev if r['unseen_hit']};nd={r['doc'] for r in ev if r['unseen_hit']}
    gates=dict(sample=len(nw)>=20 and len(nd)>=8,whole=all(scores['TRUE']['loss_bits']<scores[k]['loss_bits'] for k in CONTROLS),unseen_pool=all(scores['TRUE']['unseen_pool_gain_bits_vs_COUNT']>scores[k]['unseen_pool_gain_bits_vs_COUNT'] for k in CONTROLS),doc_COUNT_CI=ci_count[0]>0,doc_best_control_CI=ci_best[0]>0)
    return dict(status='INCONCLUSIVE_SAMPLE' if not gates['sample'] else 'LIMITED_CONTEXT_GUARD_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_CONTEXT_GUARD_SCOPE',gates=gates,scores=scores,TRUE_COUNT_doc_CI_bits=ci_count,TRUE_best_control_doc_CI_bits=ci_best,unseen_copy_word_types=len(nw),unseen_copy_docs=len(nd))
