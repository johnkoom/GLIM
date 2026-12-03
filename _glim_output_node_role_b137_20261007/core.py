"""Per-output-C role partitions, preserving the fixed C/T joint mass."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
from functools import lru_cache
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
sp=importlib.util.spec_from_file_location('b137_frozen',ROOT/'_glim_frozen_conf_credit_b136_20261007'/'core.py');prior=importlib.util.module_from_spec(sp);sp.loader.exec_module(prior)
f=prior.f;old=f.old;load=f.load;sha=f.sha;loo_loss=f.loo_loss
ARMS=['PREFIX_REL_TRUE','PREFIX_ABS_TRUE','PREFIX_REL_SHUFFLE','PREFIX_REL_JAMO']
NAMES=['BASE','GLOBAL_V','FROZEN_JOINT','SOURCE_FULL','WHOLE_V']+ARMS
PRIMARY=5;REFS=list(range(5))
def save(name,value):
    p=H/name;assert not p.exists();p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
def subset(d,ix):
    out={k:v[ix] for k,v in d.items() if isinstance(v,np.ndarray) and len(v)==len(d['y'])};out.update(folds=d['folds'],words=[d['words'][i] for i in ix]);return out
def fit(words,d,mode,kind,ps,matrix):
    N=len(words);width=(N+7)//8
    masks=[int.from_bytes(np.packbits(matrix[:,i],bitorder='little').tobytes(),'little') for i in range(len(ps))]
    losses={};choices={};splits=0;field_evals=0;allowed=(0,2)
    def ids(mask):return np.flatnonzero(np.unpackbits(np.frombuffer(mask.to_bytes(width,'little'),dtype=np.uint8),bitorder='little')[:N])
    @lru_cache(maxsize=None)
    def leaf_choice(mask):
        nonlocal field_evals
        ix=ids(mask);values=[loo_loss(d,ix,f) for f in allowed];field_evals+=len(values);assert field_evals<=16644
        losses[format(mask,'x')]=values;best=0
        for j in range(len(allowed)):
            if values[j]<values[best]-1e-7:best=j
        return values[best],allowed[best]
    def choose(mask):
        key=format(mask,'x')
        if key in choices:return choices[key]
        def balance(pi):return min((mask&masks[pi]).bit_count(),(mask&~masks[pi]).bit_count())
        selected=[];used=set()
        def pick(indices,take):
            for pi in sorted(indices,key=lambda i:(-balance(i),i)):
                yes=mask&masks[pi];no=mask^yes;part=min(yes,no)
                if balance(pi)<16 or part in used:continue
                used.add(part);selected.append(pi);take-=1
                if not take:break
        for role in (0,1):
            for op in ('PRESENT','HAN','LENGTH','EXACT'):pick([i for i,p in enumerate(ps) if p[:2]==[op,role]],1)
        for role in (0,1):
            for edge in ('FIRST','LAST'):
                for f in old.F:pick([i for i,p in enumerate(ps) if p[:4]==['VALUE',role,edge,f]],1)
        if mode=='ABS':pick([i for i,p in enumerate(ps) if p[0]!='RELATION' and i not in selected],12)
        else:selected += [i for i,p in enumerate(ps) if p[0]=='RELATION' and balance(i)>=16]
        assert len(selected)<=32;choices[key]=selected;return selected
    def partition(mask,pi):
        nonlocal splits
        splits+=1;assert splits<=2080
        yes=mask&masks[pi];no=mask^yes;assert min(yes.bit_count(),no.bit_count())>=16
        return no,yes
    @lru_cache(maxsize=None)
    def one(mask):
        best=(leaf_choice(mask)[0],None,None)
        for pi in choose(mask):
            a,b=partition(mask,pi);val=leaf_choice(a)[0]+leaf_choice(b)[0]
            if val<best[0]-1e-7:best=(val,pi,(a,b))
        return best
    root=(1<<N)-1;best=(leaf_choice(root)[0],None)
    for pi in choose(root):
        groups=partition(root,pi);sub=[one(g) for g in groups];v=sum(x[0] for x in sub)
        if v<best[0]-1e-7:best=(v,(pi,groups,sub))
    def leaf(mask):return {'mask':format(mask,'x'),'field':leaf_choice(mask)[1]}
    tree=leaf(root)
    if best[1]:
        pi,groups,sub=best[1];tree={'condition':pi,'children':[]}
        for mask,(_,cp,gr) in zip(groups,sub):tree['children'].append(leaf(mask) if cp is None else {'condition':cp,'children':[leaf(g) for g in gr]})
    return {'mode':mode,'kind':kind,'c_only':False,'conditions':ps,'tree':tree,'split_evaluations':splits,
        'field_loss_evaluations':field_evals,'loss_table':losses,'candidate_trace':choices,'PROP_rows':N,
        'PROP_loss_root':leaf_choice(root)[0],'PROP_loss_tree':best[0]},matrix
def leaf_counts(m,d):
    b=old.route(m['tree'],old.matrix_for(m,d['words']))
    return {**{k:m[k] for k in ('kind','conditions','tree')},'counts':[np.bincount(d['y'][b==i]//28%21,minlength=21).tolist() if x['field'] else [] for i,x in enumerate(old.leaves(m['tree']))]}
def fit_forest(train,mode,kind):
    ps,mm=old.bank(train['words'],kind);models=[];proposals=[]
    for C in range(19):
        ix=np.flatnonzero(train['c']==C);d=subset(train,ix)
        if len(ix):m,_=fit(d['words'],d,mode,kind,ps,mm[ix]);models.append(leaf_counts(m,d));proposals.append(m)
        else:models.append({'kind':kind,'conditions':ps,'tree':{'mask':'0','field':0},'counts':[[]]});proposals.append(None)
    return {'mode':mode,'kind':kind,'C_addresses':old.codec['cho_values'],'nodes':models},proposals

def forest_q(model,d):
    out=d['q'].copy();branches=np.zeros((len(d['y']),19),dtype=np.int64)
    words=list(dict.fromkeys(d['words']))
    for C,m in enumerate(model['nodes']):
        # Routing uses only observed words, for every output-C coordinate.
        routed=old.route(m['tree'],old.matrix_for(m,words));lookup=dict(zip(words,routed))
        b=np.array([lookup[w] for w in d['words']],dtype=np.int64);branches[:,C]=b
        fs=np.array([x['field'] for x in old.leaves(m['tree'])]);ix=np.flatnonzero((d['c']==C)&(fs[b]>0))
        for leaf in range(len(m['counts'])):
            jj=ix[b[ix]==leaf];tab=np.array(m['counts'][leaf],dtype=np.int64);N=tab.sum()
            if not len(jj) or not N:continue
            v=d['y'][jj]//28%21;pv=(tab[v]+64*d['parts'][jj,1])/(N+64)
            out[jj]=(d['base'][jj,0]+d['base'][jj,1]*d['parts'][jj,0]*pv*d['parts'][jj,2])/2
    return out,branches

def whole_model(m,train):
    return {'mode':'WHOLE','kind':'TRUE','C_addresses':old.codec['cho_values'],'nodes':[leaf_counts(m,subset(train,np.flatnonzero(train['c']==C))) for C in range(19)]}

def full_probs(q,valid,confbase):
    out=confbase[:,0].copy();out[valid['active_idx']]=valid['active_sep'];out[valid['idx']]=q;return out

def quality(prob,docs):
    bits=-np.log2(prob);ids=sorted(set(map(int,docs)));db=np.array([bits[docs==doc].sum(0) for doc in ids]);bpc=bits.sum(0)/len(prob)
    draw=np.random.default_rng(13701).integers(0,len(ids),(2000,len(ids)));samples=db[draw].sum(1)
    ci=np.quantile((samples[:,REFS]-samples[:,PRIMARY,None]).min(1),[.025,.975]).tolist()
    gain=(bpc[REFS]-bpc[PRIMARY]).tolist();gate=bool(all(x>=.002 for x in gain) and ci[0]>0)
    return {'models':NAMES,'symbols':len(prob),'doc_ids':ids,'bits':bits.sum(0).tolist(),'bpc':bpc.tolist(),'doc_bits':db.tolist(),'primary':PRIMARY,'references':REFS,'strongest_doc_ci':ci,'gain_vs_references_bpc':gain,'numerical_quality_gate':gate}

def uniform_dense(models,words):
    y=np.arange(11172);parts=np.tile([1/19,1/21,1/28],(11172,1));base=np.tile([1/11172,1,1/19,1/399],(11172,1));rows=[];routes=[]
    for word in words:
        d={'y':y,'c':y//588,'cv':y//28,'words':[word]*11172,'parts':parts,'base':base,'q':np.full(11172,1/11172)}
        values=[]
        for model in models:
            q,b=forest_q(model,d);assert np.all(q>0) and abs(q.sum()-1)<1e-12
            assert np.max(np.abs(q.reshape(19,588).sum(1)-1/19))<1e-12
            assert np.all(b==b[0]);values.append(q);routes.append(b[0].tolist())
        rows.append(values)
    return np.array(rows),routes

def zero_checks(word):
    y=np.arange(11172);d={'y':y,'c':y//588,'cv':y//28,'words':[word]*11172,
        'parts':np.tile([1/19,1/21,1/28],(11172,1)),
        'base':np.tile([1/11172,1,1/19,1/399],(11172,1)),'q':np.full(11172,1/11172)}
    empty={'kind':'TRUE','conditions':[],'tree':{'mask':'0','field':2},'counts':[[0]*21]}
    model={'nodes':[empty]*19};q,_=forest_q(model,d);assert np.array_equal(q,d['q'])
    occupied={**empty,'counts':[[1]+[0]*20]};model={'nodes':[occupied]+[empty]*18}
    q,_=forest_q(model,d);assert np.array_equal(q[d['c']!=0],d['q'][d['c']!=0])
    assert abs(q.sum()-1)<1e-12 and np.any(q[d['c']==0]!=d['q'][d['c']==0])
    return {'ZERO_ALL_V':True,'ZERO_PREFIX_V':True,'nonempty_prefix_used':True,'synthetic_model_fits':0}
