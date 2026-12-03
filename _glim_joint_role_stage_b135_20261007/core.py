"""Joint role predicates and one conditional output stage per leaf."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
sp=importlib.util.spec_from_file_location('b135_frozen_role_helpers',ROOT/'_glim_role_output_b134_20261007'/'core.py')
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
chain=old.chain;parent=old.parent;helper=old.helper;legacy=old.legacy;load=old.load;sha=old.sha
ARMS=['ROOT_SELECT','SOURCE_FULL','CONTEXT_FULL','PAIR_FULL','C_ONLY_TRUE','JOINT_REL_TRUE','JOINT_ABS_TRUE','JOINT_REL_SHUFFLE','JOINT_REL_JAMO']
SEARCH=ARMS[4:];NAMES=old.NAMES+ARMS;PRIMARY=67;REFS=[i for i in range(71) if i not in (15,52,61,67,70)]
FIELDS=['NONE','C','V','T'];SIZE=[0,19,399,11172]
save=old.save
def save(name,value):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
def words_data(rows,base=None):
    return helper.data(rows,helper.source(rows,'TRUE',old.codec,old.perm),base)
def word_counts(rows,d):
    e=old.eligible(rows,d)
    return np.bincount(d['doc'][e]*19+d['c'][e],minlength=len(d['docs'])*19).reshape(len(d['docs']),19)
def prepare(rows,d,pool,source,wcounts,excluded=False):
    parts=helper.pooled_parts(d,pool,excluded)
    sep=legacy.prepare(d,source if excluded else source[None],parts,excluded)['sep_q']
    e=old.eligible(rows,d);p=parts[e].copy();bb=d['base'][e]
    view=wcounts.sum(0)[None]-wcounts if excluded else wcounts.sum(0)[None]
    dd=d['doc'][e] if excluded else np.zeros(len(e),dtype=np.int64)
    p[:,0]=(view[dd,d['c'][e]]+64*bb[:,2]/bb[:,1])/(view.sum(1)[dd]+64)
    q=(bb[:,0]+bb[:,1]*p.prod(1))/2
    return {'idx':np.asarray(d['idx'])[e],'y':d['y'][e],'c':d['c'][e],'cv':d['cv'][e],
        'doc':d['doc'][e],'folds':len(d['docs']),'words':old.context(rows,d,e),'parts':p,'base':bb,'q':q,
        'active_idx':np.asarray(d['idx']),'active_sep':sep}
def target(d,f):return d['c'] if f==1 else d['cv'] if f==2 else d['y']
def stage_counts(y,f):
    if f==0:return []
    z=y//588 if f==1 else y//28 if f==2 else y
    return np.bincount(z,minlength=SIZE[f]).astype(np.int64)
def posterior(d,f,tab):
    if not f:return d['q'].copy()
    z=target(d,f);parts=d['parts'].copy()
    if f==1:den=np.full(len(z),np.sum(tab));num=tab[z]
    else:
        radix=21 if f==2 else 28
        den=tab.reshape(-1,radix).sum(1)[z//radix];num=tab[z]
    parts[:,f-1]=(num+64*parts[:,f-1])/(den+64)
    q=(d['base'][:,0]+d['base'][:,1]*parts.prod(1))/2
    return np.where(den>0,q,d['q'])
def loo_loss(d,ix,f):
    if not f:return float(-np.log2(d['q'][ix]).sum())
    doc=d['doc'][ix];z=target(d,f)[ix];size=SIZE[f]
    tab=np.bincount(doc*size+z,minlength=d['folds']*size).reshape(d['folds'],size)
    view=tab.sum(0)[None]-tab;num=view[doc,z]
    den=view.sum(1)[doc] if f==1 else view.reshape(d['folds'],-1,21 if f==2 else 28).sum(2)[doc,z//(21 if f==2 else 28)]
    p=d['parts'][ix].copy();p[:,f-1]=(num+64*p[:,f-1])/(den+64)
    q=(d['base'][ix,0]+d['base'][ix,1]*p.prod(1))/2
    q=np.where(den>0,q,d['q'][ix]);return float(-np.log2(q).sum())
def fit(words,d,mode,kind,c_only=False):
    ps,matrix=old.bank(words,kind);N=len(words);width=(N+7)//8
    masks=[int.from_bytes(np.packbits(matrix[:,i],bitorder='little').tobytes(),'little') for i in range(len(ps))]
    losses={};choices={};splits=0;field_evals=0;allowed=range(2 if c_only else 4)
    def ids(mask):return np.flatnonzero(np.unpackbits(np.frombuffer(mask.to_bytes(width,'little'),dtype=np.uint8),bitorder='little')[:N])
    @lru_cache(maxsize=None)
    def leaf_choice(mask):
        nonlocal field_evals
        ix=ids(mask);values=[loo_loss(d,ix,f) for f in allowed];field_evals+=len(values);assert field_evals<=16644
        losses[format(mask,'x')]=values;best=0
        for f in allowed:
            if values[f]<values[best]-1e-7:best=f
        return values[best],best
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
    return {'mode':mode,'kind':kind,'c_only':c_only,'conditions':ps,'tree':tree,'split_evaluations':splits,
        'field_loss_evaluations':field_evals,'loss_table':losses,'candidate_trace':choices,'PROP_rows':N,
        'PROP_loss_root':leaf_choice(root)[0],'PROP_loss_tree':best[0]},matrix
def refit(model,d):
    m={k:model[k] for k in ('kind','conditions','tree')};branch=old.route(m['tree'],old.matrix_for(m,d['words']))
    m['counts']=[stage_counts(d['y'][branch==i],leaf['field']).tolist() if leaf['field'] else [] for i,leaf in enumerate(old.leaves(m['tree']))]
    m['type']='TREE';return m
def tree_q(model,d):
    b=old.route(model['tree'],old.matrix_for(model,d['words']));out=d['q'].copy()
    for i,leaf in enumerate(old.leaves(model['tree'])):
        ix=np.flatnonzero(b==i);sub={k:d[k][ix] for k in ('y','c','cv','parts','base','q')}
        out[ix]=posterior(sub,leaf['field'],np.array(model['counts'][i],dtype=np.int64))
    return out,b
def root_proposal(d):
    loss=[loo_loss(d,np.arange(len(d['y'])),f) for f in range(4)];best=0
    for f in range(4):
        if loss[f]<loss[best]-1e-7:best=f
    return {'field':best,'losses':loss,'field_loss_evaluations':4}
def root_model(field,d):return {'type':'ROOT','field':field,'counts':stage_counts(d['y'],field).tolist() if field else []}
def root_q(model,d):return posterior(d,model['field'],np.array(model['counts'],dtype=np.int64))
def descriptor(model):return old.descriptor(model)+len(old.leaves(model['tree']))*(1 if model['c_only'] else 2)
def doc_gains(gains,d):return [float(gains[d['doc']==i].sum()) for i in range(d['folds'])]
def root_confirm(proposal,g,d):
    q=root_q(root_model(proposal['field'],g),d);gain=np.log2(q/d['q']);dg=doc_gains(gain,d);penalty=3+math.log2(5)
    return {'accepted':bool(proposal['field'] and gain.sum()>penalty and sum(v>0 for v in dg)>=4 and len(d['y'])>=16),
        'field':proposal['field'],'gain_vs_BASE':float(gain.sum()),'doc_gain_BASE':dg,'support':len(d['y']),'penalty_bits':penalty},q
def confirm(model,g,d,rootq):
    m=refit(model,g);q,b=tree_q(m,d);gain=np.log2(q/d['q']);rg=np.log2(q/rootq)
    dg=doc_gains(gain,d);rd=doc_gains(rg,d);support=np.bincount(b,minlength=len(m['counts']))
    penalty=descriptor(model)+math.log2(model['split_evaluations']+1)+math.log2(model['field_loss_evaluations']+1)
    accepted=bool('condition' in model['tree'] and min(support)>=16 and gain.sum()>penalty and rg.sum()>penalty
        and sum(v>0 for v in dg)>=4 and sum(v>0 for v in rd)>=4)
    pb=old.route(model['tree'],old.matrix_for(model,g['words']))
    return {'accepted':accepted,'gain_vs_BASE':float(gain.sum()),'gain_vs_ROOT_SELECT':float(rg.sum()),
        'doc_gain_BASE':dg,'doc_gain_ROOT_SELECT':rd,'leaf_PROP_support':np.bincount(pb,minlength=len(m['counts'])).tolist(),
        'leaf_CONF_support':support.tolist(),'penalty_bits':penalty}
def key(h,mode):
    hh=tuple(old.address(w,'TRUE') for w in h)
    return (hh[-1],) if mode=='SOURCE_FULL' else (hh[0],) if mode=='CONTEXT_FULL' else hh
def full_model(mode,d):
    book=defaultdict(Counter)
    for w,y in zip(d['words'],d['y']):book[key(w,mode)][int(y)]+=1
    return {'type':mode,'cells':[[k,sorted(v.items())] for k,v in sorted(book.items())]}
def full_q(model,d):
    book={tuple(tuple(tuple(x) for x in w) for w in k):dict(v) for k,v in model['cells']};compiled={};out=d['q'].copy()
    for i,w in enumerate(d['words']):
        kk=key(w,model['type'])
        if kk not in compiled:
            hist=book.get(kk,{});C=Counter();CV=Counter()
            for y,n in hist.items():C[y//588]+=n;CV[y//28]+=n
            compiled[kk]=(hist,C,CV,sum(hist.values()))
        hist,C,CV,N=compiled[kk]
        if not N:continue
        y=int(d['y'][i]);cc=y//588;cv=y//28;p0=d['parts'][i]
        p=[(C[cc]+64*p0[0])/(N+64),(CV[cv]+64*p0[1])/(C[cc]+64),(hist.get(y,0)+64*p0[2])/(CV[cv]+64)]
        out[i]=(d['base'][i,0]+d['base'][i,1]*math.prod(p))/2
    return out
def evaluate(rows,base,model,pool,source,wcounts):
    d=words_data(rows,base);dd=prepare(rows,d,pool,source,wcounts)
    out=base[:,0].copy();out[dd['active_idx']]=dd['active_sep'];out[dd['idx']]=dd['q']
    if model['type']=='BASE':return out
    q=root_q(model,dd) if model['type']=='ROOT' else tree_q(model,dd)[0] if model['type']=='TREE' else full_q(model,dd)
    out[dd['idx']]=q;return out
def synthetic(case):
    words=[('가','나'),('나','나')]*48;ys=[ord(x)-0xac00 for x in (('가','거') if case=='V' else ('가','각'))]*48
    y=np.array(ys,dtype=np.int64);doc=np.array([(i//2)%6 for i in range(96)]);base=np.tile([1/11172,1,1/19,1/399],(96,1))
    gt=np.bincount(doc*11172+y,minlength=6*11172).reshape(6,11172);view=gt.sum(0)[None]-gt
    cc=view.reshape(6,19,588).sum(2);cv=view.reshape(6,399,28).sum(2);tot=cc.sum(1)
    parts=np.column_stack([(cc[doc,y//588]+64/19)/(tot[doc]+64),(cv[doc,y//28]+64/21)/(cc[doc,y//588]+64),(view[doc,y]+64/28)/(cv[doc,y//28]+64)])
    d={'words':words,'y':y,'c':y//588,'cv':y//28,'doc':doc,'folds':6,'base':base,'parts':parts,'q':(base[:,0]+parts.prod(1))/2}
    fits={};pred=[]
    for mode in ('C_ONLY','JOINT'):
        m,mm=fit(words,d,'REL','TRUE',mode=='C_ONLY');fits[mode]=m
        b=old.route(m['tree'],mm);deployed=refit(m,d)
        # Dense priors use the full toy counts, preserving the same common hierarchy.
        grid=np.arange(11172);hist=gt.sum(0);C=hist.reshape(19,588).sum(1);CV=hist.reshape(399,28).sum(1)
        pp=np.column_stack([(C[grid//588]+64/19)/(C.sum()+64),(CV[grid//28]+64/21)/(C[grid//588]+64),(hist[grid]+64/28)/(CV[grid//28]+64)])
        bd={'words':[words[0]]*11172,'y':grid,'c':grid//588,'cv':grid//28,'parts':pp,'base':np.tile([1/11172,1,1/19,1/399],(11172,1)),'q':(1/11172+pp.prod(1))/2}
        pair=[]
        for w in words[:2]:
            bd['words']=[w]*11172;q,_=tree_q(deployed,bd);assert np.all(q>0) and abs(q.sum()-1)<1e-12;pair.append(q)
        if mode=='C_ONLY':assert np.max(np.abs(pair[0]-pair[1]))<1e-12
        else:assert b[0]!=b[1] and np.max(np.abs(pair[0]-pair[1]))>1e-6 and any(n['field']==FIELDS.index(case) for n in old.leaves(m['tree']))
        for f in range(1,4):assert np.array_equal(posterior(bd,f,np.zeros(SIZE[f],dtype=np.int64)),bd['q'])
        for f,radix in ((2,21),(3,28)):
            sparse=np.zeros(SIZE[f],dtype=np.int64);sparse[0]=1;qq=posterior(bd,f,sparse)
            empty=target(bd,f)//radix!=0;assert np.array_equal(qq[empty],bd['q'][empty])
        pred.append(pair)
    return {'case':case,'role_examples':96,'fits':fits,'distinct_Read_verified':True,'legal_support_and_mass':True,'zero_count_exact_BASE':True,'natural_quality':False},np.array(pred)
