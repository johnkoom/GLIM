"""Conditional exchange response learning with a frozen legal glyph baseline."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
spec=importlib.util.spec_from_file_location('fixed142',ROOT/'_glim_conditional_fields_b114_20261006'/'core.py')
fixed=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixed)
P=fixed.parent;A=P.A;B=P.B;EOS=P.EOS;START=P.START
FAMILIES=['CONDITIONAL_TRUE','CONDITIONAL_SHUFFLE','CONDITIONAL_JAMO','CONTEXT_ONLY','SOURCE_ONLY','ADDITIVE','RAW_LIKELIHOOD']
ARMS=['FIXED']+FAMILIES;RIDGE=4.;TAU=64.;SEED=20261008
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
    p=H/n;assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
def codec():
    c=load(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
    fixed.CODE=c['native58'];fixed.FIELDS=[tuple(x) for x in c['legal_fields']]
    return c
def documents(ids):
    with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz',allow_pickle=False) as z:
        return {d:list(map(int,z['y'][z['doc']==d])) for d in sorted(ids)}
def legal_baseline():
    raw=load(ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json')
    tables=P.parent_unjson(raw);del raw
    proj=fixed.prepare_parent(tables);del tables
    saved=load(ROOT/'_glim_conditional_fields_b114_20261006'/'MODEL.json')
    groups=fixed.model_unjson({'TRUE':saved['TRUE']})['TRUE'];del saved
    return proj,groups
def eligible(s):return fixed.active(s) and bool(s[3]) and bool(s[3][-1]) and fixed.han(ord(s[3][-1][-1]))
def source_context(s):return s[1],ord(s[3][-1][-1])
def vector_prior(projected,s):
    mh=11172*P.UNIFORM;mc=np.full(19,588*P.UNIFORM)
    for name,a in P.LAYERS:
        if name in ('u','RECENT') and not P.state_active(s):continue
        _,N,nh,C,_=projected[name].get(P.state_key(s,name),({},0,0,{},{}))
        mc=(np.array([C.get(k,0) for k in range(19)])+a*mc)/(N+a);mh=(nh+a*mh)/(N+a)
    return mh,mc
def p0_C(projected,groups,s):
    mh,mc=vector_prior(projected,s)
    t=groups.get(fixed.CODE[s[1]-0xac00]&fixed.MASK)
    if not t:return mc/mh
    return (np.array([t['C'].get(k,0) for k in range(19)])+TAU*mc/mh)/(t['N']+TAU)
def rep_codes(c):
    idx=np.arange(11172,dtype=np.uint64)
    return {'TRUE':np.array(c['native58'],dtype=np.uint64),
       'SHUFFLE':np.array(c['native58'],dtype=np.uint64)[np.random.default_rng(SEED).permutation(11172)],
       'JAMO':((idx//588)<<10)|(((idx//28)%21)<<5)|(idx%28)}
def bit_rows(meta,codes,width):
    a=np.asarray(meta,dtype=np.int32);bits=np.arange(width,dtype=np.uint64)
    return ((codes[a[:,2]-0xac00,None]>>bits)&1).astype(np.int8),((codes[a[:,3]-0xac00,None]>>bits)&1).astype(np.int8)
def unique_bits(rows):
    seen=set();out=[]
    for b in range(rows.shape[1]):
        v=rows[:,b];n=int(v.sum())
        if n==0 or n==len(v):continue
        key=min(np.packbits(v).tobytes(),np.packbits(1-v).tobytes())
        if key not in seen:seen.add(key);out.append(b)
    return out
def shortlist(z,q,pairs):
    iz=unique_bits(z);iq=unique_bits(q);out=[]
    for sb in iz:
        for cb in iq:
            diff=q[pairs[:,0],cb]!=q[pairs[:,1],cb];src=z[pairs[:,0],sb]
            n=[int(np.count_nonzero(diff&(src==v))) for v in (0,1)]
            if min(n):out.append({'source_bit':sb,'context_bit':cb,'input_changed_pairs':n})
    return sorted(out,key=lambda r:(-min(r['input_changed_pairs']),-sum(r['input_changed_pairs']),r['source_bit'],r['context_bit']))[:8]
def graph_projection(z,q,y,pairs,G):
    maps=[];projection=np.zeros((G*19,G*19));ranks=[]
    for g in range(G):
        adjacency=[set() for _ in range(19)]
        for i,j in pairs:
            if int(z[i])==g and q[i]!=q[j] and y[i]!=y[j]:adjacency[y[i]].add(int(y[j]));adjacency[y[j]].add(int(y[i]))
        unseen=set(range(19));components=[]
        while unseen:
            todo=[min(unseen)];v=set()
            while todo:
                a=todo.pop()
                if a not in v:v.add(a);todo.extend(adjacency[a]-v)
            unseen-=v;comp=sorted(v);components.append(comp)
            ix=np.array(comp)+19*g;projection[np.ix_(ix,ix)]=np.eye(len(comp))-np.ones((len(comp),len(comp)))/len(comp)
        maps.append(components);ranks.append(19-len(components))
    return projection,maps,ranks
def conditional_fun(p0,y,pairs,z,q,G):
    i,j=pairs.T;keep=y[i]!=y[j];i=i[keep];j=j[keep]
    ci=y[i];cj=y[j];groups=z[i].astype(int);x=(q[i]-q[j]).astype(float)
    offset=np.log(p0[i,ci])+np.log(p0[j,cj])-np.log(p0[i,cj])-np.log(p0[j,ci])
    left=groups*19+ci;right=groups*19+cj;size=G*19
    def fn(v,derivatives=True):
        t=offset+x*(v[left]-v[right]);p=1/(1+np.exp(np.clip(t,-700,700)))
        objective=float(np.logaddexp(0,-t).sum()+.5*RIDGE*(v@v))
        if not derivatives:return objective,None,None
        grad=RIDGE*v+np.bincount(left,weights=-x*p,minlength=size)+np.bincount(right,weights=x*p,minlength=size)
        weight=x*x*p*(1-p);hess=np.eye(size)*RIDGE
        np.add.at(hess,(left,left),weight);np.add.at(hess,(right,right),weight)
        np.add.at(hess,(left,right),-weight);np.add.at(hess,(right,left),-weight)
        return objective,grad,hess
    return fn,{'full_pairs':len(pairs),'distinct_output_pairs':len(i),'baseline_objective':float(np.logaddexp(0,-offset).sum())}
def raw_fun(p0,y,X,projection):
    N=len(y);G=X.shape[1];size=19*G;logp=np.log(p0);eye=np.eye(19)[y]
    def fn(v,derivatives=True):
        w=(projection@v).reshape(G,19);logits=logp+X@w
        maximum=logits.max(axis=1);e=np.exp(logits-maximum[:,None]);den=e.sum(axis=1);p=e/den[:,None]
        objective=float((maximum+np.log(den)-logits[np.arange(N),y]).sum()+.5*RIDGE*(v@v))
        if not derivatives:return objective,None,None
        gradient=projection@(X.T@(p-eye)).ravel()+RIDGE*v
        hess=np.empty((size,size))
        for a in range(G):
            for b in range(G):
                weight=X[:,a]*X[:,b];block=np.diag(weight@p)-(p*weight[:,None]).T@p
                hess[a*19:(a+1)*19,b*19:(b+1)*19]=block
        hess=projection@hess@projection+np.eye(size)*RIDGE
        return objective,gradient,hess
    return fn
def fit(fn,size,projection):
    v=np.zeros(size);steps=0
    for steps in range(80):
        val,g,h=fn(v)
        if np.max(np.abs(g))<1e-7:break
        d=np.linalg.solve(h,g)
        for half in range(20):
            rate=2.**(-half);new=v-rate*d
            if fn(new,False)[0]<=val-1e-4*rate*(g@d)+1e-12:v=new;break
        else:raise AssertionError('Line search failed')
    val,g,h=fn(v);assert np.max(np.abs(g))<=1e-5
    coeff=projection@v
    return {'coefficient':coeff.reshape(-1,19).tolist(),'objective':val,'gradient_max':float(np.max(np.abs(g))),
       'hessian_min':float(np.linalg.eigvalsh(h)[0]),'iterations':steps,'projection_residual':float(np.max(np.abs(v-coeff)))}
def shift(model,z,q):
    w=np.asarray(model['coefficient'])
    family=model['family']
    if family=='CONTEXT_ONLY':return (q-.5)*w[0]
    if family=='SOURCE_ONLY':return w[z]
    if family=='ADDITIVE':return (z-.5)*w[0]+(q-.5)*w[1]
    return (q-.5)*w[z]
def evaluate(model,p0,z,q):
    a=np.log(p0)+shift(model,z,q);a-=a.max();p=np.exp(a);return p/p.sum()
def code_bits(model,source,context,reps):
    rep=reps[model['representation']]
    return int((int(rep[source-0xac00])>>model['source_bit'])&1),int((int(rep[context-0xac00])>>model['context_bit'])&1)
def equivalent_jamo_bit(book,glyph,bit):
    i=glyph-0xac00;jamo=((i//588)<<10)|(((i//28)%21)<<5)|(i%28)
    if bit<23:return (book['jong_values'][jamo&31]>>bit)&1
    if bit<37:return (book['jung_values'][(jamo>>5)&31]>>(bit-23))&1
    return (book['cho_values'][jamo>>10]>>(bit-37))&1
