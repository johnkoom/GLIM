"""Frozen conditional experts with causal credit at each legal output node."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;P=ROOT/'_glim_conditional_fields_b114_20261006'
sp=importlib.util.spec_from_file_location('b117_chain',P/'core.py')
chain=importlib.util.module_from_spec(sp);sp.loader.exec_module(chain)
NAMES=['R','FIXED_JOINT','FIXED_FIELD','JOINT_TRUE','NODE_GLOBAL','NODE_TRUE','NODE_STATIC','NODE_TOKEN','NODE_SHUF','NODE_JAMO']
KINDS=['TRUE','TRUE','STATIC','TOKEN','SHUFFLE','JAMO'];NODE_NAMES=NAMES[4:];REFS=[0,1,2,3,4,6,7,8]
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
    p=H/n;assert not p.exists(),str(p);b=(json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    assert len(b)<=64*1024**2;p.write_bytes(b)
def verify():
    for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
def frozen():
    codec=chain.make_codec();assert json.loads(json.dumps(codec))==load(P/'CODEC.json')
    for n,h in load(P/'MODEL_FREEZE.json').items():assert sha(P/(n+'.json'))==h
    tables=chain.parent.parent_unjson(load(P/'PARENT.json'))
    return chain.model_unjson(load(P/'MODEL.json')),chain.prepare_parent(tables),load(P/'PERMUTATION.json'),codec
def weight(row):
    x=row[1]-row[0]
    if x>=0:return 1/(1+math.exp(-x))
    e=math.exp(x);return e/(1+e)
def parts(table,y,base):
    r,h,a,b=base;rp=(a/h,b/a,r/b)
    if not table:return rp,rp
    c,v,t=chain.FIELDS[y-0xac00];nc=table['C'].get(c,0);ncv=table['CV'].get((c,v),0)
    return rp,((nc+64*rp[0])/(table['N']+64),(ncv+64*rp[1])/(nc+64),(table['glyph'].get(y,0)+64*rp[2])/(ncv+64))
def keys(ctx,y):
    c,v,t=chain.FIELDS[y-0xac00]
    return [(ctx,0),(ctx,1,c),(ctx,2,c,v)]
def credit(book,key,r,s,q):
    row=book.setdefault(key,[0.,0.,0.,0])
    row[0]+=math.log(r);row[1]+=math.log(s);row[2]-=math.log2(q);row[3]+=1
def predict(models,projected,state,y,perm,books):
    base=chain.prior(projected,state,y);r,h,a,b=base
    if not chain.active(state) or not chain.han(y):return [r]*10,[]
    truectx=chain.context('TRUE',state[1],perm);rp,st=parts(models['TRUE'].get(truectx),y,base)
    sy=h*math.prod(st);gj=weight(books['JOINT_TRUE'].get((truectx,),[0.,0.]))
    qj=(1-gj)*r+gj*sy
    out=[r,(r+sy)/2,h*math.prod((u+v)/2 for u,v in zip(rp,st)),qj]
    ticket=[('JOINT_TRUE',(truectx,),r,sy,qj)]
    for name,kind in zip(NODE_NAMES,KINDS):
        ctx=chain.context(kind,state[1],perm);ks=keys(0 if name=='NODE_GLOBAL' else ctx,y)
        rr,ss=parts(models[kind].get(ctx),y,base);pp=[]
        for key,pr,ps in zip(ks,rr,ss):
            g=weight(books[name].get(key,[0.,0.]));q=(1-g)*pr+g*ps;pp.append(q)
            ticket.append((name,key,pr,ps,q))
        out.append(h*math.prod(pp))
    assert all(0<p<=1 for p in out)
    return out,ticket
def observe(books,ticket):
    for name,key,r,s,q in ticket:credit(books[name],key,r,s,q)
def dump_books(books):return {name:[[list(k),v] for k,v in sorted(b.items())] for name,b in books.items()}
def restore_books(raw):return {name:{tuple(k):v[:] for k,v in rows} for name,rows in raw.items()}
def score(prob,doc):
    bits=-np.log2(prob);total=bits.sum(axis=0);ids=sorted(set(map(int,doc)))
    bydoc={str(d):bits[doc==d].sum(axis=0).tolist() for d in ids};db=np.array(list(bydoc.values()))
    rng=np.random.default_rng(11702);boot=db[rng.integers(0,len(ids),size=(2000,len(ids)))].sum(axis=1)
    ci=np.quantile(boot[:,REFS].min(axis=1)-boot[:,5],[.025,.975]).tolist()
    gains=(total[REFS]-total[5])/len(prob);gate=bool(np.all(gains>=.002) and ci[0]>0)
    return {'models':NAMES,'symbols':len(prob),'bits':total.tolist(),'bpc':(total/len(prob)).tolist(),
            'doc_bits':bydoc,'reference_indices':REFS,'node_true_vs_reference_bpc':gains.tolist(),
            'strongest_doc_ci':ci,'quality_gate':gate,'independent_final_test':False,
            'status':'LIMITED_NODE_CREDIT_DEVELOPMENT_GAIN' if gate else 'NO_GAIN_IN_NODE_CREDIT_SCOPE'}
