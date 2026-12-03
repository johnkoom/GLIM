import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys,math
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'_glim_natural_transport_b71_20261003'
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
EOS=0x110000
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def han(w):return bool(w) and all(0xac00<=ord(c)<=0xd7a3 for c in w)
def chunks(t):
    start=0
    for i,c in enumerate(t):
        if c.isspace():yield start,t[start:i],ord(c);start=i+1
    yield start,t[start:],EOS
def rgs(values):
    labels={};out=[]
    for w in values:
        if w not in labels:labels[w]=len(labels)
        out.append(labels[w])
    return tuple(out)
def countkey(values):return tuple(values.count(w) for w in values)
def make(docs,ids,rowdoc,y,p,boundary=None,known=None):
    ids=sorted(ids);records=[];codec={};bcounts=Counter();allwords=set();offset=0
    nativekeys=[];tokenkeys=[]
    for di in ids:
        text='\n'.join(docs[di]['forms']);take=np.flatnonzero(rowdoc==di)
        assert len(take)==len(text)+1 and np.array_equal(y[take],np.asarray([ord(c) for c in text]+[EOS]))
        assert np.all(np.diff(take)==1)
        logp=np.log(p[take]);history=[]
        for pos,w,d in chunks(text):
            sources=list(reversed(history[-8:]));words=[x[0] for x in sources];codes=[x[1] for x in sources]
            nativekey=rgs(list(reversed(codes)));tokenkey=rgs(list(reversed(words)));assert nativekey==tokenkey
            valid=np.asarray([True]*len(sources)+[False]*(8-len(sources)))
            hit=np.asarray([w==x for x in words]+[False]*(8-len(sources)))
            lp=float(logp[pos:pos+len(w)+1].sum())
            records.append(dict(doc=di,pos=pos,w=w,d=d,sources=words,key=nativekey,countkey=countkey(list(reversed(words))),lp=lp,valid=valid,hit=hit))
            bcounts[d]+=1
            if han(w):
                if w not in codec:codec[w]=tuple(int(encode_syllable(c),2) for c in w)
                history.append((w,codec[w]));allwords.add(w)
        offset+=len(take)
    assert offset==len(y)
    if boundary is None:
        universe=[i for i in range(EOS) if not 0xd800<=i<=0xdfff and chr(i).isspace()]+[EOS]
        boundary={i:(bcounts[i]+1)/(sum(bcounts.values())+len(universe)) for i in universe}
    assert abs(sum(boundary.values())-1)<1e-12
    L=np.empty((len(records),9));base=np.asarray([r['lp'] for r in records]);L[:,0]=base
    for j,r in enumerate(records):
        for k in range(8):L[j,k+1]=base[j] if not r['valid'][k] else math.log(boundary[r['d']]) if r['hit'][k] else -np.inf
        r['unseen_pool']=known is not None and any(w not in known for w in r['sources'])
        r['unseen_hit']=known is not None and bool(r['hit'].any()) and r['w'] not in known
    return records,L,boundary,allwords
def posterior(L,W):
    score=L+np.log(W);maximum=np.max(score,axis=1);z=np.exp(score-maximum[:,None]);mass=z.sum(axis=1)
    return z/mass[:,None],maximum+np.log(mass)
def globalfit(L,freq=False):
    w=np.ones(9)/9
    for i in range(40):
        resp,ll=posterior(L,w)
        if freq:
            g=(resp[:,0].sum()+.5)/(len(L)+1);w=np.asarray([g]+[(1-g)/8]*8)
        else:w=(resp.sum(axis=0)+1/9)/(len(L)+1)
    return w
def localfit(L,keys,prior):
    unique=sorted(set(keys));ix={k:i for i,k in enumerate(unique)};groups=np.asarray([ix[k] for k in keys]);N=np.bincount(groups,minlength=len(unique));w=np.tile(prior,(len(unique),1))
    for iteration in range(40):
        resp,_=posterior(L,w[groups]);sums=np.zeros_like(w);np.add.at(sums,groups,resp);w=(sums+64*prior)/(N[:,None]+64)
    return unique,w
def weights(model,records):
    prior=np.asarray(model['global']);kind=model['kind']
    if kind in ('GLOBAL','FREQ'):return np.tile(prior,(len(records),1))
    lookup={tuple(k):np.asarray(v) for k,v in zip(model['keys'],model['weights'])}
    field='key' if kind=='RGS' else 'countkey'
    return np.asarray([lookup.get(tuple(r[field]),prior) for r in records])
def fitting(L,records):
    prior=globalfit(L);freq=globalfit(L,True);models=[dict(kind='GLOBAL',global_=prior),dict(kind='FREQ',global_=freq)]
    models=[{'kind':m['kind'],'global':m['global_'].tolist()} for m in models]
    for kind,field in [('COUNT_ROUTE','countkey'),('RGS','key')]:
        keys,w=localfit(L,[r[field] for r in records],prior);models.append(dict(kind=kind,global_=prior.tolist(),keys=keys,weights=w.tolist()))
        models[-1]['global']=models[-1].pop('global_')
    return models
def serial(records):
    return [{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in r.items()} for r in records]
