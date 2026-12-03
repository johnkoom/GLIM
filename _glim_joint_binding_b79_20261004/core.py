import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_binding_partition_b77_20261004'
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
KINDS=['TRUE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','JAMO']
MASKS=[((1<<21)-1)<<37,((1<<14)-1)<<23,(1<<23)-1]
JM=[31<<10,31<<5,31]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def save(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def han(w):return bool(w) and all('가'<=x<='힣' for x in w)
def codebooks():
    true=np.array([int(encode_syllable(chr(0xac00+i)),2) for i in range(11172)],dtype=np.uint64)
    perm=np.random.default_rng(7901).permutation(11172);ids=np.arange(11172,dtype=np.uint64)
    jamo=(ids//588<<10)|((ids%588)//28<<5)|(ids%28)
    return dict(TRUE=true,SHUFFLE=true[perm],JAMO=jamo,permutation=perm)
def trace(records):
    out=[];raw=[];history=[];doc=None
    for r in records:
        if r['doc']!=doc:doc=r['doc'];raw=[];history=[]
        sources=history[-8:][::-1];assert [w for k,w in sources]==r['sources']
        out.append(dict(doc=doc,pos=r['pos'],query_words=[raw[-lag] if len(raw)>=lag else None for lag in (1,2,3)],query_chunks=[len(raw)-lag if len(raw)>=lag else -1 for lag in (1,2,3)],source_words=r['sources'],source_chunks=[k for k,w in sources]))
        if han(r['w']):history.append((len(raw),r['w']));history=history[-8:]
        raw.append(r['w'])
    return out
def programmes(kind):
    return [(lag,cf,sf,mask) for lag in range(3) for cf in range(3) for sf in range(3) for mask in ([1,2,4] if kind=='SINGLE_FIELD' else range(1,8))]
def frame_arrays(rows,book):
    cache={}
    def frames(w):
        if w in cache:return cache[w]
        if w is None or not han(w):value=([0,0,0],[False]*3)
        else:
            packed=0
            for char in w:packed=(packed<<58)|int(book[ord(char)-0xac00])
            shift=[58*(len(w)-1),0,58];valid=[True,True,len(w)>=3]
            value=([(packed>>s)&((1<<58)-1) if ok else 0 for s,ok in zip(shift,valid)],valid)
        cache[w]=value;return value
    n=len(rows);q=np.zeros((n,3,3),np.uint64);qv=np.zeros(q.shape,bool);s=np.zeros((n,8,3),np.uint64);sv=np.zeros(s.shape,bool);before=np.zeros((n,3,8),bool)
    for i,r in enumerate(rows):
        for lag,w in enumerate(r['query_words']):q[i,lag],qv[i,lag]=frames(w)
        for j,w in enumerate(r['source_words']):
            s[i,j],sv[i,j]=frames(w)
            for lag in range(3):before[i,lag,j]=r['source_chunks'][j]<r['query_chunks'][lag]
    return q,qv,s,sv,before
def matches(rows,books,kind):
    book=books['JAMO' if kind=='JAMO' else 'SHUFFLE' if kind=='SHUFFLE' else 'TRUE'];q,qv,s,sv,before=frame_arrays(rows,book);ps=programmes(kind)
    M=np.zeros((len(rows),len(ps),8),bool);E=np.zeros_like(M)
    for r,(lag,cf,sf,mask) in enumerate(ps):
        eligible=qv[:,lag,cf,None]&sv[:,:,sf]&before[:,lag,:];E[:,r,:]=eligible
        if kind=='TIME_ONLY':M[:,r,:]=eligible;continue
        if kind=='GLYPH':mask=7
        masks=JM if kind=='JAMO' else MASKS;native_mask=sum(masks[k] for k in range(3) if mask&(1<<k))
        M[:,r,:]=eligible&(((q[:,lag,cf,None]^s[:,:,sf])&np.uint64(native_mask))==0)
    return M,E
def swap_eligible(M,E):
    out=np.zeros_like(M);n=len(M)
    for r in range(M.shape[1]):
        e=E[:,r,:];count=e.sum(axis=1);rank=np.cumsum(e,axis=1)-1;order=np.argsort(~e,axis=1,kind='stable');reverse=np.maximum(count[:,None]-1-rank,0)
        ix=np.take_along_axis(order,reverse,axis=1);out[:,r,:]=np.take_along_axis(M[:,r,:],ix,axis=1)&e
    assert np.array_equal(M.sum(axis=2),out.sum(axis=2)) and not np.any(out&~E)
    return out
def common(records):
    model=next(m for m in read(OLD/'MODEL.json') if m['kind']=='COUNT_ROUTE');lookup={tuple(key):np.array(w) for key,w in zip(model['keys'],model['weights'])};prior=np.array(model['global']);p=np.array([lookup.get(tuple(r['countkey']),prior) for r in records]);valid=np.array([r['valid'] for r in records])
    p[:,0]+=(p[:,1:]*(~valid)).sum(axis=1);p[:,1:]*=valid
    assert np.allclose(p.sum(axis=1),1);return p
def distribution(pi,M,p):
    W=pi[1:].reshape(M.shape[1],8);bound=np.stack([M[:,:,j]@W[:,j] for j in range(8)],axis=1);fall=1-bound.sum(axis=1)
    assert np.all(fall>=-1e-13)
    theta=np.zeros_like(p);theta[:,0]=p[:,0];theta[:,1:]=p[:,1:]*fall[:,None]+p[:,1:].sum(axis=1)[:,None]*bound
    assert np.allclose(theta.sum(axis=1),1) and np.all(theta>=0);return theta
def scaled(L):
    maximum=L.max(axis=1);return np.exp(L-maximum[:,None]),maximum
def likelihood(pi,M,p,T):return (distribution(pi,M,p)*T).sum(axis=1)
def counts(pi,M,p,T):
    base=p[:,0]*T[:,0];mass=p[:,1:].sum(axis=1);root=(p*T).sum(axis=1);total=likelihood(pi,M,p,T);root_ratio=root/total;W=pi[1:].reshape(M.shape[1],8)
    ratios=np.stack([M[:,:,j].T@((base+mass*T[:,j+1]-root)/total) for j in range(8)],axis=1)+root_ratio.sum()
    responsibility=np.r_[pi[0]*root_ratio.sum(),(W*ratios).ravel()]
    assert np.min(responsibility)>-1e-9 and np.allclose(responsibility.sum(),len(p));return np.maximum(responsibility,0)
def fit(M,p,L,positive):
    selected=M[positive].astype(float);pp=p[positive];T,top=scaled(L[positive]);prior=np.r_[.5,np.full(M.shape[1]*8,.5/(M.shape[1]*8))];pi=prior.copy();traces=[]
    constant=float(np.log((p[~positive]*scaled(L[~positive])[0]).sum(axis=1)).sum()+scaled(L[~positive])[1].sum())
    for it in range(40):
        old=float(np.log(likelihood(pi,selected,pp,T)).sum()+top.sum()+constant+np.dot(prior,np.log(pi)))
        pi=(counts(pi,selected,pp,T)+prior)/(len(pp)+1)
        objective=float(np.log(likelihood(pi,selected,pp,T)).sum()+top.sum()+constant+np.dot(prior,np.log(pi)))
        assert objective>=old-1e-8
        traces.append(dict(iteration=it,objective=objective,previous_objective=old))
    return pi,traces
def score(theta,L):
    T,top=scaled(L);return top+np.log((theta*T).sum(axis=1))
