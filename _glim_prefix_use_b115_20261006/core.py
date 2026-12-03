"""Document-excluded prefix support and convex mixture credit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import gc,hashlib,importlib.util,json,math,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent;ROOT=H.parent
spec=importlib.util.spec_from_file_location('b115_chain',ROOT/'_glim_conditional_fields_b114_20261006'/'core.py')
chain=importlib.util.module_from_spec(spec);spec.loader.exec_module(chain)
parent=chain.parent;A=chain.A;B=chain.B;EOS=chain.EOS;START=chain.START
NAMES=['R','FIXED','GLOBAL','SUPPORT'];FIT_RECORDS=[];INVERSE=None
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
    p=H/n;assert not p.exists(),str(p)
    b=(json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode('utf-8');assert len(b)<=64*1024**2
    p.write_bytes(b)
def verify():
    for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
def initialize():
    global INVERSE
    codec=chain.make_codec();INVERSE={v:chr(0xac00+i) for i,v in enumerate(chain.CODE)}
    return codec
def textword(w):return ''.join(INVERSE[v] if t=='G' else chr(v) for t,v in w)
def normalized_digest(tables,hist,support):
    rr={}
    for name,groups in tables.items():
        rows=[]
        for k,(counts,n) in groups.items():
            key=textword(k) if name=='u' else [textword(w) for w in k] if name=='RECENT' else list(k)
            rows.append([key,sorted(counts.items()),n])
        rr[name]=sorted(rows,key=lambda row:json.dumps(row[0],ensure_ascii=False))
    value={'R':rr,'S':[[k,sorted(v.items())] for k,v in sorted(hist.items())],
           'support':sorted([[textword(k),n] for k,n in support.items()])}
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()
def folds(ids):return [sorted(ids)[i::3] for i in range(3)]
def bucket(n):return 0 if n==0 else 1 if n<4 else 2 if n<16 else 3
def bins(rows):return np.where(rows[:,4]==0,0,np.where(rows[:,4]<4,1,np.where(rows[:,4]<16,2,3)))
def fit_base(docs,ids,label):
    started=time.perf_counter();tables=parent.parent_fit(docs,set(ids));hist=defaultdict(Counter);support=Counter();events=0
    for d in sorted(ids):
        state=(START,START,(),())
        for y in docs[d]:
            if chain.active(state):
                support[parent.word(''.join(state[2]))]+=1
                if chain.han(y):
                    hist[chain.CODE[state[1]-0xac00]&chain.MASK][y]+=1;events+=1
            state=parent.advance(state,y)
    digest=normalized_digest(tables,hist,support)
    compiled={key:chain.compile_hist(value) for key,value in hist.items()}
    projected=chain.prepare_parent(tables)
    FIT_RECORDS.append({'label':label,'fit_doc_ids':sorted(ids),'symbols':sum(len(docs[d]) for d in ids),
                        'active_han':events,'digest':digest,'fit_seconds':time.perf_counter()-started})
    return tables,compiled,support,projected
def rows_for(docs,ids,base):
    tables,compiled,support,projected=base;out=[]
    for d in sorted(ids):
        state=(START,START,(),())
        for pos,y in enumerate(docs[d]):
            pr=chain.prior(projected,state,y);r=pr[0];s=r;n=0
            if chain.active(state):
                n=support.get(parent.word(''.join(state[2])),0)
                if chain.han(y):s=chain.structured(compiled.get(chain.CODE[state[1]-0xac00]&chain.MASK),y,pr)
            assert 0<r<=1 and 0<s<=1
            out.append([d,pos,r,s,n]);state=parent.advance(state,y)
    return np.asarray(out,dtype=np.float64)
def optimum(rows,fallback=.5):
    if len(rows)==0 or np.all(rows[:,2]==rows[:,3]):return float(fallback)
    r=rows[:,2];s=rows[:,3];delta=s-r
    def deriv(g):return float(-np.sum(delta/((1-g)*r+g*s))/math.log(2))
    if deriv(0)>=0:return 0.
    if deriv(1)<=0:return 1.
    lo,hi=0.,1.
    for _ in range(64):
        mid=(lo+hi)/2
        if deriv(mid)>0:hi=mid
        else:lo=mid
    return (lo+hi)/2
def fit_gate(rows):
    g=optimum(rows);ix=bins(rows)
    return {'global':g,'support':[optimum(rows[ix==i],g) for i in range(4)],
            'bin_rows':[int(np.sum(ix==i)) for i in range(4)],'training_symbols':len(rows)}
def mix(rows,gate):
    r,s=rows[:,2],rows[:,3];g=np.asarray(gate['support'])[bins(rows)]
    q=np.column_stack([r,(r+s)/2,(1-gate['global'])*r+gate['global']*s,(1-g)*r+g*s])
    q[r==s]=r[r==s,None]
    assert np.all(q>0) and np.all(q<=1)
    return q
def score(rows,prob):
    bits=-np.log2(prob);total=bits.sum(axis=0);ids=sorted(set(map(int,rows[:,0])))
    doc={str(d):bits[rows[:,0]==d].sum(axis=0).tolist() for d in ids};db=np.asarray(list(doc.values()))
    rng=np.random.default_rng(11502);sums=db[rng.integers(0,len(ids),size=(2000,len(ids)))].sum(axis=1)
    strongest=sums[:,:3].min(axis=1)-sums[:,3];ci=np.quantile(strongest,[.025,.975]).tolist()
    gains=(total[:3]-total[3])/len(rows);passed=bool(np.all(gains>=.002) and ci[0]>0)
    groups={str(i):{'symbols':int(np.sum(bins(rows)==i)),'bits':bits[bins(rows)==i].sum(axis=0).tolist()} for i in range(4)}
    return {'models':NAMES,'symbols':len(rows),'bits':total.tolist(),'bpc':(total/len(rows)).tolist(),
            'support_vs_reference_bpc':gains.tolist(),'doc_bits':doc,'support_bins':groups,
            'strongest_doc_ci':ci,'quality_gate':passed}
