"""Current-word native-field conditional count predictor with a joint lexical prior."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import hashlib,importlib.util,json,math
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np

H=Path(__file__).resolve().parent;ROOT=H.parent
sp=importlib.util.spec_from_file_location('b114_parent',ROOT/'_glim_bounded_partition_b111_20261006'/'core.py')
parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
A=parent.A;B=parent.B;EOS=parent.EOS;START=parent.START
TAU=64.;GATE=.5;MODELS=['R','STATIC','TOKEN','TRUE','JAMO','SHUFFLE','DIRECT']
SEED=11401;MASK=(1<<23)-1;LN2=math.log(2)
WORDS_FIT=set();CODE=None;FIELDS=None

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,value):
    p=H/name;assert not p.exists()
    b=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    assert len(b)<=64*1024**2,'Actual JSON size cap'
    p.write_bytes(b)
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256']
def han(y):return 0xac00<=y<=0xd7a3
def make_codec():
    global CODE,FIELDS
    CODE=[int(parent.enc.encode_syllable(chr(y)),2) for y in range(0xac00,0xd7a4)]
    cv=[(CODE[c*588]>>37)&((1<<21)-1) for c in range(19)]
    vv=[(CODE[v*28]>>23)&((1<<14)-1) for v in range(21)]
    tv=[CODE[t]&MASK for t in range(28)]
    assert len(set(cv))==19 and len(set(vv))==21 and len(set(tv))==28
    ci={v:i for i,v in enumerate(cv)};vi={v:i for i,v in enumerate(vv)};ti={v:i for i,v in enumerate(tv)}
    FIELDS=[(ci[(code>>37)&((1<<21)-1)],vi[(code>>23)&((1<<14)-1)],ti[code&MASK]) for code in CODE]
    assert len(set(FIELDS))==11172
    return {'native58':CODE,'cho_values':cv,'jung_values':vv,'jong_values':tv,'legal_fields':FIELDS}

def documents():
    with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
        docs={d:list(map(int,z['y'][z['doc']==d])) for d in sorted(A|B)}
    assert all(ys[-1]==EOS and ys.count(EOS)==1 for ys in docs.values())
    assert sum(len(docs[d]) for d in A)==20694 and sum(len(docs[d]) for d in B)==24040
    return docs
def active(state):return bool(state[2]) and han(state[1])
def context(kind,last,perm):
    if kind=='STATIC':return 0
    if kind=='TOKEN':return CODE[last-0xac00]
    if kind=='JAMO':return (last-0xac00)%28
    if kind=='SHUFFLE':last=0xac00+perm[last-0xac00]
    assert kind in ['TRUE','SHUFFLE']
    return CODE[last-0xac00]&MASK

def compile_hist(hist):
    C=Counter();CV=Counter()
    for glyph,n in hist.items():
        c,v,t=FIELDS[glyph-0xac00];C[c]+=n;CV[c,v]+=n
    return {'N':sum(hist.values()),'C':dict(C),'CV':dict(CV),'glyph':dict(hist)}
def fit(docs,perm):
    tables={m:defaultdict(Counter) for m in MODELS if m not in ['R','DIRECT']};events=0
    for d in sorted(A):
        s=(START,START,(),())
        for y in docs[d]:
            if active(s) and han(y):
                events+=1
                for m in tables:tables[m][context(m,s[1],perm)][y]+=1
            s=parent.advance(s,y)
    compiled={m:{key:compile_hist(hist) for key,hist in groups.items()} for m,groups in tables.items()}
    return compiled,events
def model_json(models):
    return {m:[[int(key),[[int(y),int(n)] for y,n in sorted(table['glyph'].items())]] for key,table in sorted(groups.items())] for m,groups in models.items()}
def model_unjson(models):return {m:{key:compile_hist(dict(hist)) for key,hist in groups} for m,groups in models.items()}

def prepare_parent(tables):
    projected={}
    for name,groups in tables.items():
        out={}
        for key,(counts,N) in groups.items():
            C=Counter();CV=Counter();nh=0
            for y,n in counts.items():
                if han(y):
                    c,v,t=FIELDS[y-0xac00];C[c]+=n;CV[c,v]+=n;nh+=n
            out[key]=(counts,N,nh,dict(C),dict(CV))
        projected[name]=out
    return projected
def prior(projected,s,y):
    # Joint lexical probability and exact Han/C/CV marginal masses.
    c,v,t=FIELDS[y-0xac00] if han(y) else (0,0,0)
    q=parent.UNIFORM;mh=11172*q;mc=588*q;mcv=28*q;enabled=parent.state_active(s)
    for name,a in parent.LAYERS:
        if name in ['u','RECENT'] and not enabled:continue
        counts,N,nh,C,CV=projected[name].get(parent.state_key(s,name),({},0,0,{},{}))
        q=(counts.get(y,0)+a*q)/(N+a)
        mh=(nh+a*mh)/(N+a);mc=(C.get(c,0)+a*mc)/(N+a);mcv=(CV.get((c,v),0)+a*mcv)/(N+a)
    return q,mh,mc,mcv
def structured(table,y,base):
    q,mh,mc,mcv=base
    if not table or table['N']==0:return q
    c,v,t=FIELDS[y-0xac00];nc=table['C'].get(c,0);ncv=table['CV'].get((c,v),0);ng=table['glyph'].get(y,0)
    pc=(nc+TAU*mc/mh)/(table['N']+TAU)
    pv=(ncv+TAU*mcv/mc)/(nc+TAU)
    pt=(ng+TAU*q/mcv)/(ncv+TAU)
    return mh*pc*pv*pt
def predict(models,projected,state,y,perm):
    base=prior(projected,state,y);r=base[0]
    if not active(state) or not han(y):return [r]*len(MODELS)
    out=[r]
    for m in MODELS[1:]:
        if m=='DIRECT':
            table=models['TRUE'].get(context('TRUE',state[1],perm))
            p=(base[1]*table['glyph'].get(y,0)+TAU*r)/(table['N']+TAU) if table else r
        else:p=structured(models[m].get(context(m,state[1],perm)),y,base)
        out.append((1-GATE)*r+GATE*p)
    return out
def finite_fixture():
    counts={(0,0):100,(1,1):100};probs=[]
    for c,v in [(0,0),(0,1),(1,0),(1,1)]:
        nc=100;pc=(nc+64*.5)/(200+64);pv=(counts.get((c,v),0)+64*.5)/(nc+64)
        probs.append(pc*pv)
    assert abs(sum(probs)-1)<1e-15 and probs[0]>.25 and probs[1]<.25
    return {'joint_chain':probs,'independent_marginals':[.25]*4,'scope':'Algebra fixture only; not natural quality.'}
def scores(prob,docs,meta):
    bits=-np.log2(prob);total=bits.sum(axis=0);n=len(prob)
    bydoc={d:bits[[i for i,r in enumerate(meta) if r['doc']==d]].sum(axis=0).tolist() for d in sorted(B)}
    novel=[i for i,r in enumerate(meta) if r['new_word']];act=[i for i,r in enumerate(meta) if r['active']]
    groups={name:{'symbols':len(ix),'bits':bits[ix].sum(axis=0).tolist()} for name,ix in [('new_word',novel),('active',act)]}
    true=MODELS.index('TRUE');refs=[MODELS.index(m) for m in ['R','STATIC','TOKEN','SHUFFLE','DIRECT']]
    doc=np.array([bydoc[d] for d in sorted(B)]);rng=np.random.default_rng(11402)
    sums=doc[rng.integers(0,len(B),size=(2000,len(B)))].sum(axis=1)
    strongest=sums[:,refs].min(axis=1)-sums[:,true]
    ci=np.quantile(strongest,[.025,.975]).tolist()
    gate=all((total[i]-total[true])/n>=.002 for i in refs) and ci[0]>0
    return {'models':MODELS,'symbols':n,'bits':total.tolist(),'bpc':(total/n).tolist(),'doc_bits':bydoc,
            'groups':groups,'true_vs_R_gain_bits':float(total[0]-total[true]),'strongest_doc_ci':ci,'quality_gate':bool(gate)}
