"""Independent Unicode roles, count credit, exhaustive depth-two replay."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,importlib.util,json,math,time
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_parent_excluded_credit_b128_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for item in load(H/'LOCK.json')['files']:assert sha(item['path'])==item['sha256'],item['path']
    for supplement_path in sorted(H.glob('LOCK_SUPPLEMENT_*.json')):
        supplement=load(supplement_path);assert sha(H/'LOCK.json')==supplement['original_lock_sha256']
        for item in supplement['files']:assert sha(item['path'])==item['sha256'],item['path']
verify();tick=time.perf_counter();assert not (H/'AUDIT.json').exists()
spec=importlib.util.spec_from_file_location('b134_independent_unicode',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
spec=importlib.util.spec_from_file_location('b134_encoding_only',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc)
codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json');perm=load(ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
assert sorted(perm)==list(range(11172))
for z,code in enumerate(codec['native58']):
    assert int(enc.encode_syllable(chr(0xac00+z)),2)==code
    a,v,t=ref.fields(0xac00+z)
    assert code==(codec['cho_values'][a]<<37)|(codec['jung_values'][v]<<23)|codec['jong_values'][t]
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88];A=PROP+CONF
B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
ARMS=['ROOT','SOURCE','CONTEXT','PAIR','LEX_TRUE','ABS_TRUE','REL_TRUE','REL_SHUFFLE','REL_JAMO'];SEARCH=ARMS[4:]
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in A}
assert sum(map(len,(docs[d] for d in A)))==20694
def records(ids):
    out=[]
    for doc in sorted(ids):
        recent=[];state=(ref.START,ref.START,'',())
        for pos,y in enumerate(docs[doc]):
            out.append((doc,pos,y,tuple(recent),state,not bool(state[2])))
            if ref.han(y):recent=(recent+[y])[-2:]
            state=ref.advance(state,y)
    return out
inverse={v:chr(0xac00+i) for i,v in enumerate(codec['native58'])}
def literal(address):return ''.join(inverse[v] if tag=='G' else chr(v) for tag,v in address)
parent_groups=parent_count=0
def parent_fit(ids,path):
    global parent_groups,parent_count
    raw={name:defaultdict(Counter) for name,tau in ref.LAYERS}
    for doc in sorted(ids):
        state=(ref.START,ref.START,'',())
        for y in docs[doc]:
            for name,tau in ref.LAYERS:
                if name in ('u','RECENT') and not ref.enabled(state):continue
                raw[name][ref.key(state,name)][y]+=1
            state=ref.advance(state,y)
    saved=load(path)
    for name,tau in ref.LAYERS:
        decoded={}
        for key,hist,n in saved[name]:
            key=tuple(key) if name in ('U','c1','c2') else literal(key) if name=='u' else tuple(literal(w) for w in key)
            assert key not in decoded and sum(v for y,v in hist)==n
            decoded[key]=dict(hist)
        assert decoded=={key:dict(hist) for key,hist in raw[name].items()},(str(path),name)
    del saved
    parent_groups+=sum(len(groups) for groups in raw.values());parent_count+=1
    out={}
    for name,groups in raw.items():
        out[name]={}
        for key,hist in groups.items():
            _,nh,C,CV=ref.stats({y:n for y,n in hist.items() if ref.han(y)})
            out[name][key]=(dict(hist),sum(hist.values()),nh,C,CV)
    return out
def books(rows):
    ids=sorted({r[0] for r in rows});source={d:[Counter() for _ in range(28)] for d in ids};glyph={d:Counter() for d in ids}
    for r in rows:
        if len(r[3])==2 and ref.han(r[2]):
            source[r[0]][(r[3][-1]-0xac00)%28][(r[2]-0xac00)//588]+=1;glyph[r[0]][r[2]]+=1
    return source,glyph
def preparation(rows,base,source,glyph,loo=False):
    ids=sorted({r[0] for r in rows});active=np.array([i for i,r in enumerate(rows) if len(r[3])==2 and ref.han(r[2])],dtype=np.int64)
    chosen=[rows[i] for i in active];doc=np.array([ids.index(r[0]) for r in chosen],dtype=np.int64)
    C=np.array([(r[2]-0xac00)//588 for r in chosen],dtype=np.int64);src=np.array([(r[3][-1]-0xac00)%28 for r in chosen],dtype=np.int64)
    view=[];pool=[]
    for held in ids if loo else [None]:
        fit=[d for d in sorted(source) if not loo or d!=held]
        view.append([[sum(source[d][s].get(c,0) for d in fit) for c in range(19)] for s in range(28)])
        pool.append(ref.stats(sum((glyph[d] for d in fit),Counter())))
    view=np.array(view);vd=doc if loo else np.zeros(len(chosen),dtype=np.int64);bb=base[active]
    parts=np.array([ref.conditional(pool[int(k)],r[2],tuple(b))[1] for r,b,k in zip(chosen,bb,vd)])
    n=view.sum(2)[vd,src];num=view[vd,src,C];pc=np.where(n>0,(num+64*bb[:,2]/bb[:,1])/(n+64),parts[:,0])
    sep=(bb[:,0]+bb[:,1]*pc*parts[:,1]*parts[:,2])/2
    e=np.array([i for i,r in enumerate(chosen) if r[5] and len(r[4][3])==2 and all(r[4][3])],dtype=np.int64)
    return {'idx':active,'eligible':e,'base':bb,'c':C,'doc':doc,'folds':len(ids),'docs':ids,'tail':parts[:,1]*parts[:,2],
        'sep':sep,'parts':parts,'y':np.array([r[2]-0xac00 for r in chosen]),'cv':np.array([(r[2]-0xac00)//28 for r in chosen]),'words':[tuple(chosen[i][4][3]) for i in e]}
def reduced(d):
    e=d['eligible'];return {**{k:d[k][e] for k in ('base','c','doc','tail','sep')},'folds':d['folds'],'words':d['words']}
@lru_cache(maxsize=20000)
def edge_field(word,edge,field,kind):
    if not word:return None
    y=ord(word[0 if edge=='FIRST' else -1])
    if not ref.han(y):return None
    if kind=='SHUFFLE':y=0xac00+perm[y-0xac00]
    return ref.fields(y)[('C','V','T').index(field)]
def predicate(p,words,kind):
    if p[0]=='PRESENT':return bool(words[p[1]])
    if p[0]=='HAN':return bool(words[p[1]]) and all(ref.han(ord(ch)) for ch in words[p[1]])
    if p[0]=='LENGTH':return len(words[p[1]])<=p[2]
    if p[0]=='EXACT':return words[p[1]]==p[2]
    if p[0]=='VALUE':return edge_field(words[p[1]],p[2],p[3],kind)==p[4]
    assert p[0]=='RELATION'
    a=edge_field(words[0],p[1],p[3],kind);b=edge_field(words[1],p[2],p[3],kind)
    return a is not None and b is not None and a==b
def conditions(words,kind):
    ps=[]
    for role in (0,1):
        ps.extend([['PRESENT',role],['HAN',role]]+[['LENGTH',role,n] for n in range(1,17)])
        ranked=sorted(Counter(w[role] for w in words).items(),key=lambda x:(-x[1],x[0]))[:16]
        ps.extend([['EXACT',role,w] for w,n in ranked])
    for role in (0,1):
        for edge in ('FIRST','LAST'):
            for f in ('C','V','T'):
                vals=sorted({edge_field(w[role],edge,f,kind) for w in words}-{None})
                ps.extend([['VALUE',role,edge,f,v] for v in vals])
    ps.extend([['RELATION',a,b,f] for a in ('FIRST','LAST') for b in ('FIRST','LAST') for f in ('C','V','T')])
    assert len(ps)<=352;return ps
def matrix(ps,words,kind):
    cache={w:[predicate(p,w,kind) for p in ps] for w in set(words)}
    return np.array([cache[w] for w in words],dtype=bool).reshape(len(words),len(ps))
def equal(expected,actual):
    if isinstance(expected,dict):
        assert expected.keys()==actual.keys(),(expected.keys(),actual.keys())
        for k in expected:equal(expected[k],actual[k])
    elif isinstance(expected,(list,tuple)):
        assert len(expected)==len(actual)
        for x,y in zip(expected,actual):equal(x,y)
    elif isinstance(expected,float):assert abs(expected-actual)<1e-7,(expected,actual)
    else:assert expected==actual,(expected,actual)
def leaves(tree):return [tree] if 'condition' not in tree else [x for child in tree['children'] for x in leaves(child)]
def route(model,words):
    mm=matrix(model['conditions'],words,model['kind']);out=[]
    ls=leaves(model['tree']);lookup={id(v):i for i,v in enumerate(ls)}
    for row in mm:
        node=model['tree']
        while 'condition' in node:node=node['children'][int(row[node['condition']])]
        out.append(lookup[id(node)])
    return np.array(out,dtype=np.int64)
