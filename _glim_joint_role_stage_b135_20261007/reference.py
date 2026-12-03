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
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
assert sum(map(len,(docs[d] for d in A)))==20694 and sum(map(len,(docs[d] for d in B)))==24040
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
def rebuild_proposal(d,mode,kind):
    ps=conditions(d['words'],kind);mm=matrix(ps,d['words'],kind);N=len(mm)
    masks=[sum(1<<i for i in np.flatnonzero(mm[:,j]).tolist()) for j in range(len(ps))]
    losses={};traces={};evaluations=0
    @lru_cache(maxsize=None)
    def ids(mask):return np.array([i for i in range(N) if (mask>>i)&1],dtype=np.int64)
    def loss(mask):
        key=format(mask,'x')
        if key not in losses:
            ix=ids(mask);dc=d['doc'][ix];cc=d['c'][ix];tab=np.zeros((d['folds'],19),dtype=np.int64)
            np.add.at(tab,(dc,cc),1);total=tab.sum(0);n=total.sum()-tab.sum(1)[dc];num=total[cc]-tab[dc,cc]
            bb=d['base'][ix];q=(bb[:,0]+bb[:,1]*(num+64*bb[:,2]/bb[:,1])/(n+64)*d['tail'][ix])/2
            assert np.all(q>0);losses[key]=float(-np.log2(q).sum())
        return losses[key]
    def candidates(mask):
        key=format(mask,'x')
        if key in traces:return traces[key]
        selected=[];seen=set()
        def balance(i):return min((mask&masks[i]).bit_count(),(mask&~masks[i]).bit_count())
        def reserve(indices,limit):
            for i in sorted(indices,key=lambda j:(-balance(j),j)):
                yes=mask&masks[i];no=mask^yes;partition=min(yes,no)
                if balance(i)<16 or partition in seen:continue
                seen.add(partition);selected.append(i);limit-=1
                if limit==0:break
        for role in (0,1):
            for op in ('PRESENT','HAN','LENGTH','EXACT'):reserve([i for i,p in enumerate(ps) if p[:2]==[op,role]],1)
        if mode!='LEX':
            for role in (0,1):
                for edge in ('FIRST','LAST'):
                    for f in ('C','V','T'):reserve([i for i,p in enumerate(ps) if p[:4]==['VALUE',role,edge,f]],1)
            if mode=='ABS':reserve([i for i,p in enumerate(ps) if p[0]!='RELATION' and i not in selected],12)
            else:selected.extend(i for i,p in enumerate(ps) if p[0]=='RELATION' and balance(i)>=16)
        assert len(selected)<=32;traces[key]=selected;return selected
    def split(mask,p):
        nonlocal evaluations
        evaluations+=1;assert evaluations<=2080
        right=mask&masks[p];left=mask^right;assert min(left.bit_count(),right.bit_count())>=16
        return left,right
    @lru_cache(maxsize=None)
    def best_child(mask):
        value=loss(mask);chosen=None;parts=None
        for p in candidates(mask):
            ab=split(mask,p);score=sum(loss(x) for x in ab)
            if score<value-1e-7:value,chosen,parts=score,p,ab
        return value,chosen,parts
    full=(1<<N)-1;best=loss(full);chosen=None
    for p in candidates(full):
        ab=split(full,p);children=[best_child(x) for x in ab];value=sum(v[0] for v in children)
        if value<best-1e-7:best=value;chosen=(p,ab,children)
    leaf=lambda mask:{'mask':format(mask,'x')};tree=leaf(full)
    if chosen:
        p,ab,children=chosen;tree={'condition':p,'children':[]}
        for mask,(_,c,parts) in zip(ab,children):
            tree['children'].append(leaf(mask) if c is None else {'condition':c,'children':[leaf(x) for x in parts]})
    return {'mode':mode,'kind':kind,'conditions':ps,'tree':tree,'split_evaluations':evaluations,'loss_table':losses,
        'candidate_trace':traces,'PROP_rows':N,'PROP_loss_root':loss(full),'PROP_loss_tree':best},mm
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
def table(C,branch,size):
    out=np.zeros((size,19),dtype=np.int64);np.add.at(out,(branch,C),1);return out
def conditional_q(d,tab,branch):
    n=tab.sum(1)[branch];bb=d['base'];num=tab[branch,d['c']]
    q=(bb[:,0]+bb[:,1]*(num+64*bb[:,2]/bb[:,1])/(n+64)*d['tail'])/2
    return np.where(n>0,q,d['sep'])
def description(model):
    def cost(p):
        if p[0]=='EXACT':return 8+sum(59 if ref.han(ord(ch)) else 22 for ch in p[2])
        if p[0]=='VALUE':return 8+{'C':21,'V':14,'T':23}[p[3]]
        return 9 if p[0]=='RELATION' else 8
    def visit(t):return 0 if 'condition' not in t else cost(model['conditions'][t['condition']])+sum(visit(x) for x in t['children'])
    return 1+visit(model['tree'])
def confirmation(model,g,c,rootq):
    gb=route(model,g['words']);cb=route(model,c['words']);L=len(leaves(model['tree']));tab=table(g['c'],gb,L)
    q=conditional_q(c,tab,cb);gain=np.log2(q/c['sep']);rg=np.log2(q/rootq)
    dg=[float(gain[c['doc']==i].sum()) for i in range(c['folds'])];rd=[float(rg[c['doc']==i].sum()) for i in range(c['folds'])]
    support=np.bincount(cb,minlength=L);penalty=description(model)+math.log2(model['split_evaluations']+1)
    accept=bool('condition' in model['tree'] and min(support)>=16 and gain.sum()>penalty and rg.sum()>penalty and sum(v>0 for v in dg)>=4 and sum(v>0 for v in rd)>=4)
    return {'accepted':accept,'gain_vs_NONE':float(gain.sum()),'gain_vs_ROOT':float(rg.sum()),'doc_gain_NONE':dg,
        'doc_gain_ROOT':rd,'leaf_PROP_support':tab.sum(1).tolist(),'leaf_CONF_support':support.tolist(),'penalty_bits':penalty}
def native_word(w):return tuple(('G',codec['native58'][ord(ch)-0xac00]) if ref.han(ord(ch)) else ('U',ord(ch)) for ch in w)
def frozen_key(words,kind):
    pair=tuple(native_word(w) for w in words)
    return (pair[-1],) if kind=='SOURCE' else (pair[0],) if kind=='CONTEXT' else pair
def fixed_fit(kind,d):
    book=defaultdict(lambda:np.zeros(19,dtype=np.int64))
    for w,c in zip(d['words'],d['c']):book[frozen_key(w,kind)][c]+=1
    return {'type':kind,'cells':[[k,v.tolist()] for k,v in sorted(book.items())]}
def model_q(rows,base,p,model):
    out=base[:,0].copy();out[p['idx']]=p['sep'];d=reduced(p)
    if model['type']=='NONE':return out
    if model['type']=='TREE':branch=route(model,d['words']);tab=np.array(model['C'])
    elif model['type']=='ROOT':branch=np.zeros(len(d['c']),dtype=np.int64);tab=np.array(model['C'])
    else:
        book={tuple(tuple(tuple(x) for x in w) for w in key):v for key,v in model['cells']}
        tab=np.array([book.get(frozen_key(w,model['type']),[0]*19) for w in d['words']]).reshape(-1,19);branch=np.arange(len(tab))
    out[p['idx'][p['eligible']]]=conditional_q(d,tab,branch);return out
