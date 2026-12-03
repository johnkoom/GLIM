"""Role predicates learn a legal C distribution, with full-Q document credit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
sp=importlib.util.spec_from_file_location('b134_frozen',ROOT/'_glim_subset_relation_b132_20261007'/'core.py')
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
chain=old.chain;parent=old.parent;legacy=old.legacy;helper=old.old;load=old.load;sha=old.sha
ARMS=['ROOT','SOURCE','CONTEXT','PAIR','LEX_TRUE','ABS_TRUE','REL_TRUE','REL_SHUFFLE','REL_JAMO']
NAMES=old.NAMES+ARMS;PRIMARY=59;REFS=[i for i in range(62) if i not in (15,52,59,61)]
SEARCH=['LEX_TRUE','ABS_TRUE','REL_TRUE','REL_SHUFFLE','REL_JAMO']
F={'C':(37,21,'cho_values',0),'V':(23,14,'jung_values',1),'T':(0,23,'jong_values',2)}
codec=None;perm=None
def save(name,value):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
@lru_cache(maxsize=20000)
def address(w,kind):
    out=[]
    for ch in w:
        y=ord(ch)
        if not chain.han(y):out.append(('U',y));continue
        z=y-0xac00
        if kind=='SHUFFLE':z=perm[z]
        v=codec['native58'][z] if kind!='JAMO' else (z//588<<10)|(z//28%21<<5)|(z%28)
        out.append(('G',v))
    return tuple(out)
def field(a,edge,f,kind):
    if not a:return None
    tag,v=a[0 if edge=='FIRST' else -1]
    if tag!='G':return None
    shift,width,key,ordinal=F[f]
    if kind=='JAMO':return (v>>(10-5*ordinal))&31
    value=(v>>shift)&((1<<width)-1)
    return codec[key].index(value)
def pred(p,h,kind):
    op=p[0]
    if op=='PRESENT':return bool(h[p[1]])
    if op=='HAN':return bool(h[p[1]]) and all(t=='G' for t,v in h[p[1]])
    if op=='LENGTH':return len(h[p[1]])<=p[2]
    if op=='EXACT':return h[p[1]]==address(p[2],kind)
    if op=='VALUE':return field(h[p[1]],p[2],p[3],kind)==p[4]
    a,b=field(h[0],p[1],p[3],kind),field(h[1],p[2],p[3],kind)
    assert op=='RELATION';return a is not None and b is not None and a==b
def bank(words,kind):
    hs=[tuple(address(w,kind) for w in h) for h in words];ps=[]
    for role in (0,1):
        ps += [['PRESENT',role],['HAN',role]]+[['LENGTH',role,n] for n in range(1,17)]
        ranked=sorted(Counter(h[role] for h in words).items(),key=lambda x:(-x[1],x[0]))[:16]
        ps += [['EXACT',role,w] for w,n in ranked]
    for role in (0,1):
        for edge in ('FIRST','LAST'):
            for f in F:
                vals=sorted({field(h[role],edge,f,kind) for h in hs}-{None})
                ps += [['VALUE',role,edge,f,v] for v in vals]
    ps += [['RELATION',a,b,f] for a in ('FIRST','LAST') for b in ('FIRST','LAST') for f in F]
    assert len(ps)<=352
    matrix=np.array([[pred(p,h,kind) for p in ps] for h in hs],dtype=bool)
    return ps,matrix
def eligible(rows,d):
    e=[i for i,j in enumerate(d['idx']) if rows[j][5] and len(rows[j][4][3])==2 and all(rows[j][4][3])]
    return np.array(e,dtype=np.int64)
def context(rows,d,e):return [tuple(rows[d['idx'][i]][4][3]) for i in e]
def data(rows,base,table=None,excluded=False):
    d=helper.data(rows,helper.source(rows,'TRUE',codec,perm),base)
    own=helper.glyph_tables(d,True)
    pool=helper.pooled_parts(d,own if excluded else own.sum(0) if table is None else table,excluded)
    source=old.tables(d)
    sep=legacy.prepare(d,source,pool,excluded)['sep_q'] if table is None else None
    e=eligible(rows,d)
    return d,e,context(rows,d,e),pool,source,sep
def fit(words,d,mode,kind):
    ps,matrix=bank(words,kind);N=len(words);width=(N+7)//8
    masks=[int.from_bytes(np.packbits(matrix[:,i],bitorder='little').tobytes(),'little') for i in range(len(ps))]
    lossbook={};choices={};splits=0
    def ids(mask):return np.flatnonzero(np.unpackbits(np.frombuffer(mask.to_bytes(width,'little'),dtype=np.uint8),bitorder='little')[:N])
    @lru_cache(maxsize=None)
    def loss(mask):
        ix=ids(mask);doc=d['doc'][ix];c=d['c'][ix]
        tab=np.bincount(doc*19+c,minlength=d['folds']*19).reshape(d['folds'],19)
        total=tab.sum(0);n=total.sum()-tab.sum(1)[doc];counts=total[c]-tab[doc,c]
        r,h,rc,cv=d['base'][ix].T
        q=(r+h*(counts+64*rc/h)/(n+64)*d['tail'][ix])/2
        v=float(-np.log2(q).sum());lossbook[format(mask,'x')]=v;return v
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
        if mode!='LEX':
            for role in (0,1):
                for edge in ('FIRST','LAST'):
                    for f in F:pick([i for i,p in enumerate(ps) if p[:4]==['VALUE',role,edge,f]],1)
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
        best=(loss(mask),None,None)
        for pi in choose(mask):
            a,b=partition(mask,pi);val=loss(a)+loss(b)
            if val<best[0]-1e-7:best=(val,pi,(a,b))
        return best
    root=(1<<N)-1;best=(loss(root),None)
    for pi in choose(root):
        groups=partition(root,pi);sub=[one(g) for g in groups];v=sum(x[0] for x in sub)
        if v<best[0]-1e-7:best=(v,(pi,groups,sub))
    def leaf(mask):return {'mask':format(mask,'x')}
    tree=leaf(root)
    if best[1]:
        pi,groups,sub=best[1];tree={'condition':pi,'children':[]}
        for mask,(_,cp,gr) in zip(groups,sub):tree['children'].append(leaf(mask) if cp is None else {'condition':cp,'children':[leaf(g) for g in gr]})
    return {'mode':mode,'kind':kind,'conditions':ps,'tree':tree,'split_evaluations':splits,'loss_table':lossbook,
        'candidate_trace':choices,'PROP_rows':N,'PROP_loss_root':loss(root),'PROP_loss_tree':best[0]},matrix
def leaves(tree):
    if 'condition' not in tree:return [tree]
    return [n for child in tree['children'] for n in leaves(child)]
def route(tree,matrix):
    out=np.zeros(len(matrix),dtype=np.int64);counter=[0]
    def visit(node,ix):
        if 'condition' not in node:out[ix]=counter[0];counter[0]+=1;return
        bits=matrix[ix,node['condition']]
        for v in (0,1):visit(node['children'][v],ix[bits==v])
    visit(tree,np.arange(len(matrix)));return out
def matrix_for(model,words):
    cache={};out=[]
    for words_pair in words:
        if words_pair not in cache:
            h=tuple(address(w,model['kind']) for w in words_pair)
            cache[words_pair]=[pred(p,h,model['kind']) for p in model['conditions']]
        out.append(cache[words_pair])
    return np.array(out,dtype=bool).reshape(len(words),len(model['conditions']))
def counts(c,b,n):return np.bincount(b*19+c,minlength=n*19).reshape(n,19)
def cq(d,tab,b):
    r,h,rc,cv=d['base'].T
    q=(r+h*(tab[b,d['c']]+64*rc/h)/(tab.sum(1)[b]+64)*d['tail'])/2
    return np.where(tab.sum(1)[b]>0,q,d['sep'])
def descriptor(model):
    def size(p):
        if p[0]=='EXACT':return 8+sum(59 if chain.han(ord(ch)) else 22 for ch in p[2])
        if p[0]=='VALUE':return 8+F[p[3]][1]
        return 9 if p[0]=='RELATION' else 8
    def walk(n):return 0 if 'condition' not in n else size(model['conditions'][n['condition']])+sum(walk(x) for x in n['children'])
    return 1+walk(model['tree'])
def confirm(model,g,words,conf,root_q):
    gb=route(model['tree'],matrix_for(model,g['words']));cb=route(model['tree'],matrix_for(model,words))
    L=len(leaves(model['tree']));tab=counts(g['c'],gb,L);q=cq(conf,tab,cb)
    gains=np.log2(q/conf['sep']);rg=np.log2(q/root_q)
    docs=[float(gains[conf['doc']==i].sum()) for i in range(conf['folds'])]
    rd=[float(rg[conf['doc']==i].sum()) for i in range(conf['folds'])]
    support=np.bincount(cb,minlength=L);penalty=descriptor(model)+math.log2(model['split_evaluations']+1)
    accepted=bool('condition' in model['tree'] and np.min(support)>=16 and gains.sum()>penalty and rg.sum()>penalty
        and sum(v>0 for v in docs)>=4 and sum(v>0 for v in rd)>=4)
    return {'accepted':accepted,'gain_vs_NONE':float(gains.sum()),'gain_vs_ROOT':float(rg.sum()),'doc_gain_NONE':docs,
        'doc_gain_ROOT':rd,'leaf_PROP_support':tab.sum(1).tolist(),'leaf_CONF_support':support.tolist(),'penalty_bits':penalty}
def reduced(d,e,words,pool,sep):
    return {'words':words,'c':d['c'][e],'doc':d['doc'][e],'base':d['base'][e],'tail':np.prod(pool[e,1:],axis=1),
        'sep':sep[e],'folds':len(d['docs'])}
def evaluate(rows,base,model,pool,source):
    d=helper.data(rows,helper.source(rows,'TRUE',codec,perm),base)
    parts=helper.pooled_parts(d,pool);sep=legacy.prepare(d,source[None],parts)['sep_q']
    result=base[:,0].copy();result[d['idx']]=sep
    e=eligible(rows,d);words=context(rows,d,e);dd=reduced(d,e,words,parts,sep)
    if model['type']=='NONE':return result
    if model['type']=='TREE':
        b=route(model['tree'],matrix_for(model,words));qq=cq(dd,np.array(model['C']),b)
    elif model['type']=='ROOT':qq=cq(dd,np.array(model['C']),np.zeros(len(e),dtype=np.int64))
    else:
        book={tuple(tuple(tuple(x) for x in w) for w in k):v for k,v in model['cells']};qq=dd['sep'].copy()
        rows=[]
        for i,h in enumerate(words):
            a=tuple(address(w,'TRUE') for w in h);key=(a[-1],) if model['type']=='SOURCE' else (a[0],) if model['type']=='CONTEXT' else a
            rows.append(book.get(key,[0]*19))
        qq=cq(dd,np.array(rows).reshape(-1,19),np.arange(len(rows)))
    result[np.asarray(d['idx'])[e]]=qq;return result
