"""Compile frozen predicates into shared physical-bit tests and C routes."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;PREV=ROOT/'_glim_output_node_role_b137_20261007'
s=importlib.util.spec_from_file_location('b138_fixed_helpers',PREV/'core.py');previous=importlib.util.module_from_spec(s);s.loader.exec_module(previous)
old=previous.old;f=previous.f;load=previous.load;sha=previous.sha;NAMES=previous.NAMES;ARMS=previous.ARMS
def save(name,x):
    p=H/name;assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
def address(word,kind):
    out=[]
    for ch in word:
        y=ord(ch)
        if not 0xac00<=y<=0xd7a3:out.append(['U',y]);continue
        z=y-0xac00
        if kind=='SHUFFLE':z=old.perm[z]
        out.append(['G',(z//588<<10)|(z//28%21<<5)|(z%28) if kind=='JAMO' else old.codec['native58'][z]])
    return out
def mask(kind,field):
    shift,width,_,ordinal=old.F[field]
    if kind=='JAMO':shift,width=10-5*ordinal,5
    return ((1<<width)-1)<<shift,shift
def instruction(p,kind):
    if p[0]=='EXACT':return p[:2]+[address(p[2],kind)]
    if p[0]=='VALUE':
        m,shift=mask(kind,p[3]);value=p[4] if kind=='JAMO' else old.codec[old.F[p[3]][2]][p[4]]
        return p[:3]+[m,value<<shift]
    if p[0]=='RELATION':return p[:3]+[mask(kind,p[3])[0]]
    return p
def compile_model(forest):
    kind=forest['kind'];ps=[];lookup={};trees=[]
    for node in forest['nodes']:
        leaf=[0]
        def rec(t):
            if 'condition' not in t:
                i=leaf[0];leaf[0]+=1;return {'leaf':i}
            p=node['conditions'][t['condition']];key=json.dumps([kind,p],ensure_ascii=False)
            if key not in lookup:lookup[key]=len(ps);ps.append(p)
            return {'test':lookup[key],'children':[rec(ch) for ch in t['children']]}
        tree=rec(node['tree']);assert leaf[0]==len(node['counts']);trees.append(tree)
    return {'kind':kind,'C_addresses':forest['C_addresses'],'predicates':ps,'instructions':[instruction(p,kind) for p in ps],
        'trees':trees,'fields':[[x['field'] for x in old.leaves(n['tree'])] for n in forest['nodes']],
        'counts':[n['counts'] for n in forest['nodes']]}
def piece(word,edge,m):
    if not word:return None
    tag,value=word[0 if edge=='FIRST' else -1]
    return value&m if tag=='G' else None
def test(p,h):
    op=p[0]
    if op=='PRESENT':return bool(h[p[1]])
    if op=='HAN':return bool(h[p[1]]) and all(tag=='G' for tag,value in h[p[1]])
    if op=='LENGTH':return len(h[p[1]])<=p[2]
    if op=='EXACT':return h[p[1]]==p[2]
    if op=='VALUE':return piece(h[p[1]],p[2],p[3])==p[4]
    assert op=='RELATION';a,b=piece(h[0],p[1],p[3]),piece(h[1],p[2],p[3])
    return a is not None and b is not None and a==b
def routes(model,words):
    unique=list(dict.fromkeys(words));encoded=[tuple(address(w,model['kind']) for w in pair) for pair in unique]
    phi=np.array([[test(p,h) for p in model['instructions']] for h in encoded],dtype=bool).reshape(len(unique),len(model['instructions']))
    b=np.zeros((len(unique),19),dtype=np.int64)
    for C,tree in enumerate(model['trees']):
        def walk(t,ix):
            if 'leaf' in t:b[ix,C]=t['leaf'];return
            yes=phi[ix,t['test']];walk(t['children'][0],ix[~yes]);walk(t['children'][1],ix[yes])
        walk(tree,np.arange(len(unique)))
    lookup=dict(zip(unique,range(len(unique))));return b[[lookup[w] for w in words]]
def q(model,d):
    out=d['q'].copy();b=routes(model,d['words'])
    for C in range(19):
        fs=np.array(model['fields'][C]);ix=np.flatnonzero((d['c']==C)&(fs[b[:,C]]>0))
        for leaf,tab in enumerate(model['counts'][C]):
            jj=ix[b[ix,C]==leaf];hist=np.asarray(tab,dtype=np.int64);N=int(hist.sum())
            if not len(jj) or not N:continue
            pv=(hist[d['y'][jj]//28%21]+64*d['parts'][jj,1])/(N+64)
            out[jj]=(d['base'][jj,0]+d['base'][jj,1]*d['parts'][jj,0]*pv*d['parts'][jj,2])/2
    return out,b
def dense(models,words):
    values=[];branches=[];y=np.arange(11172)
    for pair in words:
        d={'words':[pair]*11172,'y':y,'c':y//588,'q':np.full(11172,1/11172),
            'parts':np.tile([1/19,1/21,1/28],(11172,1)),'base':np.tile([1/11172,1,1/19,1/399],(11172,1))}
        row=[]
        for m in models:
            v,b=q(m,d);assert np.all(v>0) and abs(v.sum()-1)<1e-12 and np.all(b==b[0])
            assert np.max(np.abs(v.reshape(19,588).sum(1)-1/19))<1e-12
            row.append(v);branches.append(b[0].tolist())
        values.append(row)
    return np.array(values),branches
def zero_checks(pair):
    y=np.arange(11172);d={'words':[pair]*11172,'y':y,'c':y//588,'q':np.full(11172,1/11172),
        'parts':np.tile([1/19,1/21,1/28],(11172,1)),'base':np.tile([1/11172,1,1/19,1/399],(11172,1))}
    m={'kind':'TRUE','instructions':[],'trees':[{'leaf':0}]*19,'fields':[[2] for _ in range(19)],'counts':[[[0]*21] for _ in range(19)]}
    v,b=q(m,d);assert np.array_equal(v,d['q'])
    m['counts'][0]=[[1]+[0]*20];v,b=q(m,d)
    assert np.array_equal(v[d['c']!=0],d['q'][d['c']!=0]) and abs(v.sum()-1)<1e-12 and np.any(v[d['c']==0]!=d['q'][d['c']==0])
    return {'ZERO_ALL_V':True,'ZERO_PREFIX_V':True,'nonempty_prefix_used':True,'synthetic_model_fits':0}
