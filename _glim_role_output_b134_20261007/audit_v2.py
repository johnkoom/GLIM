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
        'sep':sep,'words':[tuple(chosen[i][4][3]) for i in e]}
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
g=records(PROP);c=records(CONF);a=records(A);b=records(B)
with np.load(OLD/'CREDIT_PRIORS.npz') as z:
    gb=z['excluded'];cb=z['confirm']
    for rows,key in ((g,'rows_g'),(c,'rows_conf')):assert np.array_equal(z[key],np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in rows]))
parent_error=0.
for held in PROP:
    par=parent_fit([d for d in PROP if d!=held],OLD/('PARENT_EXCLUDE_'+str(held)+'.json'))
    ix=[i for i,r in enumerate(g) if r[0]==held];bb=np.array([ref.prior(par,g[i][4],g[i][2]) for i in ix])
    parent_error=max(parent_error,float(np.max(np.abs(np.log2(bb/gb[ix])))));del par
par=parent_fit(PROP,ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json')
bb=np.array([ref.prior(par,r[4],r[2]) for r in c]);parent_error=max(parent_error,float(np.max(np.abs(np.log2(bb/cb)))));del par
assert parent_error<1e-12
gs,gg=books(g);asource,ag=books(a);gd=preparation(g,gb,gs,gg,True);cd=preparation(c,cb,gs,gg)
train=reduced(gd);valid=reduced(cd);rt=table(train['c'],np.zeros(len(train['c']),dtype=np.int64),1)
rootq=conditional_q(valid,rt,np.zeros(len(valid['c']),dtype=np.int64));gain=np.log2(rootq/valid['sep'])
docgain=[float(gain[valid['doc']==i].sum()) for i in range(valid['folds'])]
rootaccept=bool(gain.sum()>1 and sum(v>0 for v in docgain)>=4 and len(valid['c'])>=16)
checks={'ROOT':{'accepted':rootaccept,'gain_vs_NONE':float(gain.sum()),'doc_gain_NONE':docgain}}
proposals={};evaluations=losses=nodes=0
for name in SEARCH:
    mode,kind=name.split('_');expected,mm=rebuild_proposal(train,mode,kind);equal(expected,load(H/(name+'_PROPOSAL.json')))
    proposals[name]=expected;check=confirmation(expected,train,valid,rootq);equal(check,load(H/(name+'_CONFIRMATION.json')));checks[name]=check
    evaluations+=expected['split_evaluations'];losses+=len(expected['loss_table']);nodes+=len(expected['candidate_trace'])
equal(checks,load(H/'CONFIRMATION.json'));assert evaluations<=10400
equal(proposals['REL_TRUE'],{**proposals['REL_JAMO'],'kind':'TRUE'});equal(checks['REL_TRUE'],checks['REL_JAMO'])
account=load(H/'INPUT_ACCOUNT.json')
equal({'PROP_symbols':len(g),'CONF_symbols':len(c),'PROP_eligible':len(train['c']),'CONF_eligible':len(valid['c']),
    'PROP_docs':PROP,'CONF_docs':CONF,'B_rows_constructed':False,'new_natural_parent_fits':0,'condition_learning_paths':5,
    'proposal_split_evaluations':evaluations},account)
# Refit counts from raw eligible A events, without inventing training priors.
arows=[r for r in a if len(r[3])==2 and ref.han(r[2]) and r[5] and len(r[4][3])==2 and all(r[4][3])]
afit={'words':[tuple(r[4][3]) for r in arows],'c':np.array([(r[2]-0xac00)//588 for r in arows],dtype=np.int64)}
expected_models={'ROOT':{'type':'ROOT','C':table(afit['c'],np.zeros(len(afit['c']),dtype=np.int64),1).tolist()} if rootaccept else {'type':'NONE'}}
for kind in ('SOURCE','CONTEXT','PAIR'):expected_models[kind]=fixed_fit(kind,afit)
for name,m in proposals.items():
    if not checks[name]['accepted']:expected_models[name]={'type':'NONE'};continue
    program={k:m[k] for k in ('kind','conditions','tree')};branch=route(program,afit['words'])
    program.update(type='TREE',C=table(afit['c'],branch,len(leaves(m['tree']))).tolist());expected_models[name]=program
models=load(H/'MODEL.json');equal(expected_models,models)
pool=sum(ag.values(),Counter());assert load(H/'POOLED_COUNTS.json')==[[y-0xac00,n] for y,n in sorted(pool.items())]
source=np.array([[sum(asource[d][s].get(c,0) for d in A) for c in range(19)] for s in range(28)])
assert load(H/'SOURCE_C_COUNTS.json')==source.tolist()
full=parent_fit(A,ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json')
bb=np.array([ref.prior(full,r[4],r[2]) for r in b]);bd=preparation(b,bb,asource,ag)
with np.load(ROOT/'_glim_subset_relation_b132_20261007'/'PREDICTIONS.npz') as z:previous=z['probability'];oldmeta=z['rows']
with np.load(H/'PREDICTIONS.npz') as z:actual=z['probability'];meta=z['rows']
assert actual.shape==(24040,62) and np.array_equal(actual[:,:53],previous) and np.array_equal(meta,oldmeta)
assert np.array_equal(meta,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
base_error=float(np.max(np.abs(np.log2(bb[:,0]/previous[:,0]))));assert base_error<1e-12
none=model_q(b,bb,bd,{'type':'NONE'});none_error=float(np.max(np.abs(np.log2(none/previous[:,7]))));assert none_error<1e-12
pred=np.column_stack([model_q(b,bb,bd,models[name]) for name in ARMS])
error=float(np.max(np.abs(np.log2(pred/actual[:,53:]))));assert error<1e-12
assert np.array_equal(actual[:,59],actual[:,61]) and np.all(actual>0) and np.all(actual<=1)
with np.load(H/'DENSE_CHECKS.npz') as z:dense=z['probability'];densebase=z['base'];snap=z['rows']
assert dense.shape==(2,9,11172);dense_error=mass_error=0.;reads=[]
for si,ai in enumerate(bd['eligible'][:2]):
    r=b[bd['idx'][ai]];assert list(snap[si])==[r[0],r[1],r[2]]
    grid=[(r[0],r[1],y,r[3],r[4],r[5]) for y in range(0xac00,0xd7a4)]
    prior=np.array([ref.prior(full,x[4],x[2]) for x in grid]);p=preparation(grid,prior,asource,ag)
    assert np.max(np.abs(np.log2(prior/densebase[si])))<1e-12
    for j,name in enumerate(ARMS):
        output=model_q(grid,prior,p,models[name]);assert np.all(output>0)
        dense_error=max(dense_error,float(np.max(np.abs(np.log2(output/dense[si,j])))))
        mass_error=max(mass_error,abs(math.fsum(map(float,output))-prior[0,1]))
    for name in SEARCH:
        m=proposals[name]
        branches=route(m,p['words']);assert np.all(branches==branches[0])
        reads.append({'doc':r[0],'pos':r[1],'model':name,'outputs_changed':11172,'branch':int(branches[0])})
assert dense_error<1e-12 and mass_error<1e-12
equal({'dense_condition_reads':reads,'all_Han_outputs_changed':11172,'all_five_proposals_checked':True,'input_role_words_from_pre_target_state':True},load(H/'TARGET_BLIND.json'))
toy={'words':[('가','나'),('나','나')]*48,'c':np.array([2,0]*48),'doc':np.array([(i//2)%6 for i in range(96)]),
    'base':np.tile([1/11172,1,1/19,1/399],(96,1)),'tail':np.full(96,1/588),'sep':np.full(96,1/11172),'folds':6}
tm,mm=rebuild_proposal(toy,'REL','TRUE');syn=load(H/'SYNTHETIC.json');equal(tm,syn['model']);tb=route(tm,toy['words']);assert tb[0]!=tb[1]
tc=table(toy['c'],tb,len(leaves(tm['tree'])));assert syn['C_counts']==tc.tolist() and syn['branches']==tb[:2].tolist()
tp=np.array([(1/11172+(hist+64/19)/(hist.sum()+64)/588)/2 for hist in tc[[tb[0],tb[1]]]])
syn_error=float(np.max(np.abs(np.log2(tp/syn['per_glyph_probability_by_C']))));assert syn_error<1e-12
assert np.all(tp>0) and np.max(np.abs(tp.sum(1)*588-1))<1e-12 and not np.array_equal(tp[0],tp[1])
assert len(set(toy['c']))==2 and np.all(tp[:,[i for i in range(19) if i not in (0,2)]]>0)
assert tm['split_evaluations']<=2080 and syn['role_examples']==96 and not syn['natural_quality']
result=load(H/'RESULT.json');bits=-np.log2(actual);doc=np.array([r[0] for r in b]);db=np.array([bits[doc==d].sum(0) for d in B]);total=bits.sum(0)
assert np.max(np.abs(total-result['bits']))<1e-7 and np.max(np.abs(db-result['doc_bits']))<1e-7
assert np.max(np.abs(total/24040-result['bpc']))<1e-12
refs=[i for i in range(62) if i not in (15,52,59,61)]
assert result['primary']==59 and result['references']==refs and result['doc_ids']==B
draw=np.random.default_rng(13401).integers(0,13,(2000,13));sample=db[draw].sum(1)
ci=np.quantile((sample[:,refs]-sample[:,59,None]).min(1),[.025,.975]);gate=bool(all(total[i]/24040-total[59]/24040>=.002 for i in refs) and ci[0]>0)
assert np.max(np.abs(ci-result['strongest_doc_ci']))<1e-7 and gate==result['quality_gate']
assert result['status']==('LIMITED_ROLE_OUTPUT_GAIN' if gate else 'NO_GAIN_IN_ROLE_OUTPUT_SCOPE')
assert result['PROP_split_evaluations']==evaluations and result['synthetic_split_evaluations']==tm['split_evaluations']
assert result['B_eligible']==len(bd['eligible']) and result['CONF_adopted']=={k:v['accepted'] for k,v in checks.items()}
freeze=load(H/'MODEL_FREEZE.json');assert not freeze['B_rows_constructed'] and not freeze['B_scored']
for file,key in [('MODEL.json','model_sha256'),('POOLED_COUNTS.json','pooled_sha256'),('SOURCE_C_COUNTS.json','source_sha256')]:assert sha(H/file)==freeze[key]
verify()
out={'status':'PASS','new_core_or_run_imported':False,'encoder_codes_checked':11172,'raw_parent_reconstructions':parent_count,
    'parent_context_groups_checked':parent_groups,'max_parent_log2_error':parent_error,'max_R_log2_error':base_error,
    'proposal_split_evaluations_checked':evaluations,'proposal_leaf_losses_checked':losses,'candidate_trace_nodes_checked':nodes,
    'CONF_paths_checked':6,'deployed_models_checked':9,'A_count_refits_checked':sum(m['type']!='NONE' for m in models.values()),'new_development_probabilities_checked':24040*9,
    'dense_probabilities_checked':int(dense.size),'max_prediction_log2_error':error,'max_dense_log2_error':dense_error,
    'max_Han_mass_error':mass_error,'NONE_max_log2_error':none_error,'target_blind_dense_reads_checked':len(reads),
    'synthetic_role_examples':96,'synthetic_split_evaluations':tm['split_evaluations'],'max_synthetic_log2_error':syn_error,
    'synthetic_distinct_read_and_unseen_support':True,'TRUE_JAMO_independent_fit_equal':True,
    'old_53_models_reused_unchanged':True,'whole_LM_cost_or_independent_final_test':False,'seconds_internal':time.perf_counter()-tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
