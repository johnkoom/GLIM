"""FIT-only whole-successor partition learner, mixed native GLIM addresses."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import hashlib, importlib.util, json, math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parent
B77 = ROOT/'_glim_binding_partition_b77_20261004'
B71 = ROOT/'_glim_natural_transport_b71_20261003'
spec = importlib.util.spec_from_file_location('b111_encoder', ROOT/'glim_encoder.py')
enc = importlib.util.module_from_spec(spec); spec.loader.exec_module(enc)
EOS, START = 0x110000, 0x110001
UNIFORM = 1/(EOS-2048+1)
A = {0,9,13,24,28,32,38,49,53,69,80,84,88}
B = {2,11,22,26,30,34,47,51,55,78,82,86,90}
INNER_FIT = set(sorted(A)[::2])
INNER_VALID = A-INNER_FIT
FIELDS = {'CHO': (37,21), 'JUNG': (23,14), 'JONG': (0,23)}
LAYERS = [('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]
TAU, ALPHA = 64, .5
LN2 = math.log(2)
MAX_DEPTH, MAX_LEAVES, MAX_CONDITIONS = 5, 32, 256
MAX_SPLIT_EVALS, MAX_MODEL_BYTES = 500000, 8*1024**2
NODE_CANDIDATES = 32
BOUNDED_SPLIT_LIMIT = 63*(NODE_CANDIDATES+2*NODE_CANDIDATES**2)
NUMERIC_TIE_BITS = 1e-7

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x,file_byte_cap=None):
    p=H/n; assert not p.exists(),str(p)
    payload=(json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    if file_byte_cap is not None:assert len(payload)<=file_byte_cap,'Actual file byte cap'
    p.write_bytes(payload)
def verify():
    for x in load(H/'LOCK.json')['files']: assert sha(x['path'])==x['sha256'],x['path']
def immutable(x): return tuple(immutable(v) for v in x) if isinstance(x,list) else x
def compact(x): return len(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode('utf-8'))

@lru_cache(maxsize=12000)
def word(w):
    if w is None:return None
    return tuple(('G',int(enc.encode_syllable(ch),2)) if '가'<=ch<='힣' else ('U',ord(ch)) for ch in w)
def literal(a):
    if a is None:return None
    return ''.join(enc.decode_syllable(format(v,'058b')) if t=='G' else chr(v) for t,v in a)
def atom(w,d): return (word(w),d)
@lru_cache(maxsize=16000)
def field(a,edge,name):
    if not a:return None
    t,v=a[0 if edge=='FIRST' else -1]
    if t!='G':return None
    shift,width=FIELDS[name];return v&(((1<<width)-1)<<shift)
def han(a): return bool(a) and all(t=='G' for t,v in a)

def pred(p,h):
    op=p[0]
    if op=='PRESENT':return h[p[1]] is not None
    if op=='HAN':return han(h[p[1]])
    if op=='LENGTH':return h[p[1]] is not None and len(h[p[1]])<=p[2]
    if op=='EXACT':return h[p[1]] is not None and h[p[1]]==immutable(p[2])
    if op=='VALUE':
        v=field(h[p[1]],p[2],p[3]);return v is not None and v==p[4]
    assert op=='RELATION'
    a,b=field(h[0],p[1],p[3]),field(h[1],p[2],p[3])
    return a is not None and b is not None and a==b

def conditions(hist,kind):
    base=[]
    for role in range(2):
        base += [['PRESENT',role],['HAN',role]]+[['LENGTH',role,n] for n in range(1,17)]
        freq=Counter(h[role] for h in hist if h[role] is not None)
        base += [['EXACT',role,a] for a,n in sorted(freq.items(),key=lambda x:(-x[1],x[0]))[:16]]
    relations=[['RELATION',a,b,f] for a in ('FIRST','LAST') for b in ('FIRST','LAST') for f in FIELDS]
    vals=[]
    for role in range(2):
        for edge in ('FIRST','LAST'):
            for f in FIELDS:
                fr=Counter(field(h[role],edge,f) for h in hist);fr.pop(None,None)
                vals += [(n,['VALUE',role,edge,f,v]) for v,n in fr.items()]
    vals.sort(key=lambda x:(-x[0],json.dumps(x[1])))
    # Matched absolute pool: removing relative tests must not introduce twelve
    # different low-frequency value predicates in their place.
    common_values=[p for n,p in vals][:max(0,MAX_CONDITIONS-len(base)-len(relations))]
    pool=base+(relations if kind=='RELATIVE' else [])
    if kind!='LEXICAL':pool += common_values
    pool=list({json.dumps(p):p for p in pool}.values())
    return pool[:MAX_CONDITIONS],len(pool)

def raw_documents():
    with np.load(B71/'TRAIN_ROWS.npz') as z:
        doc,y=z['doc'],z['y']
        result={int(d):[int(v) for v in y[doc==d]] for d in sorted(set(doc))}
    assert set(result)==A|B and all(v[-1]==EOS for v in result.values())
    assert all(0<=v<=EOS and not 0xd800<=v<=0xdfff for ys in result.values() for v in ys)
    return result

def parse_docs(docs,ids):
    result=[]
    for doc in sorted(ids):
        history=[]; previous2=previous=START; chars=[]; start=0
        start_state=(previous2,previous,(),())
        for pos,y in enumerate(docs[doc]):
            boundary=y==EOS or chr(y).isspace()
            if boundary:
                w=''.join(chars)
                h=(history[-2] if len(history)>=2 else None,history[-1] if history else None)
                result.append({'doc':doc,'pos':start,'w':w,'d':y,'h':h,
                               'native_h':(word(h[0]),word(h[1])), 'y':atom(w,y),
                               'state':start_state})
                if y!=EOS:history=history[-1:]+[w]
                chars=[];start=pos+1
            else:chars.append(chr(y))
            previous2,previous=previous,y
            if boundary:start_state=(previous2,previous,(),tuple(history))
        assert not chars
    return result

def state_active(s):return len(s[3])>=2 and len(s[2])<=4 and all('가'<=c<='힣' for c in s[2])
def state_key(s,name):
    if name=='U':return ()
    if name=='c1':return (s[1],)
    if name=='c2':return (s[0],s[1])
    prefix=word(''.join(s[2]))
    return prefix if name=='u' else (word(s[3][-1]),prefix)
def advance(s,y):
    p2,p,prefix,h=s
    if y==EOS:return (p,y,(),h)
    ch=chr(y)
    if ch.isspace():return (p,y,(),h[-1:]+(''.join(prefix),))
    return (p,y,prefix+(ch,),h)

def parent_fit(docs,training_ids=None):
    tables={name:defaultdict(Counter) for name,a in LAYERS}
    for doc in sorted(A if training_ids is None else training_ids):
        s=(START,START,(),())
        for y in docs[doc]:
            active=state_active(s)
            for name,a in LAYERS:
                if name in ('u','RECENT') and not active:continue
                tables[name][state_key(s,name)][y]+=1
            s=advance(s,y)
    return {name:{k:(dict(v),sum(v.values())) for k,v in table.items()} for name,table in tables.items()}
def parent_json(t):return {name:[[k,[[y,n] for y,n in sorted(c.items())],N] for k,(c,N) in table.items()] for name,table in t.items()}
def parent_unjson(t):return {name:{immutable(k):(dict(counts),N) for k,counts,N in values} for name,values in t.items()}
def scalar(t,s,y):
    q=UNIFORM;active=state_active(s)
    for name,a in LAYERS:
        if name in ('u','RECENT') and not active:continue
        counts,N=t[name].get(state_key(s,name),({},0));q=(counts.get(y,0)+a*q)/(N+a)
    return q
def parent_lp(t,r):
    s=r['state'];lp=0.
    for y in [*(ord(ch) for ch in r['w']),r['d']]:
        lp+=math.log(scalar(t,s,y));s=advance(s,y)
    return lp
def parent_lower_bound(t):
    bound=UNIFORM
    for name,a in LAYERS:
        maximum=max(N for c,N in t[name].values());bound*=a/(maximum+a)
    return bound

def base_fit(rows):
    atoms=sorted({r['y'] for r in rows});ix={x:i for i,x in enumerate(atoms)}
    yi=np.array([ix[r['y']] for r in rows],dtype=np.int32)
    count=np.bincount(yi,minlength=len(atoms))
    return {'atoms':atoms,'root_counts':[[int(i),int(n)] for i,n in enumerate(count) if n],
            'root_n':len(rows),'tau':TAU,'alpha':ALPHA},yi,count/len(rows)

def train_tree(rows,lp,base,yi,rootprob,kind):
    hist=[r['native_h'] for r in rows];ps,raw_n=conditions(hist,kind)
    # Input tests become exact row-subset bitsets; no learned numeric embedding.
    masks=[sum((1<<i) for i,h in enumerate(hist) if pred(p,h)) for p in ps]
    N=len(rows);K=len(base['atoms']);lnR=lp+math.log(1-ALPHA);lnA=math.log(ALPHA)
    evaluations=0;nodes=1;trace=[];build_visits=0
    candidate_trace=[];input_partition_checks=0
    def choose(mask):
        nonlocal input_partition_checks
        # Reservation is based on inputs only, never target counts or gains.
        selected=[];used=set()
        def balance(pi):
            nonlocal input_partition_checks
            input_partition_checks+=1
            yes=(mask&masks[pi]).bit_count();no=mask.bit_count()-yes
            return min(yes,no)
        def group(indices,take):
            ranked=sorted(indices,key=lambda pi:(-balance(pi),pi))
            for pi in ranked:
                yes=mask&masks[pi];no=mask^yes;key=min(yes,no)
                if min(yes.bit_count(),no.bit_count())<2 or key in used:continue
                used.add(key);selected.append(pi);take-=1
                if take==0:break
        for role in (0,1):
            for op in ('PRESENT','HAN','LENGTH','EXACT'):
                group([pi for pi,p in enumerate(ps) if p[0]==op and p[1]==role],1)
        if kind!='LEXICAL':
            for role in (0,1):
                for edge in ('FIRST','LAST'):
                    for field_name in FIELDS:
                        group([pi for pi,p in enumerate(ps) if p[:4]==['VALUE',role,edge,field_name]],1)
        if kind=='RELATIVE':
            # Equal FIT partitions do not imply equal future predicates.
            # Reserve all feasible relation predicates, even when a common
            # input test has the same FIT partition. No slot backfilling.
            for pi,p in enumerate(ps):
                if p[0]=='RELATION' and balance(pi)>=2:selected.append(pi)
        assert len(selected)<=NODE_CANDIDATES
        candidate_trace.append({'mask':format(mask,'x'),'rows':mask.bit_count(),'candidates':selected})
        return tuple(selected)
    def ids(mask):
        bits=np.unpackbits(np.frombuffer(mask.to_bytes((N+7)//8,'little'),dtype=np.uint8),bitorder='little')[:N]
        return np.flatnonzero(bits)
    @lru_cache(maxsize=8192)
    def loss(mask):
        ii=ids(mask);counts=np.bincount(yi[ii],minlength=K)
        logM=np.log(counts[yi[ii]]+TAU*rootprob[yi[ii]])-math.log(len(ii)+TAU)
        return float(-np.logaddexp(lnR[ii],lnA+logM).sum()/LN2)
    def split(mask,pi):
        nonlocal evaluations
        evaluations+=1;assert evaluations<=BOUNDED_SPLIT_LIMIT,'Bounded search cap; no retry'
        yes=mask&masks[pi];no=mask^yes
        return (no,yes) if min(no.bit_count(),yes.bit_count())>=2 else None
    @lru_cache(maxsize=4096)
    def one(mask):
        best=(loss(mask),None,None)
        for pi in choose(mask):
            groups=split(mask,pi)
            if groups is None:continue
            val=loss(groups[0])+loss(groups[1])
            if val<best[0]-NUMERIC_TIE_BITS:best=(val,pi,groups)
        return best
    def two(mask,depth):
        best=(loss(mask),None)
        if depth>=MAX_DEPTH:return best
        for pi in choose(mask):
            groups=split(mask,pi)
            if groups is None:continue
            sub=[one(g) if depth+1<MAX_DEPTH else (loss(g),None,None) for g in groups]
            val=sub[0][0]+sub[1][0]
            if val<best[0]-NUMERIC_TIE_BITS:best=(val,(pi,groups,sub))
        return best
    def leaf(mask):
        ii=ids(mask);counts=np.bincount(yi[ii],minlength=K)
        return {'counts':[[int(k),int(counts[k])] for k in np.flatnonzero(counts)],'n':len(ii)}
    def build(mask,depth):
        nonlocal nodes,build_visits
        build_visits+=1;assert build_visits<=63
        old=leaf(mask);before=loss(mask);after,proposal=two(mask,depth)
        if proposal is None:return old
        pi,groups,sub=proposal;added=2+2*sum(v[1] is not None for v in sub)
        if (nodes+added+1)//2>MAX_LEAVES:return old
        nodes+=added;out={**old,'condition':pi,'children':[]}
        for g,(value,cp,cgroups) in zip(groups,sub):
            if cp is None:out['children'].append(build(g,depth+1))
            else:out['children'].append({**leaf(g),'condition':cp,'children':[build(x,depth+2) for x in cgroups]})
        trace.append({'depth':depth,'rows':mask.bit_count(),'mask':format(mask,'x'),'condition':pi,
                      'first_groups':[format(g,'x') for g in groups],
                      'second_conditions':[v[1] for v in sub],
                      'credit_groups':[format(x,'x') for g,v in zip(groups,sub) for x in (v[2] if v[1] is not None else (g,))],
                      'loss_before':before,'lookahead_loss':after,'gain':before-after})
        return out
    tree=build((1<<N)-1,0)
    model={'kind':kind,'conditions':ps,'raw_condition_count':raw_n,'tree':tree,'trace':trace,
           'split_evaluations':evaluations,'lookahead':2,'depth_cap':MAX_DEPTH,'leaf_cap':MAX_LEAVES,
           'candidate_trace':candidate_trace,'node_candidate_cap':NODE_CANDIDATES,
           'input_partition_checks':input_partition_checks,'mask_predicate_row_checks':len(ps)*N,
           'allocated_nodes':nodes,'build_visits':build_visits,
           'loss_cache':dict(loss.cache_info()._asdict()),'one_cache':dict(one.cache_info()._asdict()),
           'numeric_tie_bits':NUMERIC_TIE_BITS,
           'split_bound':BOUNDED_SPLIT_LIMIT,'candidate_policy':'input-balanced common8 lexical +12 absolute dedup; all12 feasible relative tests retained; common-first fixed tie rule; no slot backfill'}
    assert compact({**base,'model':model})<=MAX_MODEL_BYTES
    return model

def exact_fit(rows,yi,kind):
    cells=defaultdict(Counter)
    for r,i in zip(rows,yi):
        h=r['native_h'];key=h[1] if kind=='SOURCE' else h[0] if kind=='CONTEXT' else h
        if key is None or (kind=='PAIR' and any(x is None for x in key)):continue
        cells[key][int(i)]+=1
    return {'kind':kind,'cells':[[key,[[k,n] for k,n in sorted(count.items())],sum(count.values())] for key,count in cells.items()]}

def prune_validation(base,model,rows,lp):
    """Select structure using separate A documents, not outer development B."""
    atoms={immutable(a):i for i,a in enumerate(base['atoms'])};trace=[]
    root=dict(base['root_counts']);lookup={}
    def point(node,r,lpr):
        k=atoms.get(r['y'])
        if k is None:return lpr+math.log(1-ALPHA)
        if id(node) not in lookup:lookup[id(node)]=dict(node['counts'])
        logM=math.log((lookup[id(node)].get(k,0)+base['tau']*root[k]/base['root_n'])/(node['n']+base['tau']))
        return float(np.logaddexp(lpr+math.log(1-ALPHA),logM+math.log(ALPHA)))
    def subtree(node,r,lpr):
        while 'condition' in node:node=node['children'][int(pred(model['conditions'][node['condition']],r['native_h']))]
        return point(node,r,lpr)
    def visit(node,indices,path):
        if 'condition' not in node:return
        pi=node['condition']
        for b in (0,1):visit(node['children'][b],[i for i in indices if int(pred(model['conditions'][pi],rows[i]['native_h']))==b],path+[b])
        leaf_loss=-math.fsum(point(node,rows[i],lp[i]) for i in indices)/LN2
        sub_loss=-math.fsum(subtree(node,rows[i],lp[i]) for i in indices)/LN2
        remove=leaf_loss<=sub_loss+NUMERIC_TIE_BITS
        trace.append({'path':path,'valid_rows':len(indices),'leaf_loss':leaf_loss,'subtree_loss':sub_loss,'pruned':remove})
        if remove:node.pop('condition');node.pop('children')
    visit(model['tree'],list(range(len(rows))),[])
    model['validation_pruning']=trace
    return model

def recount(base,model,rows,yi):
    counters={};nodes=[]
    def register(n):
        nodes.append(n);counters[id(n)]=Counter()
        for ch in n.get('children',[]):register(ch)
    register(model['tree'])
    for r,i in zip(rows,yi):
        n=model['tree']
        while True:
            counters[id(n)][int(i)]+=1
            if 'condition' not in n:break
            n=n['children'][int(pred(model['conditions'][n['condition']],r['native_h']))]
    for n in nodes:
        cs=counters[id(n)];n['counts']=[[i,num] for i,num in sorted(cs.items())];n['n']=sum(cs.values())
    model['recount_full_A_after_structure_choice']=True
    assert compact({**base,'model':model})<=MAX_MODEL_BYTES
    return model

def route(model,h):
    n=model['tree'];path=[]
    while 'condition' in n:
        b=int(pred(model['conditions'][n['condition']],h));path.append(b);n=n['children'][b]
    return n,path

def memory_logp(base,node,index):
    if index is None:return -math.inf
    own=dict(node['counts']);root=dict(base['root_counts'])
    mass=(own.get(index,0)+base['tau']*root[index]/base['root_n'])/(node['n']+base['tau'])
    return math.log(mass)
def score_models(base,models,rows,lp):
    atomix={immutable(a):i for i,a in enumerate(base['atoms'])}
    roots={'counts':base['root_counts'],'n':base['root_n']}
    exact={name:{immutable(key):{'counts':counts,'n':n} for key,counts,n in model['cells']} for name,model in models.items() if 'cells' in model}
    output={name:[] for name in ['R','ROOT',*models,'ADDITIVE']}
    paths={name:[] for name,m in models.items() if 'tree' in m}
    root_counts=dict(base['root_counts']);lookup={}
    for r,lpr in zip(rows,lp):
        output['R'].append(float(lpr));index=atomix.get(r['y']);h=r['native_h']
        def joint(node):
            if index is None:return float(lpr+math.log(1-base['alpha']))
            if id(node) not in lookup:lookup[id(node)]=dict(node['counts'])
            logM=math.log((lookup[id(node)].get(index,0)+base['tau']*root_counts[index]/base['root_n'])/(node['n']+base['tau']))
            return float(np.logaddexp(lpr+math.log(1-base['alpha']),logM+math.log(base['alpha'])))
        output['ROOT'].append(joint(roots))
        for name,m in models.items():
            if 'tree' in m:node,path=route(m,h);paths[name].append(path)
            else:
                key=h[1] if name=='SOURCE' else h[0] if name=='CONTEXT' else h
                node=exact[name].get(key,roots)
            output[name].append(joint(node))
        output['ADDITIVE'].append(float(np.logaddexp(output['SOURCE'][-1],output['CONTEXT'][-1])-math.log(2)))
    return {name:np.array(v) for name,v in output.items()},paths
