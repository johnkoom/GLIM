"""Joint GLIM bit-mask selection: balanced synthetic necessity and order limit."""
import hashlib,itertools,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable,compose_syllable,decompose_syllable,CONSONANT_BITS,VOWEL_BITS
NAMES=('a1','a2','a3','b','UP1','DOWN1','UP2','DOWN2','UP3','DOWN3')
TASKS=('SINGLE_TARGET','PARITY2','PARITY3','NULL')
METHODS={'CURRENT':(1,(3,)),'SINGLE':(1,tuple(range(10))),'JOINT2':(2,tuple(range(10))),
         'JOINT3':(3,tuple(range(10))),'JAMO_JOINT2':(2,tuple(range(10)))}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def flags(a,b,view='TRUE'):
    if view=='TRUE':
        aa,bb=encode_syllable(a),encode_syllable(b)
        a1,a2,a3,q=(int(aa[2]),int(aa[3]),int(aa[23]),int(bb[2]))
    else:
        ca,va,_=decompose_syllable(a); cb,_,_=decompose_syllable(b)
        a1=(len(CONSONANT_BITS[ca])>>2)&1; a2=(len(CONSONANT_BITS[ca])>>1)&1
        a3=(len(VOWEL_BITS[va])>>1)&1; q=(len(CONSONANT_BITS[cb])>>2)&1
    return [a1,a2,a3,q,a1*(1-q),(1-a1)*q,a2*(1-q),(1-a2)*q,a3*(1-q),(1-a3)*q]

def records(task,stage,view='TRUE'):
    total=8192 if stage=='GROW' else 1024; output=[]
    cho={(0,0):'ㅇ',(0,1):'ㄹ',(1,0):'ㄱ',(1,1):'ㄷ'}
    for a1,a2,a3,b in itertools.product((0,1),repeat=4):
        a=compose_syllable(cho[a1,a2],'ㅏ' if a3==0 else 'ㅐ','ㄱ' if stage=='DEV' else '')
        source_b=compose_syllable('ㅇ' if b==0 else 'ㄱ','ㅗ' if stage=='DEV' else 'ㅏ')
        x=flags(a,source_b,view); assert x[:4]==[a1,a2,a3,b]
        answers=range(4) if task=='NULL' else [b*2+(a1 if task=='SINGLE_TARGET' else a1^a2 if task=='PARITY2' else a1^a2^a3)]
        weight=total//(64 if task=='NULL' else 16)
        for y in answers: output.append({'a':a,'b':source_b,'x':x,'q':b,'y':y,'w':weight})
    assert sum(r['w'] for r in output)==total
    return output

def counts(rows):
    c=[[0]*4 for _ in range(2)]
    for r in rows: c[r['q']][r['y']]+=r['w']
    return c

def likelihood(rows):
    c=counts(rows); value=0.
    for row in c:
        n=sum(row)
        if n: value-=n*math.log2(n)
        for cell in row:
            if cell: value+=cell*math.log2(cell)
    return value

def packed(row,fs): return sum(row['x'][fi]<<i for i,fi in enumerate(fs))

def train(rows,arity,available):
    candidates=[t for k in range(1,arity+1) for t in itertools.combinations(available,k)]
    leaves=[1]
    def build(subset,depth):
        n=sum(r['w'] for r in subset)
        node={'n':n,'depth':depth,'features':None,'counts':counts(subset)}
        if depth==3: return node
        parent=likelihood(subset); best_score=0.; winner=None
        for fs in candidates:
            groups=defaultdict(list)
            for r in subset: groups[packed(r,fs)].append(r)
            width=len(groups)
            if width<2 or leaves[0]+width-1>8: continue
            if any(sum(r['w'] for r in g)<512 for g in groups.values()): continue
            gain=sum(likelihood(g) for g in groups.values())-parent
            penalty=math.log2(len(candidates))+math.log2(n)+1
            score=gain/(width-1)-penalty
            if score>best_score+1e-9:
                best_score=score; winner=(fs,groups,gain,penalty)
        if winner:
            fs,groups,gain,penalty=winner; leaves[0]+=len(groups)-1
            node.update(features=list(fs),gain_bits=gain,score=best_score,penalty=penalty,
                        children={str(key):build(groups[key],depth+1) for key in sorted(groups)})
        return node
    tree=build(rows,0)
    return tree,{'candidate_count':len(candidates),'leaf_count':leaves[0]}

def forced(rows,task,depth=0):
    steps=[] if task=='NULL' else [0] if task=='SINGLE_TARGET' else [0,1] if task=='PARITY2' else [0,1,2]
    node={'n':sum(r['w'] for r in rows),'depth':depth,'counts':counts(rows),'features':None}
    if depth<len(steps):
        fs=[steps[depth]]; groups=defaultdict(list)
        for r in rows: groups[packed(r,fs)].append(r)
        node.update(features=fs,children={str(k):forced(v,task,depth+1) for k,v in sorted(groups.items())})
    return node

def base(rows):
    return [[(n+.25)/(sum(row)+1) for n in row] for row in counts(rows)]

def path_and_leaf(row,tree):
    path=[]; node=tree
    while node['features'] is not None:
        k=str(packed(row,node['features'])); path.append(k)
        if k not in node['children']: return tuple(path),None
        node=node['children'][k]
    return tuple(path),node

def distribution(row,tree,p0):
    _,node=path_and_leaf(row,tree); q=row['q']
    if tree['features'] is None or node is None: return p0[q]
    c=node['counts'][q]; n=sum(c)
    return [(cell+32*p)/(n+32) for cell,p in zip(c,p0[q])]

def gate(rows,tree,p0):
    evidence=[0.,0.]
    for r in rows:
        p=distribution(r,tree,p0)
        evidence[r['q']]+=r['w']*math.log2(p[r['y']]/p0[r['q']][r['y']])
    gamma=[1/(1+2**max(-1023,min(1023,10-d))) for d in evidence]
    return evidence,gamma

def summary(rows,tree,p0,gamma):
    raw=mixed=0.; signatures=[]
    for r in rows:
        p=distribution(r,tree,p0); q=r['q']; g=gamma[q]
        final=[(1-g)*b+g*v for b,v in zip(p0[q],p)]
        assert all(0<v<=1 for v in final) and abs(sum(final)-1)<1e-12 and abs(sum(p)-1)<1e-12
        raw-=r['w']*math.log2(p[r['y']]); mixed-=r['w']*math.log2(final[r['y']])
        signatures.append((tuple(p),tuple(final)))
    n=sum(r['w'] for r in rows)
    return {'raw_bits_per_event':raw/n,'mixed_bits_per_event':mixed/n},signatures

def ledger(rows,tree,block=None):
    output=Counter()
    for r in rows:
        path,node=path_and_leaf(r,tree); assert node is not None
        w=r['w'] if block is None else r['w']//4+(block<r['w']%4)
        output[(path,r['q'],r['y'])]+=w
    return output

def tree_stats(tree):
    nodes=[]
    def walk(node):
        nodes.append(node)
        for child in node.get('children',{}).values(): walk(child)
    walk(tree)
    return {'nodes':len(nodes),'leaves':sum(n['features'] is None for n in nodes),
            'source_A_used':any(any(i!=3 for i in n['features']) for n in nodes if n['features']),
            'selected_tuples':[[NAMES[i] for i in n['features']] for n in nodes if n['features']],
            'leaf_output_entries':sum(sum(cell>0 for row in n['counts'] for cell in row) for n in nodes if n['features'] is None)}

def verdict(cases,checks):
    p2=cases['PARITY2']; one=cases['SINGLE_TARGET']; three=cases['PARITY3']; null=cases['NULL']
    m=lambda d,k:d[k]['mixed_bits_per_event']
    gates={'PARITY2_joint_gain':m(p2,'JOINT2')<=.05 and m(p2,'SINGLE')-m(p2,'JOINT2')>=.9,
           'PARITY2_source_and_forced_equivalence':p2['JOINT2']['source_A_used'] and checks['PARITY2_forced_exact'],
           'SINGLE_TARGET_no_extra_effect':abs(m(one,'JOINT2')-m(one,'SINGLE'))<=1e-10 and m(one,'SINGLE')<=.05,
           'NULL_fallback':all(abs(v['mixed_bits_per_event']-2)<=1e-10 and max(v['gamma'])<=.001 and v['leaves']==1 for v in null.values()),
           'EXPECTED_ORDER_LIMIT':all(three[k]['raw_bits_per_event']>=1 and three[k]['leaves']==1 for k in ('SINGLE','JOINT2'))
                and m(three,'JOINT3')<=.06 and m(three,'JOINT2')-m(three,'JOINT3')>=.9,
           'code_views_equal':all(checks[k+'_jamo_exact'] for k in TASKS),
           'fixed_structure_compose':checks['all_compose_exact'],
           'source_surface_holdout':checks['source_surfaces_disjoint']}
    return ('JOINT_SELECTION_MODULE_PASS_WITH_ORDER_LIMIT' if all(gates.values()) else 'MODULE_GATE_FAIL'),gates

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    cases={}; models={}; checks={'all_compose_exact':True,'source_surfaces_disjoint':True}
    for task in TASKS:
        grow=records(task,'GROW'); cal=records(task,'CAL'); dev=records(task,'DEV'); p0=base(grow)
        gs={r[k] for r in grow for k in ('a','b')}; ds={r[k] for r in dev for k in ('a','b')}
        checks['source_surfaces_disjoint'] &= not bool(gs&ds)
        output={}; signatures={}; saved={}
        for method in (*METHODS,'FORCED_SINGLE'):
            view='JAMO' if method=='JAMO_JOINT2' else 'TRUE'
            gg=records(task,'GROW',view); cc=records(task,'CAL',view); dd=records(task,'DEV',view)
            if method=='FORCED_SINGLE': tree=forced(gg,task); stats={'candidate_count':0}
            else: tree,stats=train(gg,*METHODS[method])
            evidence,gamma=gate(cc,tree,p0); measure,sgn=summary(dd,tree,p0,gamma)
            output[method]={**measure,**tree_stats(tree),**stats,'evidence_bits':evidence,'gamma':gamma}
            signatures[method]=sgn; saved[method]=tree
            combined=Counter()
            for block in range(4): combined.update(ledger(gg,tree,block))
            assert combined==ledger(gg,tree)
        checks[task+'_jamo_exact']=signatures['JOINT2']==signatures['JAMO_JOINT2']
        if task in ('PARITY2','PARITY3'):
            reference='JOINT2' if task=='PARITY2' else 'JOINT3'
            checks[task+'_forced_exact']=signatures[reference]==signatures['FORCED_SINGLE']
            assert checks[task+'_forced_exact']
        cases[task]=output; models[task]=saved
    status,gates=verdict(cases,checks)
    (HERE/'MODEL.json').write_text(json.dumps(models,indent=2),encoding='utf8')
    result={'status':status,'gates':gates,'cases':cases,'checks':checks,'model_sha256':sha(HERE/'MODEL.json'),
            'logical_events_each_task':{'GROW':8192,'LOCAL_CAL':1024,'DEV':1024},
            'canonical_source_flag_indices_MSB':{'A':[2,3,23],'B':[2]},
            'legal_output_glyphs':['가','나','다','라'],
            'claim_boundary':'designed balanced relation carrier, not natural LM or GLIM-exclusive quality'}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({'status':status,'gates':gates,'cases':{t:{k:{f:v[f] for f in ('raw_bits_per_event','mixed_bits_per_event','leaves','selected_tuples')} for k,v in c.items()} for t,c in cases.items()}}))

if __name__=='__main__': main()
