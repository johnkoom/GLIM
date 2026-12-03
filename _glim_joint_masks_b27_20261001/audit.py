"""B27 independent repeated-event/Fraction/conditional-KL proof checker."""
import hashlib,itertools,json,math,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(ROOT))
from glim_encoder import CONSONANT_BITS,VOWEL_BITS,encode_syllable
CHO=['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
VOW=['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
TASKS=('SINGLE_TARGET','PARITY2','PARITY3','NULL')
METHODS={'CURRENT':(1,(3,)),'SINGLE':(1,tuple(range(10))),'JOINT2':(2,tuple(range(10))),'JOINT3':(3,tuple(range(10))),'JAMO_JOINT2':(2,tuple(range(10)))}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def code(char):
    z=ord(char)-0xac00; c=CHO[z//588]; v=VOW[z%588//28]; t=z%28
    cb=CONSONANT_BITS[c]; vb=VOWEL_BITS[v]; tb='' if t==0 else CONSONANT_BITS['ㄱ']
    assert t in (0,1)
    text=format(len(cb),'05b')+cb.ljust(16,'0')+format(len(vb),'04b')+vb.ljust(10,'0')+format(len(tb),'05b')+tb.ljust(18,'0')
    assert len(text)==58 and text==encode_syllable(char)
    return text

def sample(task,stage):
    total=8192 if stage=='GROW' else 1024; repeated=Counter(); surfaces=set()
    for first,second,third,b in itertools.product(range(2),repeat=4):
        ci={(0,0):11,(0,1):5,(1,0):0,(1,1):3}[first,second]
        a=chr(0xac00+ci*588+third*28+(stage=='DEV'))
        bb=chr(0xac00+(0 if b else 11)*588+(8 if stage=='DEV' else 0)*28)
        surfaces.update((a,bb)); ac,bc=code(a),code(bb)
        raw=[int(ac[i]) for i in (2,3,23)]+[int(bc[2])]
        assert raw==[first,second,third,b]
        x=tuple(raw+[raw[i]*(1-b) for i in []])
        x=tuple(raw+[first*(1-b),(1-first)*b,second*(1-b),(1-second)*b,third*(1-b),(1-third)*b])
        ys=list(range(4)) if task=='NULL' else [2*b+(first if task=='SINGLE_TARGET' else (first+second)%2 if task=='PARITY2' else (first+second+third)%2)]
        for y in ys:
            for _ in range(total//(16*len(ys))): repeated[x,b,y]+=1
    assert sum(repeated.values())==total
    return [(x,q,y,n) for (x,q,y),n in repeated.items()],surfaces

def histogram(rows):
    c=Counter()
    for x,q,y,n in rows: c[q,y]+=n
    return c

def matrix(c): return [[c[q,y] for y in range(4)] for q in range(2)]

def partition(rows,fs):
    groups=defaultdict(list)
    for r in rows: groups[sum(r[0][f]*(2**i) for i,f in enumerate(fs))].append(r)
    return groups

def information(rows,groups):
    pc=histogram(rows); pn=Counter()
    for (q,y),n in pc.items(): pn[q]+=n
    bits=0.
    for subset in groups.values():
        cc=histogram(subset); cn=Counter()
        for (q,y),n in cc.items(): cn[q]+=n
        for (q,y),n in cc.items(): bits+=n*math.log2(float(Fraction(n,cn[q])/Fraction(pc[q,y],pn[q])))
    return bits

def check_tree(rows,node,method,task):
    count_nodes=0; allocated=[1]; selected=[]; leaves=[]
    if method!='FORCED_SINGLE':
        arity,available=METHODS[method]
        candidates=[c for size in range(1,arity+1) for c in itertools.combinations(available,size)]
    else: candidates=[]
    def walk(subset,current,depth,path):
        nonlocal count_nodes
        count_nodes+=1; n=sum(r[3] for r in subset)
        assert current['n']==n and current['depth']==depth and current['counts']==matrix(histogram(subset))
        fs=current['features']
        if method=='FORCED_SINGLE':
            expected=[] if task=='NULL' else [0] if task=='SINGLE_TARGET' else [0,1] if task=='PARITY2' else [0,1,2]
            assert fs==([expected[depth]] if depth<len(expected) else None)
        elif depth<3:
            scores=[]
            for features in candidates:
                groups=partition(subset,features); k=len(groups)
                if k<2 or allocated[0]+k-1>8 or any(sum(r[3] for r in group)<512 for group in groups.values()): continue
                gain=information(subset,groups); penalty=math.log2(len(candidates))+math.log2(n)+1
                scores.append((gain/(k-1)-penalty,features,gain,penalty))
            best=max([0.]+[s[0] for s in scores])
            if fs is None: assert best<=1e-7
            else:
                item=next(s for s in scores if s[1]==tuple(fs))
                assert item[0]>0 and item[0]>=best-1e-7
                for key,v in zip(('score','gain_bits','penalty'),(item[0],item[2],item[3])): assert abs(current[key]-v)<1e-7
        else: assert fs is None
        if fs is None: leaves.append((path,histogram(subset))); return
        groups=partition(subset,fs); allocated[0]+=len(groups)-1; selected.append(fs)
        assert set(current['children'])=={str(k) for k in groups}
        for key in sorted(groups): walk(groups[key],current['children'][str(key)],depth+1,path+(str(key),))
    walk(rows,node,0,())
    assert len(leaves)<=8
    stats={'nodes':count_nodes,'leaves':len(leaves),'source_A_used':any(f!=3 for fs in selected for f in fs),
           'leaf_output_entries':sum(len(c) for p,c in leaves)}
    return stats,leaves

def raw_probability(x,q,tree,p0):
    node=tree; path=[]
    while node['features'] is not None:
        key=str(sum(x[f]*(2**i) for i,f in enumerate(node['features']))); path.append(key)
        node=node['children'][key]
    if tree['features'] is None: p=p0[q]
    else:
        c=node['counts'][q]; p=[(Fraction(n)+32*v)/(sum(c)+32) for n,v in zip(c,p0[q])]
    assert sum(p)==1 and all(v>0 for v in p)
    return p,tuple(path)

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); models=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    assert sha(HERE/'MODEL.json')==result['model_sha256']
    proof={}; surfaces_checked=True
    for task in TASKS:
        g,gs=sample(task,'GROW'); c,cs=sample(task,'CAL'); d,ds=sample(task,'DEV')
        assert gs.isdisjoint(ds); surfaces_checked &=gs.isdisjoint(ds)
        hc=histogram(g)
        p0={q:[Fraction(4*hc[q,y]+1,4*(sum(hc[q,v] for v in range(4))+1)) for y in range(4)] for q in range(2)}
        signatures={}
        for method,tree in models[task].items():
            stats,leaves=check_tree(g,tree,method,task); measured=result['cases'][task][method]
            assert all(measured[k]==v for k,v in stats.items())
            evidence=[0.,0.]
            for x,q,y,n in c:
                p,_=raw_probability(x,q,tree,p0); evidence[q]+=n*math.log2(float(p[y]/p0[q][y]))
            gamma=[1/(1+2**max(-1023,min(1023,10-v))) for v in evidence]
            assert all(abs(a-b)<1e-8 for a,b in zip(evidence,measured['evidence_bits']))
            assert all(abs(a-b)<1e-10 for a,b in zip(gamma,measured['gamma']))
            raw=mixed=0.; sig=[]
            for x,q,y,n in d:
                p,_=raw_probability(x,q,tree,p0); final=[(1-gamma[q])*float(b)+gamma[q]*float(a) for a,b in zip(p,p0[q])]
                assert abs(sum(final)-1)<1e-12 and all(v>0 for v in final)
                raw-=n*math.log2(float(p[y])); mixed-=n*math.log2(final[y]); sig.append(tuple(p))
            assert abs(raw/1024-measured['raw_bits_per_event'])<1e-10 and abs(mixed/1024-measured['mixed_bits_per_event'])<1e-10
            signatures[method]=sig
            whole=Counter(); chunks=[Counter() for _ in range(4)]; offset=0
            for x,q,y,n in g:
                p,path=raw_probability(x,q,tree,p0)
                for _ in range(n):
                    whole[path,q,y]+=1; chunks[offset//2048][path,q,y]+=1; offset+=1
            joined=Counter()
            for chunk in chunks: joined.update(chunk)
            expected=Counter({(path,q,y):n for path,hist in leaves for (q,y),n in hist.items()})
            assert joined==whole==expected
        assert signatures['JOINT2']==signatures['JAMO_JOINT2']
        if task in ('PARITY2','PARITY3'): assert signatures['JOINT2' if task=='PARITY2' else 'JOINT3']==signatures['FORCED_SINGLE']
        proof[task]='all candidates, repeated-event counters, exact probabilities, frozen gate, compose: PASS'
    cc=result['cases']; mix=lambda task,method:cc[task][method]['mixed_bits_per_event']
    gates={
       'PARITY2_joint_gain':mix('PARITY2','JOINT2')<=.05 and mix('PARITY2','SINGLE')-mix('PARITY2','JOINT2')>=.9,
       'PARITY2_source_and_forced_equivalence':cc['PARITY2']['JOINT2']['source_A_used'],
       'SINGLE_TARGET_no_extra_effect':abs(mix('SINGLE_TARGET','JOINT2')-mix('SINGLE_TARGET','SINGLE'))<=1e-10 and mix('SINGLE_TARGET','SINGLE')<=.05,
       'NULL_fallback':all(abs(v['mixed_bits_per_event']-2)<=1e-10 and max(v['gamma'])<=.001 and v['leaves']==1 for v in cc['NULL'].values()),
       'EXPECTED_ORDER_LIMIT':all(cc['PARITY3'][k]['raw_bits_per_event']>=1 and cc['PARITY3'][k]['leaves']==1 for k in ('SINGLE','JOINT2')) and mix('PARITY3','JOINT3')<=.06 and mix('PARITY3','JOINT2')-mix('PARITY3','JOINT3')>=.9,
       'code_views_equal':True,'fixed_structure_compose':True,'source_surface_holdout':bool(surfaces_checked)}
    assert gates==result['gates']
    status='JOINT_SELECTION_MODULE_PASS_WITH_ORDER_LIMIT' if all(gates.values()) else 'MODULE_GATE_FAIL'
    assert status==result['status']
    output={'status':'PASS','task_proofs':proof,'prespecified_status':status,'source_holdout':'PASS',
            'TRUE_JAMO_pointwise_exact':'PASS','FORCED_SINGLE_matched_leaf_probabilities':'PASS',
            'claim_boundary':'synthetic selection kernel only; 2-condition order limit is confirmed',
            'result_sha256':sha(HERE/'RESULT.json')}
    (HERE/'AUDIT.json').write_text(json.dumps(output,indent=2),encoding='utf8'); print(json.dumps(output))

if __name__=='__main__': main()
