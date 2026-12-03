"""Exact finite counterexamples for selection, not a language-model experiment."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,hashlib,time
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fstr(x):return str(x)

def main():
    start=time.perf_counter();cpu=time.process_time()
    lock=json.loads((ROOT/'LOCK.json').read_text(encoding='utf-8'))
    assert all(sha(Path(p))==h for p,h in lock['inputs'].items())
    assert all(sha(ROOT/p)==h for p,h in lock['sources'].items())
    codes=json.loads(Path(lock['codec']).read_text(encoding='utf-8'))['native58']
    assert len(codes)==11172 and len(set(codes))==11172
    glyphs=[chr(0xAC00+c*588+v*28) for c in (0,2) for v in (0,4)]
    values=[codes[ord(g)-0xAC00] for g in glyphs]
    parity=[0,1,1,0];flipped=[1-x for x in parity]
    def histogram(keys,labels):return sorted(Counter(zip(keys,labels)).items())
    for bit in range(58):
        keys=[(value>>bit)&1 for value in values]
        assert histogram(keys,parity)==histogram(keys,flipped)
        for key in set(keys):
            labels=[p for k,p in zip(keys,parity) if k==key]
            assert labels.count(0)==labels.count(1)
    fields=[(v>>37,(v>>23)&16383,v&((1<<23)-1)) for v in values]
    for f in range(3):assert histogram([v[f] for v in fields],parity)==histogram([v[f] for v in fields],flipped)
    assert histogram([(v[0],v[1]) for v in fields],parity)!=histogram([(v[0],v[1]) for v in fields],flipped)
    # Any reversible recoding keeps this witness; no Native-exclusive claim.
    packed=[((ord(g)-0xAC00)//588<<10)|(((ord(g)-0xAC00)//28)%21<<5)|((ord(g)-0xAC00)%28) for g in glyphs]
    assert len(set(packed))==4
    bases=[F(1,4),F(1,2),F(3,4)]
    def evidence(sequence):
        counts=[0,0];qproduct=F(1);bproduct=F(1)
        for t,y in enumerate(sequence):
            by=bases[t] if y==0 else 1-bases[t]
            q=(counts[y]+by)/(sum(counts)+1)
            qproduct*=q;bproduct*=by;counts[y]+=1
        return counts,qproduct,bproduct,qproduct/bproduct
    left=evidence([0,0,1]);right=evidence([0,1,0])
    assert left[0]==right[0]==[2,1]
    assert left[-1]==F(1,2) and right[-1]==F(7,18)
    # Homogeneous filter identity, with positive fixed gates and emissions.
    v=[F(2),F(3)];e=[F(4,5),F(1,5)];write=F(1,2);source=1
    total=sum(v);z=sum(a*b for a,b in zip(v,e));q=z/total
    normalized=[a/total for a in v]
    posterior=[a*b/q for a,b in zip(normalized,e)]
    direct=[(1-write)*a+(write if i==source else 0) for i,a in enumerate(posterior)]
    homogeneous=[(1-write)*a*b+(write*z if i==source else 0) for i,(a,b) in enumerate(zip(v,e))]
    assert sum(homogeneous)==z
    assert direct==[a/z for a in homogeneous]
    assert q==F(11,25) and direct==[F(4,11),F(7,11)]
    # Unchanged observed glyph/emission does not imply unchanged filter state.
    initial=[F(1,2),F(1,2)]
    q1=sum(a*b for a,b in zip(initial,e))
    post=[a*b/q1 for a,b in zip(initial,e)]
    nextstate=[(1-write)*a+(write if i==source else 0) for i,a in enumerate(post)]
    q2=sum(a*b for a,b in zip(nextstate,e))
    assert q1==F(1,2) and q2==F(11,25) and q1!=q2
    result={'status':'PASS_EXACT_DESIGN_WITNESSES','scope':'finite mathematical diagnostics; zero natural training/prediction/speed trials',
            'glyphs':glyphs,'native_codewords':values,'single_bit_marginals_equal':58,'field_marginals_equal':3,
            'joint_cv_conditionals_different':True,
            'dynamic_base':{'same_final_counts':left[0],'AAB_evidence':fstr(left[-1]),'ABA_evidence':fstr(right[-1])},
            'homogeneous':{'q':fstr(q),'same_normalized_write_state':[fstr(x) for x in direct]},
            'unchanged_input_filter':{'q1':fstr(q1),'q2':fstr(q2)},
            'child_wall_seconds':time.perf_counter()-start,'child_cpu_seconds':time.process_time()-cpu}
    with (ROOT/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({'status':result['status'],'wall_seconds':result['child_wall_seconds']}))
if __name__=='__main__':main()
