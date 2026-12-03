"""Independent packed-state parser and scalar joint-query audit. No joint/core import."""
import hashlib
import io
import json
import math
import random
import struct
import sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREV=ROOT/'_glim_natural_soft_rules_20260909'
sys.path.insert(0,str(ROOT))
import glim_encoder


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text(encoding='utf8'))
def role(y): return y//588,y//28%21,y%28
def expected_query(row,p):
    return sum(n for y,n in row.items() if all(want is None or want==actual for want,actual in zip(p,role(y))))


def main():
    assert not (HERE/'INDEPENDENT_AUDIT.json').exists()
    start=load(HERE/'START.json'); result=load(HERE/'RESULT.json')
    assert all(sha(p)==h for p,h in start['protected'].items())
    assert all(sha(HERE/p)==h for p,h in start['sources'].items())
    expected={(r['group'],r['x']):{int(y):n for y,n in r['counts'].items()} for r in load(PREV/'TOKEN_COUNTS.json')}
    queries=load(HERE/'QUERIES.json'); answers=load(HERE/'ANSWERS.json')
    reference=[expected_query(expected[tuple(c)],p) for c,p in queries]
    assert len(reference)==15744
    assert all(values==reference for values in answers.values())
    canonical=[int(glim_encoder.encode_syllable(chr(44032+i)),2) for i in range(11172)]
    reverse={v:i for i,v in enumerate(canonical)}
    fields=[[canonical[i*588]>>37 for i in range(19)],
            [canonical[i*28]>>23&16383 for i in range(21)],
            [canonical[i]&8388607 for i in range(28)]]
    payload=b''.join(struct.pack('<I',v) for group in fields for v in group)
    perm=list(range(11172)); random.Random(96094).shuffle(perm)
    inverse=[0]*11172
    for i,j in enumerate(perm): inverse[j]=i
    state_counts={}; posting_masks=0; cells=0; totals=0
    for name in answers:
        path=HERE/(name+'.bin')
        assert sha(path)==result['metadata'][name]['sha256']
        assert path.stat().st_size==result['metadata'][name]['actual_file_bytes']
        f=io.BytesIO(path.read_bytes()); magic=f.read(4)
        output={}
        if magic in (b'SCN1',b'CUB1'):
            nrows,width=struct.unpack('<IB',f.read(5))
            for _ in range(nrows):
                group,x,n=struct.unpack('<BHH',f.read(5)); key=group,x; row={}
                for _ in range(n):
                    if magic==b'SCN1':
                        y=struct.unpack('<H',f.read(2))[0]
                        row[y]=int.from_bytes(f.read(width),'little')
                    else:
                        p=tuple(None if a==255 else a for a in f.read(3))
                        value=int.from_bytes(f.read(width),'little')
                        assert value==expected_query(expected[key],p)
                        if None not in p: row[p[0]*588+p[1]*28+p[2]]=value
                output[key]=row
        else:
            assert magic==b'BSI1'
            which,nrows,clen=struct.unpack('<BII',f.read(9))
            assert ('TRUE58','JAMO15','ID14','SHUFFLE58')[which]==name
            encoded_codec=f.read(clen)
            correct_codec=(payload if name in ('TRUE58','SHUFFLE58') else b'')
            if name=='SHUFFLE58': correct_codec+=struct.pack('<11172H',*perm)+struct.pack('<11172H',*inverse)
            assert encoded_codec==correct_codec
            key_bytes=8 if name in ('TRUE58','SHUFFLE58') else 2
            field_bytes=4 if key_bytes==8 else 1
            def decode(code):
                if name=='ID14': return code
                if name=='JAMO15':
                    c,j,t=code>>10,code>>5&31,code&31
                    assert c<19 and j<21 and t<28
                    return c*588+j*28+t
                y=reverse[code]
                return inverse[y] if name=='SHUFFLE58' else y
            for _ in range(nrows):
                group=f.read(1)[0]; x=decode(int.from_bytes(f.read(key_bytes),'little'))
                n,planes_n,total=struct.unpack('<HBQ',f.read(11)); byte_n=(n+7)//8
                ids=[decode(int.from_bytes(f.read(key_bytes),'little')) for _ in range(n)]
                planes=[int.from_bytes(f.read(byte_n),'little') for _ in range(planes_n)]
                assert len(set(ids))==n and all(v<2**n for v in planes)
                row={y:sum(2**k for k,v in enumerate(planes) if (v//2**i)%2) for i,y in enumerate(ids)}
                assert sum(row.values())==total; totals+=1
                for part in range(3):
                    correct=defaultdict(int)
                    for i,y in enumerate(ids):
                        r=role(y)[part]
                        label=fields[part][r] if field_bytes==4 else r
                        correct[label]+=2**i
                    saved={}
                    for _ in range(f.read(1)[0]):
                        label=int.from_bytes(f.read(field_bytes),'little')
                        bits=int.from_bytes(f.read(byte_n),'little')
                        assert label not in saved; saved[label]=bits
                    assert saved==dict(correct)
                    posting_masks+=len(saved)
                output[group,x]=row; cells+=len(row)
        assert not f.read(1)
        assert output==expected
        state_counts[name]=output
    # Interpret actual query answers in the unchanged natural TOKEN smoothing equation.
    base=load(PREV/'BASE_COUNTS.json')
    counts={int(k):v for k,v in base['count'].items()}
    groups=[{int(k):v for k,v in row.items()} for row in base['groups']]
    global_h=sum(n for y,n in counts.items() if 44032<=y<55204)
    probability_checks=0; max_probability_error=0.
    point_indices=[i for i,(_,p) in enumerate(queries) if None not in p][:512]
    saved_probabilities=[]
    for i in point_indices:
        c,p=queries[i]; context=tuple(c); y=p[0]*588+p[1]*28+p[2]; code=y+44032; group=8+c[0]
        bp=(groups[group].get(code,0)+64*(counts.get(code,0)+1/1112065)/(base['n']+1))/(base['ng'][group]+64)
        hp=(base['hg'][group]+64*(global_h+11172/1112065)/(base['n']+1))/(base['ng'][group]+64)
        n=sum(expected[context].values())
        ref=hp*(reference[i]+16*bp/hp)/(n+16)
        for name in answers:
            own_n=sum(state_counts[name][context].values())
            actual=hp*(answers[name][i]+16*bp/hp)/(own_n+16)
            assert actual>0 and abs(actual-ref)<1e-14
            max_probability_error=max(max_probability_error,abs(actual-ref)); probability_checks+=1
        saved_probabilities.append(dict(query_index=i,probability=ref))
    for name,r in result['natural'].items():
        assert len(r['raw_round_seconds'])==len(r['kernel_round_seconds'])==5
        assert r['queries']==15744
    assert all(sha(p)==h for p,h in start['protected'].items())
    inventory={p.name:sha(p) for p in HERE.iterdir() if p.is_file() and not p.name.startswith('WATCH_')}
    result_a=dict(status='PASS_INDEPENDENT_PACKED_JOINT_COUNTS_AND_QUERY_AUDIT',
        decoded_bit_counter_cells=cells,decoded_context_totals=totals,verified_posting_masks=posting_masks,
        verified_natural_query_answers=len(queries)*len(answers),query_answer_mismatches=0,
        prior_prediction_formula_checks=probability_checks,max_formula_probability_error=max_probability_error,
        raw_lm_scores_remeasured=False,protected_files_unchanged=True,probability_examples=saved_probabilities,
        result_sha256=sha(HERE/'RESULT.json'),auditor_sha256=sha(Path(__file__)),evidence_sha256=inventory)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f: json.dump(result_a,f,separators=(',',':'))
    print(json.dumps({k:v for k,v in result_a.items() if k not in ('probability_examples','evidence_sha256')}))


if __name__=='__main__': main()
