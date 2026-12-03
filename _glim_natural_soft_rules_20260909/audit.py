"""Independent scalar-count and probability audit; does not import core/run.

Reuses only the pre-existing canonical encoder as the format authority.
No parameter fitting/selection from TEST and no output from the run is overwritten.
"""
import hashlib
import json
import math
import random
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
import glim_encoder

END = 0x110000
SYLLABLES = 11172
UNIVERSE = 1112065
ARMS = ('BASE','TOKEN','TRUE58','JAMO15','ID14','SHUFFLE58','TRUE58_NO_RELATION')
MIX = (0.,1/16,1/8,1/4,1/2,1.)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name): return json.loads((HERE/name).read_text(encoding='utf8'))
def is_h(c): return 44032 <= c < 55204
def category(c): return 0 if c==-1 else 1 if chr(c).isspace() else 2 if is_h(c) else 3


def sequence(records):
    out=[]
    for record in records:
        text=[ord(c) for c in record['text']]
        for i, target in enumerate(text+[END]):
            previous = text[i-1] if i else -1
            older = text[i-2] if i>1 else -1
            group = 4*category(previous)+category(older)
            out.append((group,previous,target,record['document_id']))
    return out


def int_counter(o): return Counter({int(k):v for k,v in o.items()})


def main():
    assert not (HERE/'INDEPENDENT_AUDIT.json').exists()
    manifest,lock,result,predictions = [load(n) for n in ('MANIFEST.json','MODEL_LOCK.json','RESULT.json','PREDICTIONS.json')]
    before = {p.name:sha(p) for p in HERE.iterdir() if p.is_file() and not p.name.startswith('WATCH_')}
    assert sha(HERE/'MODEL_LOCK.json')==result['model_lock_sha256']
    assert sha(HERE/'MANIFEST.json')==lock['input_manifest_sha256']
    assert all(sha(HERE/p)==h for p,h in lock['source_sha256'].items())
    assert all(sha(HERE/p)==h for p,h in lock['frozen_files'].items())
    assert all(sha(p)==h for p,h in lock['protected'].items())
    old_ids,old_text=set(),set()
    for path,h in manifest['prior_inputs_sha256'].items():
        assert sha(path)==h
        for line in Path(path).read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            old_ids.add(row['document_id'])
            if row['text'].strip(): old_text.add(row['text'])
    rows,ev,selected_ids,selected_text={}, {}, set(), set()
    for split,meta in manifest['splits'].items():
        path=HERE/(split+'.jsonl')
        assert sha(path)==meta['sha256']
        rows[split]=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines()]
        ids={r['document_id'] for r in rows[split]}
        texts={r['text'] for r in rows[split] if r['text'].strip()}
        assert not ids & (selected_ids|old_ids)
        assert not texts & (selected_text|old_text)
        selected_ids |= ids; selected_text |= texts
        assert sum(len(r['text']) for r in rows[split])==meta['raw_scalars']
        assert len(rows[split])==meta['paragraphs']
        ev[split]=sequence(rows[split])
        assert len(ev[split])==meta['prediction_events']
    canonical=[int(glim_encoder.encode_syllable(chr(44032+i)),2) for i in range(SYLLABLES)]
    perm=list(range(SYLLABLES)); random.Random(96094).shuffle(perm)
    inverse=[0]*SYLLABLES
    for i,j in enumerate(perm): inverse[j]=i
    books={'TRUE58':canonical,'TRUE58_NO_RELATION':canonical,
           'SHUFFLE58':[canonical[j] for j in perm],
           'JAMO15':[((i//588)<<10)|((i//28%21)<<5)|(i%28) for i in range(SYLLABLES)],
           'ID14':list(range(SYLLABLES))}
    widths={name:(14 if name=='ID14' else 15 if name=='JAMO15' else 58) for name in books}
    fields58=[[canonical[i*588]>>37 for i in range(19)],
              [canonical[i*28]>>23&16383 for i in range(21)],
              [canonical[i]&8388607 for i in range(28)]]
    codec_payload=b''.join(struct.pack('<I',v) for field in fields58 for v in field)
    for name in books:
        payload = b'' if widths[name]<58 else codec_payload
        if name=='SHUFFLE58':
            payload += struct.pack('<11172H',*perm)+struct.pack('<11172H',*inverse)
        assert (HERE/(name+'_CODEC.bin')).read_bytes()==payload
    base_saved=load('BASE_COUNTS.json')
    global_counts=Counter(y for _,_,y,_ in ev['TRAIN'])
    group_counts=[Counter(y for s,_,y,_ in ev['TRAIN'] if s==k) for k in range(16)]
    assert int_counter(base_saved['count'])==global_counts
    assert [int_counter(r) for r in base_saved['groups']]==group_counts
    totals=[sum(c.values()) for c in group_counts]
    hn=[sum(n for y,n in c.items() if is_h(y)) for c in group_counts]
    total=sum(global_counts.values())
    ht=sum(n for y,n in global_counts.items() if is_h(y))
    assert (base_saved['n'],base_saved['ng'],base_saved['h'],base_saved['hg'])==(total,totals,ht,hn)
    def base_probability(group,y):
        return (group_counts[group][y]+64*(global_counts[y]+1/UNIVERSE)/(total+1))/(totals[group]+64)
    def hangul_mass(group):
        return (hn[group]+64*(ht+SYLLABLES/UNIVERSE)/(total+1))/(totals[group]+64)
    token=defaultdict(Counter)
    for group,x,y,_ in ev['TRAIN']:
        if is_h(x) and is_h(y): token[group%4,x-44032][y-44032] += 1
    saved_token={(r['group'],r['x']):int_counter(r['counts']) for r in load('TOKEN_COUNTS.json')}
    assert dict(token)==saved_token
    nt={key:sum(c.values()) for key,c in token.items()}
    assert all(r['n']==nt[r['group'],r['x']] for r in load('TOKEN_COUNTS.json'))
    counts={}
    counter_cells=0
    for name,book in books.items():
        width=widths[name]
        scalar_bits=[tuple(int(c) for c in format(v,f'0{width}b')[::-1]) for v in book]
        table=[[[0,0,0,0] for _ in range(width)] for _ in range(4)]
        for group,x,y,_ in ev['TRAIN']:
            if is_h(x) and is_h(y):
                xs,ys=scalar_bits[x-44032],scalar_bits[y-44032]
                for j,(a,b) in enumerate(zip(xs,ys)):
                    if name=='TRUE58_NO_RELATION': a=0
                    table[group%4][j][a*2+b] += 1
        saved=load(name+'_COUNTS.json')
        assert saved['counts']==table and saved['width']==width
        counts[name]=table
        counter_cells += width*16
    cache={}
    def distribution(name,group,x,scale):
        key=name,group,x,scale
        if key in cache: return cache[key]
        code=books[name][x]
        chances=[]
        for bit,obs in enumerate(counts[name][group]):
            a=0 if name=='TRUE58_NO_RELATION' else (code//2**bit)%2
            odds=((obs[a*2+1]+.5)/(obs[a*2]+.5))**scale
            chances.append(odds/(1+odds))
        if name=='ID14':
            # Independent Bernoulli CDF: disjoint prefixes below the upper limit.
            mass,prefix=0.,1.
            for bit in range(13,-1,-1):
                p=chances[bit]
                if (SYLLABLES-1)//2**bit%2:
                    mass += prefix*(1-p)
                    prefix *= p
                else: prefix *= 1-p
            value=chances,mass+prefix,None
        else:
            fields=fields58 if widths[name]==58 else [range(19),range(21),range(28)]
            shifts,lengths=((37,23,0),(21,14,23)) if widths[name]==58 else ((10,5,0),(5,5,5))
            part_probs=[]
            mass=1.
            for values,shift,length in zip(fields,shifts,lengths):
                weights=[math.prod(chances[shift+b] if (v//2**b)%2 else 1-chances[shift+b]
                                   for b in range(length)) for v in values]
                subtotal=sum(weights)
                mass *= subtotal
                part_probs.append([w/subtotal for w in weights])
            value=chances,mass,part_probs
        cache[key]=value
        return value
    def q_probability(name,group,x,y,scale,bh):
        if name=='TOKEN':
            key=group,x
            return (token.get(key,{}).get(y,0)+16*bh)/(nt.get(key,0)+16)
        chances,mass,parts=distribution(name,group,x,scale)
        if parts is None:
            return math.prod(p if (y//2**b)%2 else 1-p for b,p in enumerate(chances))/mass
        i=perm[y] if name=='SHUFFLE58' else y
        return parts[0][i//588]*parts[1][i//28%21]*parts[2][i%28]
    enumeration_max_error=0.
    for name in books:
        scale=lock['settings'][name]['scale']
        for group,x in ((1,0),(2,4444)):
            chances,mass,parts=distribution(name,group,x,scale)
            enumerated=[math.prod(p if (code//2**b)%2 else 1-p for b,p in enumerate(chances)) for code in books[name]]
            z=sum(enumerated)
            assert abs(mass-z)<1e-10
            err=max(abs(w/z-q_probability(name,group,x,y,scale,0)) for y,w in enumerate(enumerated))
            assert err<1e-10
            enumeration_max_error=max(enumeration_max_error,err)
    # Verify development grid and choice using CAL alone.
    calibration_max_error=0.
    for name in ARMS[1:]:
        best=None
        for scale in ((1.,) if name=='TOKEN' else (.5,1.,2.)):
            losses=[[0.]*6 for _ in range(4)]
            for group,x,y,_ in ev['CAL']:
                if not (is_h(x) and is_h(y)): continue
                b,h=base_probability(group,y),hangul_mass(group)
                q=q_probability(name,group%4,x-44032,y-44032,scale,b/h)
                for j,w in enumerate(MIX): losses[group%4][j] -= math.log2(b*(1-w)+h*q*w)
            chosen=[min(range(6),key=lambda j:losses[k][j]) for k in range(4)]
            loss=sum(losses[k][j] for k,j in enumerate(chosen))
            row=dict(scale=scale,mixes=[MIX[j] for j in chosen],loss=loss,grid=losses)
            if best is None or loss<best['loss']: best=row
        saved=lock['settings'][name]
        assert best['scale']==saved['scale'] and best['mixes']==saved['mixes']
        err=max(abs(a-b) for l,r in zip(best['grid'],saved['grid_hh_bits']) for a,b in zip(l,r))
        assert err<1e-7
        calibration_max_error=max(calibration_max_error,err)
    ref_scores={}
    max_probability_error=max_score_error=0.
    verified=0
    decomposition={}
    for name in ARMS:
        ref_scores[name]={}
        setting=lock['settings'].get(name)
        for mode,stored_probs in predictions[name].items():
            bits_raw=bits_eos=0.
            docs=defaultdict(lambda:dict(raw_bits=0.,eos_bits=0.,raw_scalars=0,eos_events=0))
            for i,(group,x,y,doc) in enumerate(ev['TEST']):
                b=base_probability(group,y)
                probability=b
                if name!='BASE' and is_h(x) and is_h(y):
                    h=hangul_mass(group)
                    q=q_probability(name,group%4,x-44032,y-44032,setting['scale'],b/h)
                    w=1. if mode=='forced' else setting['mixes'][group%4]
                    probability=b*(1-w)+h*q*w
                err=abs(probability-stored_probs[i])
                assert err<1e-11
                max_probability_error=max(max_probability_error,err)
                verified+=1
                bits=-math.log2(probability)
                if y==END:
                    bits_eos+=bits; docs[doc]['eos_bits']+=bits; docs[doc]['eos_events']+=1
                else:
                    bits_raw+=bits; docs[doc]['raw_bits']+=bits; docs[doc]['raw_scalars']+=1
                    if mode=='mixed':
                        label=('OTHER_POSITION' if not (is_h(x) and is_h(y)) else
                               'HH_UNSEEN_TARGET_CHARACTER' if global_counts[y]==0 else
                               'HH_UNSEEN_PAIR_SEEN_CHARACTER' if token.get((group%4,x-44032),{}).get(y-44032,0)==0 else
                               'HH_SEEN_PAIR')
                        d=decomposition.setdefault(label,{'events':0,'bits':{}})
                        if name=='BASE': d['events']+=1
                        d['bits'][name]=d['bits'].get(name,0.)+bits
            saved=result['arms'][name][mode]
            assert len(stored_probs)==len(ev['TEST'])
            err=max(abs(bits_raw-saved['raw_bits']),abs(bits_eos-saved['eos_bits']))
            assert err<1e-7
            max_score_error=max(max_score_error,err)
            for doc,d in docs.items():
                for k,v in d.items(): assert abs(v-saved['documents'][doc][k])<1e-7
            ref_scores[name][mode]=dict(raw_bits=bits_raw,eos_bits=bits_eos)
    raw_n=manifest['splits']['TEST']['raw_scalars']
    for d in decomposition.values():
        d['whole_raw_bpc_gain_vs_BASE']={n:(d['bits']['BASE']-v)/raw_n for n,v in d['bits'].items()}
    assert sum(d['events'] for d in decomposition.values())==raw_n
    assert all(sha(HERE/p)==h for p,h in before.items())
    assert all(sha(p)==h for p,h in lock['protected'].items())
    output=dict(status='PASS_INDEPENDENT_SCALAR_COUNTS_PROBABILITIES_AND_SELECTION',
        verified_full_raw_and_eos_probabilities=verified,max_absolute_probability_error=max_probability_error,
        max_total_bits_error=max_score_error,reconstructed_bit_counter_cells=counter_cells,
        full_enumeration_contexts=10,max_full_enumeration_probability_error=enumeration_max_error,
        calibration_all_choices_match=True,max_calibration_grid_bits_error=calibration_max_error,
        exact_document_and_paragraph_overlap=0,earlier_input_overlap=0,
        decomposition=decomposition,original_files_unchanged=True,protected_files_unchanged=True,
        result_sha256=sha(HERE/'RESULT.json'),source_sha256=sha(Path(__file__)))
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f: json.dump(output,f,indent=2)
    print(json.dumps(output))


if __name__=='__main__': main()
