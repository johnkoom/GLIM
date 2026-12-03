"""No core/compiler import; canonical reconstruction and literal-loop verification."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,struct,time,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_witness_conditions_b119_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256']
start=time.perf_counter();assert not (H/'AUDIT.json').exists()
spec=importlib.util.spec_from_file_location('b120_encoder_reference',ROOT/'glim_encoder.py')
encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)
codec=load(OLD/'CODEC.json');stored=[int(x) for x in codec['native58']]
codes=[int(encoder.encode_syllable(chr(0xac00+i)),2) for i in range(11172)]
assert codes==stored
target=[int(((i%28)//2)%2==0) for i in range(11172)]
labels=target[:28];field=[c%2**23 for c in codes[:28]]
assert all(c%2**23==field[i%28] for i,c in enumerate(codes))

def literal_read(x,mask,value):
    for bit in range(58):
        if (mask//2**bit)%2 and (x//2**bit)%2 != (value//2**bit)%2:return False
    return True

checked_literals=0;local_irreducible=0
for name,domain in (('NATIVE',field),('JAMO',list(range(28)))):
    model=load(H/(name+'_CIRCUIT.json'));clauses=model['clauses']
    assert 0<len(clauses)<=28 and not model['minimum_circuit_proved']
    neg=[x for x,y in zip(domain,labels) if not y]
    pos=[x for x,y in zip(domain,labels) if y]
    variable=0
    for x in domain:variable |= x ^ domain[0]
    assert model['variable_mask']==variable
    # Reconstruct deletion decisions with sets and per-bit literal comparisons.
    expected=[]
    for seed in pos:
        kept={b for b in range(model['width']) if variable//2**b%2}
        removed=[]
        for bit in range(model['width']):
            if bit not in kept:continue
            trial=kept-{bit}
            if all(any(seed//2**b%2 != n//2**b%2 for b in trial) for n in neg):
                kept=trial;removed.append(bit)
        mask=sum(2**b for b in kept);value=sum(2**b for b in kept if seed//2**b%2)
        expected.append({'seed':seed,'deleted_bits':removed,'mask':mask,'value':value})
    assert expected==model['seed_trace']
    candidates={(r['mask'],r['value']) for r in expected}
    remaining=set(range(len(pos)));chosen=[];cover_trace=[]
    while remaining:
        possible=[]
        for mask,value in candidates:
            cover={i for i in remaining if literal_read(pos[i],mask,value)}
            if cover:possible.append((-len(cover),sum(mask//2**b%2 for b in range(58)),mask,value,cover))
        best=min(possible,key=lambda r:r[:4]);_,_,mask,value,cover=best
        chosen.append({'mask':mask,'value':value})
        cover_trace.append({'mask':mask,'value':value,'new_positive_indices':sorted(cover)})
        remaining-=cover
    assert chosen==clauses and cover_trace==model['cover_trace']
    for r in clauses:
        assert 0<r['mask']<2**model['width'] and r['value']&~r['mask']==0
        assert not any(literal_read(n,r['mask'],r['value']) for n in neg)
        assert any(literal_read(p,r['mask'],r['value']) for p in pos)
        for b in range(model['width']):
            if r['mask']//2**b%2:
                mask=r['mask']-2**b;value=r['value']&mask
                assert any(literal_read(n,mask,value) for n in neg)
                local_irreducible+=1
    blob=(H/(name+'_CIRCUIT.bin')).read_bytes()
    magic,version,width,count=struct.unpack('<4sBBH',blob[:8])
    assert (magic,version,width,count)==(b'B120',1,model['width'],len(clauses))
    assert len(blob)==8+16*count
    for i,r in enumerate(clauses):assert struct.unpack('<QQ',blob[8+16*i:24+16*i])==(r['mask'],r['value'])
    for i,y in enumerate(target):
        x=codes[i] if name=='NATIVE' else i%28
        pred=any(literal_read(x,r['mask'],r['value']) for r in clauses)
        assert pred==bool(y)
        checked_literals+=1

clauses=load(H/'NATIVE_CIRCUIT.json')['clauses'];counts=[]
for x in codes:
    count=0
    for r in clauses:
        count+=1
        if literal_read(x,r['mask'],r['value']):break
    counts.append(count)
record=load(H/'CHECK_COUNTS.json')
assert record['histogram']=={str(k):counts.count(k) for k in sorted(set(counts))}
assert record['total']==sum(counts) and record['items']==11172
assert record['worst']==max(counts) and record['mean']==sum(counts)/11172
timing=load(H/'TIMINGS.json');assert len(timing['timings'])==11
for name,t in timing['timings'].items():
    assert len(t['samples_seconds'])==7 and min(t['samples_seconds'])>0
    assert t['median_seconds']==statistics.median(t['samples_seconds'])
    assert t['median_ns_per_item']==t['median_seconds']*1e9/11172
    assert t['items']==11172 and t['repeats']==7 and t['warmups']==1 and t['output_exact']
assert timing['equal_batch_input_bytes']==11172*8
assert timing['batch_sorted_decoder_array_bytes']==28*9
result=load(H/'RESULT.json')
assert result['status']=='EXACT_BOOLEAN_READ_FOR_FROZEN_PARTITION'
assert result['new_natural_fits']==result['new_natural_scores']==0
assert not result['condition_newly_learned'] and not result['minimum_circuit_proved']
for name in ('NATIVE','JAMO'):
    model=load(H/(name+'_CIRCUIT.json'));s=result['circuits'][name]
    assert s['clauses']==len(model['clauses'])
    assert s['literals']==sum(r['mask'].bit_count() for r in model['clauses'])
    assert s['packed_bytes']==(H/(name+'_CIRCUIT.bin')).stat().st_size
    assert s['json_bytes']==(H/(name+'_CIRCUIT.json')).stat().st_size
for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256']
out={'status':'PASS','scope':'Supplied frozen partition on legal codec; no new language learning/generalization',
     'canonical_reencodings':11172,'literal_loop_predictions_checked':checked_literals,
     'all_seed_deletions_and_cover_choices_reconstructed':True,
     'locally_irreducible_literals_checked':local_irreducible,
     'binary_roundtrips':2,'timing_statistics_recomputed':11,
     'timings_independently_rerun':False,'B119_locked_sources_unchanged':True,
     'minimum_circuit_proved':False,'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
