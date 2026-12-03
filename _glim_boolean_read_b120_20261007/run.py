"""Frozen partition compilation and matched read/prepare timings only."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib,importlib.util,json,time,statistics
from pathlib import Path
import numpy as np
import core
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_witness_conditions_b119_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
save=lambda n,v:(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert not (H/'RESULT.json').exists()
start=time.perf_counter();codec=load(OLD/'CODEC.json');old_model=load(OLD/'MODEL.json')
assert old_model['ERROR_JAMO']['condition']==old_model['ERROR_TOKEN']['condition']=={'bits':[1],'mask':2,'value':0}
codes=[int(x) for x in codec['native58']];assert len(codes)==11172
target=np.array([int((i%28)&2==0) for i in range(11172)],dtype=np.bool_)
labels=[int(t&2==0) for t in range(28)]
field=[c&((1<<23)-1) for c in codes[:28]]
assert len(set(field))==28
for i,c in enumerate(codes):assert c&((1<<23)-1)==field[i%28]
compile_start=time.perf_counter()
input_setup_seconds=compile_start-start
native=core.compile_partition(field,labels,23)
jamo=core.compile_partition(list(range(28)),labels,5)
compile_seconds=time.perf_counter()-compile_start
for name,model in (('NATIVE',native),('JAMO',jamo)):
    save(name+'_CIRCUIT.json',model)
    (H/(name+'_CIRCUIT.bin')).write_bytes(core.packed_blob(model['clauses'],model['width']))
native_fn,expr=core.scalar_reader(native['clauses'])
(H/'NATIVE_READ_EXPRESSION.txt').write_text(expr+'\n',encoding='utf-8')
decoder={x:t for t,x in enumerate(field)}
scalar={
    'NATIVE_COMPILED':(codes,native_fn),
    'NATIVE_DECODE_BIT':(codes,lambda x: decoder[x&((1<<23)-1)]&2==0),
    'JAMO_BIT':([i%28 for i in range(11172)],lambda x:x&2==0),
    'TOKEN_BIT':(list(range(11172)),lambda x:x&2==0)
}
timings={}
def timed(name,fn):
    out=fn();assert np.array_equal(out,target),name
    times=[]
    for repeat in range(7):
        t=time.perf_counter();out=fn();seconds=time.perf_counter()-t
        assert np.array_equal(out,target),name
        times.append(seconds)
    timings[name]={'samples_seconds':times,'median_seconds':statistics.median(times),
                   'median_ns_per_item':statistics.median(times)*1e9/11172,
                   'warmups':1,'repeats':7,'items':11172,'output_exact':True}
for name,(xs,fn) in scalar.items():
    timed('PREPACKED_SCALAR_'+name,lambda xs=xs,fn=fn:np.fromiter((fn(x) for x in xs),dtype=np.bool_,count=11172))
native_x=np.array(codes,dtype=np.uint64)
jamo_x=np.arange(11172,dtype=np.uint64)%28
token_x=np.arange(11172,dtype=np.uint64)
sorted_fields=np.array(sorted(field),dtype=np.uint64)
decode_values=np.array([decoder[int(f)] for f in sorted_fields],dtype=np.uint8)
batch={
    'NATIVE_COMPILED':lambda:core.batch_read(native_x,native['clauses'],np),
    'NATIVE_DECODE_BIT':lambda:decode_values[np.searchsorted(sorted_fields,native_x&np.uint64((1<<23)-1))]&2==0,
    'JAMO_BIT':lambda:jamo_x&np.uint64(2)==0,
    'TOKEN_BIT':lambda:token_x&np.uint64(2)==0
}
for name,fn in batch.items():timed('PREPACKED_BATCH_'+name,fn)
spec=importlib.util.spec_from_file_location('b120_canonical_encoder',ROOT/'glim_encoder.py')
encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)
t=time.perf_counter();chars=[chr(0xac00+i) for i in range(11172)];chars_seconds=time.perf_counter()-t
prepare={
    'NATIVE_CANONICAL_ENCODE_READ':lambda:np.fromiter((native_fn(int(encoder.encode_syllable(ch),2)) for ch in chars),dtype=np.bool_,count=11172),
    'JAMO_PREPARE_READ':lambda:np.fromiter((((ord(ch)-0xac00)%28)&2==0 for ch in chars),dtype=np.bool_,count=11172),
    'TOKEN_PREPARE_READ':lambda:np.fromiter(((ord(ch)-0xac00)&2==0 for ch in chars),dtype=np.bool_,count=11172)
}
for name,fn in prepare.items():timed('UNICODE_'+name,fn)
counts=[core.check_count(c,native['clauses']) for c in codes]
save('CHECK_COUNTS.json',{'histogram':{str(k):counts.count(k) for k in sorted(set(counts))},
    'total':sum(counts),'items':len(counts),'mean':sum(counts)/len(counts),'worst':max(counts),
    'scope':'Uniform legal syllables, scalar short-circuit; batch evaluates all clauses'})
stats={}
for name,model in (('NATIVE',native),('JAMO',jamo)):
    stats[name]={'clauses':len(model['clauses']),'literals':sum(r['mask'].bit_count() for r in model['clauses']),
                 'packed_bytes':(H/(name+'_CIRCUIT.bin')).stat().st_size,
                 'json_bytes':(H/(name+'_CIRCUIT.json')).stat().st_size}
save('TIMINGS.json',{'timings':timings,'input_setup_seconds':input_setup_seconds,'compile_seconds':compile_seconds,'unicode_char_array_seconds':chars_seconds,
    'bench_scope':'This Python/NumPy implementation and complete uniform codec, not machine circuit or LM throughput',
    'equal_batch_input_bytes':int(native_x.nbytes),'batch_sorted_decoder_array_bytes':int(sorted_fields.nbytes+decode_values.nbytes),
    'decoder_constant_entries':28,'python_object_bytes_measured':False,
    'scalar_input_container':'Python int lists; equal item count/order, not measured equal memory',
    'batch_temporary_bytes_measured':False,'compiled_model_generation_excluded_from_prepacked_read':True})
out={'status':'EXACT_BOOLEAN_READ_FOR_FROZEN_PARTITION','legal_syllables_checked':11172,
    'circuits':stats,'exact_output':True,'condition_newly_learned':False,'new_natural_fits':0,
    'new_natural_scores':0,'B119_modified':False,'invalid_bit_patterns_checked':False,
    'minimum_circuit_proved':False,'stage2_percent':83,'goal_percent':0,
    'whole_LM_speed_or_quality_advantage_measured':False,'seconds_internal':time.perf_counter()-start}
save('RESULT.json',out)
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
print(json.dumps(out,ensure_ascii=False))
