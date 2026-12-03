"""Post-result stronger exact-count BLAS control; fixed benchmark inputs only."""
import json
import statistics
import sys
import time
from pathlib import Path
import run as candidate
import numpy as np

HERE=Path(__file__).resolve().parent


def blas(u,v,y,dtype):
    u,v,y=u.astype(dtype),v.astype(dtype),y.astype(dtype)
    n=len(y)
    both=u.T@v
    yboth=u.T@(v*y[:,None])
    su,sv,yu,yv=u.sum(0),v.sum(0),u.T@y,v.T@y
    totals=[n-su[:,None]-sv[None,:]+both,sv[None,:]-both,su[:,None]-both,both]
    ys=[y.sum()-yu[:,None]-yv[None,:]+yboth,yv[None,:]-yboth,yu[:,None]-yboth,yboth]
    out=np.empty((u.shape[1],v.shape[1],4,2),dtype=np.int64)
    for cell in range(4):
        for target,values in [(1,ys[cell]),(0,totals[cell]-ys[cell])]:
            assert np.all(values==np.rint(values))
            out[:,:,cell,target]=values.astype(np.int64)
    return out


def deep(value, seen=None):
    if seen is None: seen=set()
    if id(value) in seen: return 0
    seen.add(id(value))
    size=sys.getsizeof(value)
    if isinstance(value,dict): return size+sum(deep(k,seen)+deep(v,seen) for k,v in value.items())
    if isinstance(value,(list,tuple)): return size+sum(deep(v,seen) for v in value)
    return size


def main():
    assert not (HERE/'COST_AUDIT.json').exists()
    start=time.perf_counter()
    train=json.loads((HERE/'TRAIN_CAL.json').read_text(encoding='utf8'))['SIGNAL_97101']['train']
    lock=json.loads((HERE/'MODEL_LOCK.json').read_text(encoding='utf8'))
    codes,bits,lookup=candidate.codebook()
    funcs=dict(bitset=candidate.bitset_counts, numpy_int64=candidate.numpy_counts,
               numpy_float32=lambda u,v,y:blas(u,v,y,np.float32),
               numpy_float64=lambda u,v,y:blas(u,v,y,np.float64))
    results={}
    cells=0
    for n in (64,4096):
        inp=train[:n]
        u,v,y=candidate.as_inputs(inp,codes,bits,lookup)
        reference=candidate.scalar_counts(u,v,y)
        # Counts/winner correctness checked outside timed path; all implementations warmed equally.
        for fn in funcs.values():
            values=fn(u,v,y)
            assert np.array_equal(values,reference)
            assert candidate.fit(values)==candidate.fit(reference)
            cells+=values.size
        rounds={name:[] for name in funcs}
        for rep in range(3):
            names=list(funcs)
            names=names[rep:]+names[:rep]
            for name in names:
                t=time.perf_counter()
                a,b,z=candidate.as_inputs(inp,codes,bits,lookup)
                prepare=time.perf_counter()-t
                values=funcs[name](a,b,z)
                counted=time.perf_counter()-t-prepare
                candidate.fit(values)
                total=time.perf_counter()-t
                rounds[name].append(dict(prepare=prepare,count=counted,
                                          score=total-prepare-counted,total=total))
        results[str(n)]={name:dict(rounds=rs,median={part:statistics.median(r[part] for r in rs)
                         for part in ('prepare','count','score','total')}) for name,rs in rounds.items()}
    model=lock['model']['SIGNAL_97101_4096']
    deploy=dict(bits=bits,selected=model['selected'],base=model['base'],pair=model['pair'])
    encoded=json.dumps(deploy,separators=(',',':')).encode('utf8')
    with (HERE/'DEPLOY_SAMPLE.json').open('xb') as f: f.write(encoded)
    u,v,y=candidate.as_inputs(train,codes,bits,lookup)
    packed=[int.from_bytes(np.packbits(c.astype(np.uint8),bitorder='little').tobytes(),'little')
            for c in list(u.T)+list(v.T)+[y]]
    memory=dict(deploy_sample_bytes=len(encoded),deploy_sample_python_objects_bytes=deep(deploy),
                input_u_v_y_array_bytes=u.nbytes+v.nbytes+y.nbytes,
                candidate_count_array_bytes=reference.nbytes, packed_event_columns_python_bytes=deep(packed),
                codebook_array_bytes=codes.nbytes,same_feature_lookup_array_bytes=lookup.nbytes,
                shared_encoder_source_bytes=(HERE.parent/'glim_encoder.py').stat().st_size,
                note='arrays/object graphs are partial components, not per-backend peak or summed allocator memory')
    result=dict(status='PASS',post_result_cost_control=True,models_or_test_changed=False,
                  checked_count_cells=cells,benchmarks=results,memory=memory,
                  elapsed_internal_seconds=time.perf_counter()-start)
    with (HERE/'COST_AUDIT.json').open('x',encoding='utf8') as f: json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__': main()
