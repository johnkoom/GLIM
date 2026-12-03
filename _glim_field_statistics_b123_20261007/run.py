import core as c
import gc,time,json,hashlib
c.verify();start=time.perf_counter();t=time.perf_counter()
frag=c.fragments(c.load(c.ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json'));qs=c.queries();codec_seconds=time.perf_counter()-t
rng=c.np.random.default_rng(12301);raw=rng.integers(0,c.M,(c.N,2),dtype=c.np.uint16)
fixture={};cases={}
for density in (256,4096):
    choices=rng.choice(c.M,density,replace=False).astype(c.np.uint16);y=choices[rng.integers(0,density,c.N)]
    fixture['D'+str(density)+'_source']=raw.copy();fixture['D'+str(density)+'_y']=y
    fixture['D'+str(density)+'_choices']=choices;cases['D'+str(density)]=(raw,y)
c.np.savez_compressed(c.H/'FIXTURE.npz',**fixture)
c.save('QUERIES.json',[{'mask':m,'value':v} for m,v in qs])
c.save('FRAGMENTS.json',[list(map(int,f)) for f in frag])
methods=['SCAN','PACKED','BITCACHE','FIELD_CSR'];kinds=['TRUE','JAMO'];order_rng=c.np.random.default_rng(12302)
measure={};hashes={};outputs={};orders=[];dense={};compose_checks={}
def packed_state(s,method):
    if method=='FIELD_CSR':return c.pack(s)
    out={'total':s['total']};out.update({f'frag_{i}':a for i,a in enumerate(s['frag'])})
    if method=='SCAN':
        out.update(words=c.np.asarray([[x&((1<<58)-1),x>>58] for x in s['words']],dtype=c.np.uint64),
            y=s['y'],queries=c.np.asarray([[m&((1<<58)-1),m>>58,v&((1<<58)-1),v>>58] for m,v in s['queries']],dtype=c.np.uint64))
    elif method=='PACKED':out.update(words=s['words'],y=s['y'],queries=s['queries'])
    else:out.update(bits=s['bits'],y=s['y'],literals=s['literals'])
    return out
def restore_state(a,method):
    if method=='FIELD_CSR':return c.unpack(a)
    s={'frag':[a[f'frag_{i}'] for i in range(3)],'total':a['total'],'y':a['y']}
    if method=='SCAN':s.update(words=[int(x)+(int(y)<<58) for x,y in a['words']],
        queries=[(int(lo)+(int(hi)<<58),int(vlo)+(int(vhi)<<58)) for lo,hi,vlo,vhi in a['queries']])
    elif method=='PACKED':s.update(words=a['words'],queries=a['queries'])
    else:s.update(bits=a['bits'],literals=a['literals'])
    return s
for case,(raw,y) in cases.items():
    measure[case]={};hashes[case]={};outputs[case]={}
    for kind in kinds:
        measure[case][kind]={m:[] for m in methods};hashes[case][kind]={};outputs[case][kind]={}
        for rep in range(3):
            order=[methods[int(i)] for i in order_rng.permutation(4)];orders.append({'case':case,'kind':kind,'rep':rep,'methods':order})
            for method in order:
                gc.collect();t=time.perf_counter();source=c.encode(raw,kind,frag);encoding=time.perf_counter()-t
                encoded_bytes=source.nbytes
                t=time.perf_counter();state=c.prepare(source,y,kind,method,frag,qs);prep=time.perf_counter()-t;del source
                t=time.perf_counter();arrays=packed_state(state,method);name=f'{case}_{kind}_{method}_R{rep}.npz'
                c.np.savez_compressed(c.H/name,**arrays);serialization=time.perf_counter()-t
                original_hash={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in arrays.items()};del arrays,state
                t=time.perf_counter()
                with c.np.load(c.H/name) as z:loaded={key:z[key] for key in z.files}
                state=restore_state(loaded,method)
                reload=time.perf_counter()-t
                assert original_hash.keys()==loaded.keys() and all(hashlib.sha256(loaded[key].tobytes()).hexdigest()==original_hash[key] for key in loaded)
                del loaded
                resident=c.object_bytes(state);payload=c.payload_bytes(state);query,s,_=c.run_bank(state,method)
                record={'encoding_seconds':encoding,'prepare_seconds':prep,'query_bank_seconds':query,
                    'serialize_seconds':serialization,'reload_seconds':reload,'common_codec_seconds':codec_seconds,
                    'total_seconds':codec_seconds+encoding+prep+query+serialization+reload,
                    'resident_object_bytes':resident,'array_payload_bytes':payload,'disk_bytes':(c.H/name).stat().st_size,
                    'encoded_source_bytes':encoded_bytes,'checksum_total_count':s,'file':name}
                measure[case][kind][method].append(record)
                del state
        for method in methods:
            source=c.encode(raw,kind,frag);state=c.prepare(source,y,kind,method,frag,qs)
            _,s,digest=c.run_bank(state,method,True);hashes[case][kind][method]=digest
            if method=='FIELD_CSR':
                nnz=sum(len(tab['target']) for group in state['groups'] for tab in group)
                outputs[case][kind][method]={'csr_entries':nnz,'csr_group_entries':[sum(len(t['target']) for t in g) for g in state['groups']]}
                if kind=='TRUE':
                    for qi in (53,575):dense[case+'_'+str(qi)]=c.legal_probability(c.answer(state,method,qi))
            del source,state
        expected=hashes[case][kind]['SCAN'];assert all(h==expected for h in hashes[case][kind].values())
    assert hashes[case]['TRUE']['SCAN']==hashes[case]['JAMO']['SCAN']
    # Dataset-level fixed predicate geometry: no filtering based on this result.
    words=c.full_words(c.encode(raw,'TRUE',frag),'TRUE',frag);partitions=[];support=[]
    for mask,value in qs:
        branch=c.np.asarray([(x&mask)==value for x in words],dtype=c.np.bool_);n=int(branch.sum());support.append(n)
        partitions.append(min(branch.tobytes(),(~branch).tobytes()))
    outputs[case]['geometry']={'actual_observed_targets':len(c.np.unique(y)),'query_count':576,
        'nonempty_queries':sum(v>0 for v in support),'nonconstant_queries':sum(0<v<c.N for v in support),
        'distinct_partitions_up_to_complement':len(set(partitions)),'positive_support':support,
        'root_support':[support[b] for b in c.ROOT_BITS]}
    t=time.perf_counter();shards=[]
    for shard,sl in enumerate((slice(0,c.N//2),slice(c.N//2,c.N))):
        source=c.encode(raw[sl],'TRUE',frag);state=c.prepare(source,y[sl],'TRUE','FIELD_CSR',frag,qs)
        c.np.savez_compressed(c.H/f'{case}_SHARD{shard}.npz',**c.pack(state));shards.append(state)
    before=[{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in c.pack(s).items()} for s in shards]
    merged=c.compose(*shards);_,_,merged_hash=c.run_bank(merged,'FIELD_CSR',True)
    assert merged_hash==hashes[case]['TRUE']['FIELD_CSR']
    with c.np.load(c.H/f'{case}_TRUE_FIELD_CSR_R0.npz') as z:
        merged_arrays=c.pack(merged);assert set(z.files)==set(merged_arrays) and all(c.np.array_equal(z[k],merged_arrays[k]) for k in z.files)
    del merged_arrays
    assert before==[{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in c.pack(s).items()} for s in shards]
    compose_checks[case]={'prepare_two_shards_save_compose_and_full_query_check_seconds':time.perf_counter()-t,
        'source_unchanged':True,'all_query_counts_equal':True,'merged_resident_bytes':c.object_bytes(merged)}
    del shards,merged,state,source
    del words,partitions
summary={};gates={};native_unique=[]
for case in cases:
    summary[case]={};gates[case]={}
    for kind in kinds:
        summary[case][kind]={}
        for method in methods:
            rows=measure[case][kind][method]
            summary[case][kind][method]={name:float(c.np.median([r[name] for r in rows])) for name in rows[0] if name!='file'}
            summary[case][kind][method]['total_range_seconds']=[min(r['total_seconds'] for r in rows),max(r['total_seconds'] for r in rows)]
        field=summary[case][kind]['FIELD_CSR'];refs=[summary[case][kind][m] for m in methods[:3]]
        gates[case][kind]=all((field['total_seconds']<=.8*r['total_seconds'] and field['resident_object_bytes']<=1.1*r['resident_object_bytes']) or
            (field['resident_object_bytes']<=.8*r['resident_object_bytes'] and field['total_seconds']<=1.1*r['total_seconds']) for r in refs)
    field=summary[case]['TRUE']['FIELD_CSR'];refs=[summary[case]['JAMO'][m] for m in methods]
    native_unique.append(all((field['total_seconds']<=.8*r['total_seconds'] and field['resident_object_bytes']<=1.1*r['resident_object_bytes']) or
        (field['resident_object_bytes']<=.8*r['resident_object_bytes'] and field['total_seconds']<=1.1*r['total_seconds']) for r in refs))
passed=all(gates[case]['TRUE'] for case in gates)
result={'status':'LIMITED_SYNTHETIC_EXACT_COST_SIGNAL' if passed else 'NO_GAIN_IN_SYNTHETIC_COST_SCOPE','summary':summary,
    'native_field_gate':passed,'within_representation_gates':gates,'native_over_matched_JAMO_gate':all(native_unique),
    'rows_per_case':c.N,'queries_per_case':576,'regimes':[256,4096],'models':methods,'representations':kinds,
    'measurements':measure,'orders':orders,'outputs':outputs,'compose_checks':compose_checks,'codec_prepare_seconds':codec_seconds,
    'seconds_internal':time.perf_counter()-start,'natural_learning_or_quality_run':False,'stage2_percent':83,'goal_percent':0}
c.np.savez_compressed(c.H/'LEGAL_PROBABILITIES.npz',**dense)
c.save('COUNT_HASHES.json',hashes);c.save('RESULT.json',result);c.verify()
print(json.dumps({'status':result['status'],'field_gate':passed,'matched_JAMO_gate':result['native_over_matched_JAMO_gate'],
    'seconds':result['seconds_internal'],'summary':summary},ensure_ascii=False))
