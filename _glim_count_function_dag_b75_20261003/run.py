import core as k
import numpy as np,time,gc
start=time.perf_counter();k.verify();assert k.load('SMOKE.json')['status']=='PASS'
begin=time.perf_counter();src,frag,shuffle,frequency=k.source();load_time=time.perf_counter()-begin
begin=time.perf_counter();direct={n:k.make_direct(t) for n,t in src.items()};baseline_prep=time.perf_counter()-begin
arrays={}
for name,t in direct.items():
    prefix=name.replace('/','_')+'_'
    for v in ('address','total'):arrays[prefix+v]=t[v]
    for kind in ('han','other'):
        for v,a in t[kind].items():arrays[prefix+kind+'_'+v]=a
np.savez_compressed(k.H/'DIRECT_STATE.npz',**arrays)
np.savez_compressed(k.H/'ENCODING_REFERENCE.npz',frequency=frequency,shuffle=shuffle,**{'fragment'+str(i):a for i,a in enumerate(frag)})
query={}
for name,t in src.items():
    addr=t['address'][t['idx']];y=t['y'];shift=y.copy();h=t['han'];shift[h]=0xac00+(y[h]-0xac00+1)%11172
    query[name]=(np.r_[addr,addr],np.r_[y,shift]);expected=k.direct_read(direct[name],*query[name]);assert np.array_equal(expected[:len(y)],t['count'])
base_state=dict(tables=direct,metadata={'format':'CSR','RADIX':k.RADIX,'Han':'uint16','nonHan':'uint32'})
base=dict(array_payload_bytes=k.payload(base_state),resident_object_bytes=k.resident(base_state),disk_bytes=(k.H/'DIRECT_STATE.npz').stat().st_size,prepare_seconds=baseline_prep,load_common_seconds=load_time)
results={};timing={};rng=np.random.default_rng(7502)
for family in k.FAMILIES:
    begin=time.perf_counter();width=58 if family in ('TRUE','SHUFFLE') else 15 if family=='JAMO' else 14;pool=k.Pool(width);codes=k.encode(np.arange(11172),family,frag,shuffle);tables={};rowcount=0;nonzero=0
    for name,t in src.items():
        d=direct[name];h=t['han'];idx=t['idx'][h];glyph=(t['y'][h]-0xac00).astype(int);counts=t['count'][h];offset=d['han']['offset'];roots=[]
        for row in range(len(t['address'])):
            lo,hi=map(int,offset[row:row+2]);pairs=[(int(codes[g]),int(c)) for g,c in zip(glyph[lo:hi],counts[lo:hi])];roots.append(pool.build(pairs))
        tables[name]=dict(address=d['address'],total=d['total'],other=d['other'],roots=np.asarray(roots,np.uint32));rowcount+=len(roots);nonzero+=len(glyph)
    packed=pool.pack();codec=frag if family=='TRUE' else shuffle if family=='SHUFFLE' else []
    state=dict(pool=packed,tables=tables,codec=codec,metadata={'format':'MTBDD','width':width,'family':family,'zero_extension':True,'terminal_flag':k.FLAG})
    prepare=time.perf_counter()-begin;k.save_state(family,packed,tables,frag,shuffle)
    for name in src:assert np.array_equal(k.dag_read(tables[name],packed,*query[name],family,frag,shuffle),k.direct_read(direct[name],*query[name]))
    def measure(kind):
        started=time.perf_counter();checksum=0
        for name in src:
            values=k.direct_read(direct[name],*query[name]) if kind=='CSR' else k.dag_read(tables[name],packed,*query[name],family,frag,shuffle)
            checksum+=int(values.sum())
        return time.perf_counter()-started,checksum
    measure('CSR');measure('DAG');rows=[]
    for repeat in range(5):
        order=['CSR','DAG'];rng.shuffle(order);values={}
        for kind in order:values[kind]=measure(kind)
        assert values['CSR'][1]==values['DAG'][1];rows.append(dict(repeat=repeat,order=order,CSR_seconds=values['CSR'][0],DAG_seconds=values['DAG'][0],checksum=values['CSR'][1]))
    med={kind:float(np.median([r[kind+'_seconds'] for r in rows])) for kind in ('CSR','DAG')};p95={kind:float(np.percentile([r[kind+'_seconds'] for r in rows],95)) for kind in ('CSR','DAG')}
    bytes_=k.resident(state);ratio=bytes_/base['resident_object_bytes'];time_ratio=p95['DAG']/p95['CSR'];gates=dict(resident_reduction_10pct=ratio<=.90,query_p95_safety_10pct=time_ratio<=1.10)
    results[family]=dict(width=width,nodes=len(pool.nodes),numeric_terminals=len(pool.values),context_roots=rowcount,nonzero_Han_entries=nonzero,array_payload_bytes=k.payload(state),resident_object_bytes=bytes_,resident_ratio=ratio,codec_payload_bytes=k.payload(codec) if isinstance(codec,dict) else sum(a.nbytes for a in codec) if isinstance(codec,list) else codec.nbytes,prepare_seconds=prepare,disk_bytes=(k.H/(family+'_STATE.npz')).stat().st_size,query_median_seconds=med,query_p95_seconds=p95,query_p95_ratio=time_ratio,gates=gates,status='LIMITED_EXACT_BACKEND_COST_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_EXACT_BACKEND_SCOPE')
    timing[family]=rows;k.write('TIMINGS.json',timing);k.write('RESULT.json',dict(status=results.get('TRUE',{}).get('status'),baseline=base,families=results,complete=False,query_count=sum(len(q[1]) for q in query.values()),runtime_seconds=time.perf_counter()-start))
    print(family,results[family],flush=True);del pool,packed,tables,state;gc.collect()
result=k.load('RESULT.json');result.update(complete=True,stage2=83,goal_percent=0,scope='frozen existing TRAIN count backend; no EVAL/no new relation learning; generic shared decision diagram, not wholeLM cost/quality',runtime_seconds=time.perf_counter()-start);k.write('RESULT.json',result)
