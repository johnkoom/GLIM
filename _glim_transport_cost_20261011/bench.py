from pathlib import Path
from array import array
import hashlib,json,pickle,struct,sys,time
H=Path(__file__).resolve().parent;R=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
start=json.loads((H/'START.json').read_text(encoding='utf-8-sig'))
for p,digest in start['files'].items():assert sha(Path(p))==digest
FIELDS=((37,58),(23,37),(0,23))
N=11172;Q=32768

def copyordinal(i,s,a):
    f=[i//588,i//28%21,i%28];g=[a//588,a//28%21,a%28]
    for k in range(3):
        if s>>k&1:f[k]=g[k]
    return f[0]*588+f[1]*28+f[2]

t=time.perf_counter()
weights=[i%17+1 for i in range(N)]
queries=[]
for q in range(Q):
    s=q%8;a=q*349%N;i=q*17%N
    y=copyordinal(i,s,a) if q%2==0 else q*499%N
    queries.append((s,a,y))
common_seconds=time.perf_counter()-t

def objectbytes(value,seen=None):
    if seen is None:seen=set()
    if id(value) in seen:return 0
    seen.add(id(value));n=sys.getsizeof(value)
    if isinstance(value,dict):return n+sum(objectbytes(k,seen)+objectbytes(v,seen) for k,v in value.items())
    if isinstance(value,(list,tuple)):return n+sum(objectbytes(v,seen) for v in value)
    return n

def run(kind,rep):
    beginning=time.perf_counter();phases={}
    if kind=='NATIVE':
        book=json.loads((R/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
        fragments=tuple(array('Q',book[k]) for k in ('cho_values','jung_values','jong_values'));del book
        masks=tuple(((1<<(hi-lo))-1)<<lo for lo,hi in FIELDS);full=(1<<58)-1
        def encode(i):return (fragments[0][i//588]<<37)|(fragments[1][i//28%21]<<23)|fragments[2][i%28]
        ty='Q'
    elif kind=='JAMO':
        fragments=();masks=(31<<10,31<<5,31);full=(1<<15)-1
        def encode(i):return (i//588<<10)|(i//28%21<<5)|(i%28)
        ty='H'
    else:
        fragments=();masks=();full=0
        def encode(i):return i
        ty='H'
    encoded=array(ty,(encode(i) for i in range(N)))
    mass=array('Q',weights)
    subsets=array('B',(s for s,a,y in queries));anchors=array(ty,(encode(a) for s,a,y in queries));targets=array(ty,(encode(y) for s,a,y in queries))
    program_masks=tuple(sum(masks[f] for f in range(3) if s>>f&1) for s in range(8)) if masks else ()
    phases['encoding_codec_query_seconds']=time.perf_counter()-beginning
    t=time.perf_counter();indexes=[]
    if kind!='ORDINAL':
        for mask in program_masks:
            keep=full^mask;index={}
            for word,v in zip(encoded,mass):key=word&keep;index[key]=index.get(key,0)+v
            indexes.append(index)
    else:
        sizes=(19,21,28)
        for s in range(8):
            dims=tuple(f for f in range(3) if not s>>f&1)
            length=1
            for f in dims:length*=sizes[f]
            index=[0]*length
            for i,v in zip(encoded,mass):
                fields=(i//588,i//28%21,i%28);key=0
                for f in dims:key=key*sizes[f]+fields[f]
                index[key]+=v
            indexes.append(index)
    phases['index_seconds']=time.perf_counter()-t
    # Archive the complete executable state and preserved encoded inputs.
    state={'kind':kind,'codec_fragments':fragments,'masks':program_masks,'full':full,'encoded':encoded,'mass':mass,
           'subsets':subsets,'anchors':anchors,'targets':targets,'indexes':indexes,'field_sizes':(19,21,28)}
    t=time.perf_counter();path=H/(kind+'_'+str(rep)+'.bin')
    with path.open('xb') as f:pickle.dump(state,f,protocol=5)
    phases['serialize_write_seconds']=time.perf_counter()-t
    del state,encoded,mass,subsets,anchors,targets,indexes,fragments
    t=time.perf_counter()
    with path.open('rb') as f:state=pickle.load(f)
    phases['read_reload_seconds']=time.perf_counter()-t
    t=time.perf_counter();result=[];indexes=state['indexes']
    if kind!='ORDINAL':
        full=state['full'];masks=state['masks']
        for s,a,y in zip(state['subsets'],state['anchors'],state['targets']):
            mask=masks[s]
            result.append(0 if (y&mask)!=(a&mask) else indexes[s].get(y&(full^mask),0))
    else:
        sizes=(19,21,28)
        for s,a,y in zip(state['subsets'],state['anchors'],state['targets']):
            af=(a//588,a//28%21,a%28);yf=(y//588,y//28%21,y%28)
            if any(yf[f]!=af[f] for f in range(3) if s>>f&1):result.append(0);continue
            key=0
            for f in range(3):
                if not s>>f&1:key=key*sizes[f]+yf[f]
            result.append(indexes[s][key])
    phases['query_seconds']=time.perf_counter()-t
    # Wall window includes Python destruction between serialization and reload.
    total=time.perf_counter()-beginning
    payload=struct.pack('<'+str(Q)+'Q',*result)
    data={'kind':kind,'rep':rep,'phases':phases,'seconds_total':total,'phase_sum':sum(phases.values()),
          'state_object_bytes':objectbytes(state),'serialized_bytes':path.stat().st_size,'result_hash':hashlib.sha256(payload).hexdigest(),
          'result_sum':sum(result),'nonzero_queries':sum(v>0 for v in result)}
    return result,data

rows=[];reference=None;t=time.perf_counter()
for rep in range(3):
    order=('NATIVE','JAMO','ORDINAL');order=order[rep:]+order[:rep]
    for kind in order:
        result,row=run(kind,rep)
        if reference is None:reference=result
        else:assert reference==result
        rows.append(row)
        with (H/'TRACE.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
execution_seconds=time.perf_counter()-t
# A scalar raw donor enumeration independently checks 16 fixed queries.
t=time.perf_counter()
for q in range(16):
    s,a,y=queries[q]
    oracle=sum(v for i,v in enumerate(weights) if copyordinal(i,s,a)==y)
    assert oracle==reference[q]
audit_seconds=time.perf_counter()-t
summary={}
for kind in ('NATIVE','JAMO','ORDINAL'):
    selected=[row for row in rows if row['kind']==kind]
    summary[kind]={'seconds_total_median':sorted(row['seconds_total'] for row in selected)[1],
                   'query_seconds_median':sorted(row['phases']['query_seconds'] for row in selected)[1],
                   'state_object_bytes_max':max(row['state_object_bytes'] for row in selected),
                   'serialized_bytes_max':max(row['serialized_bytes'] for row in selected)}
native=summary['NATIVE'];controls=[summary[k] for k in ('JAMO','ORDINAL')]
gate=all(native['seconds_total_median']<=.9*c['seconds_total_median'] and native['state_object_bytes_max']<=c['state_object_bytes_max'] and native['serialized_bytes_max']<=c['serialized_bytes_max'] for c in controls)
for p,digest in start['files'].items():assert sha(Path(p))==digest
out={'verdict':'LIMITED_COMPONENT_COST_SIGNAL' if gate else 'NO_GAIN_IN_FIXED_TRANSPORT_COST_SCOPE','all_results_exact':True,
     'donors':N,'queries':Q,'technical_repetitions':3,'summary':summary,'runs':rows,
     'common_input_preparation_seconds':common_seconds,'execution_and_comparison_seconds':execution_seconds,'scalar_audit_seconds':audit_seconds,
     'same_quality_only_fixed_integer_outputs':True,'fit_calls':0,'natural_evidence':False,'whole_LM_cost_win':False,'energy_measured':False,
     'cache_uncontrolled':True,'process_peak_by_backend':None}
with (H/'RESULT.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps({k:v for k,v in out.items() if k!='runs'}))
