from pathlib import Path
import json,hashlib,time
from collections import Counter,defaultdict
from fractions import Fraction
H=Path(__file__).resolve().parent
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
t=time.perf_counter();old=H.parent/'_glim_conditional_fields_b114_20261006'
freeze=json.loads((old/'MODEL_FREEZE.json').read_text())
for name in ['PARENT','CODEC']:assert hashlib.sha256((old/(name+'.json')).read_bytes()).hexdigest()==freeze[name]
book=json.loads((old/'CODEC.json').read_text(encoding='utf-8-sig'))
payload=json.loads((old/'PARENT.json').read_text(encoding='utf-8-sig'));rows=payload['u'];del payload
inverse={v:i for i,v in enumerate(book['native58'])};assert len(inverse)==11172
fields=((37,21),(23,14),(0,23))
maps=[{v:i for i,v in enumerate(book[name])} for name in ['cho_values','jung_values','jong_values']]
def native(i):
    word=book['native58'][i]
    return tuple(maps[f][(word>>shift)&((1<<width)-1)] for f,(shift,width) in enumerate(fields))
def unicode(i):return i//588,i//28%21,i%28
def scan(decode):
    joints=defaultdict(Counter);same=Counter();partial=Counter();sources=defaultdict(set);prefixes=defaultdict(set)
    total=0;groups=0;bylength=Counter()
    for key,counts,n in rows:
        assert n==sum(v for y,v in counts) and all(isinstance(v,int) and v>0 for y,v in counts)
        assert 0<=len(key)<=4 and all(tag=='G' and value in inverse for tag,value in key)
        if not key:continue
        source_indices=[inverse[value] for tag,value in key];source_fields=[decode(i) for i in source_indices]
        han_counts=[(y-0xAC00,value) for y,value in counts if 0xAC00<=y<=0xD7A3]
        groups+=1;total+=sum(v for y,v in han_counts);bylength[len(key)]+=sum(v for y,v in han_counts)
        for yi,value in han_counts:
            target=decode(yi)
            for d in range(1,len(key)+1):
                si=source_indices[-d];sf=source_fields[-d]
                for f in range(3):
                    k=(d,f);joints[k][sf[f],target[f]]+=value
                    if si==yi:same[k]+=value
                    if sf[f]==target[f] and si!=yi:partial[k]+=value
                    sources[k].add(si);prefixes[k].add(tuple(source_indices))
    return joints,same,partial,sources,prefixes,total,groups,bylength
a=scan(native);b=scan(unicode)
assert a==b
output=[]
for d in range(1,5):
    for f,name in enumerate(['C','V','T']):
        joint=a[0].get((d,f),Counter());n=sum(joint.values());sc=Counter();tc=Counter()
        for (s,v),count in joint.items():sc[s]+=count;tc[v]+=count
        observed=sum(count for (s,v),count in joint.items() if s==v)
        expected=Fraction(sum(sc[v]*tc[v] for v in sc),n) if n else Fraction(0)
        excess=Fraction(observed)-expected
        output.append({'distance_from_end':d,'field':name,'weighted_Han_events':n,'matching_field_events':observed,'same_glyph_events':a[1][d,f],'different_glyph_matching_field_events':a[2][d,f],'independent_marginal_expected_matching_events_exact':str(expected),'independent_marginal_expected_matching_events':float(expected),'observed_minus_reference':float(excess),'distinct_source_glyphs':len(a[3][d,f]),'distinct_prefixes':len(a[4][d,f]),'joint_source_target_field_counts':[[s,v,count] for (s,v),count in sorted(joint.items())]})
signal=any(r['distance_from_end']>=2 and r['observed_minus_reference']>0 and r['different_glyph_matching_field_events']>0 and r['distinct_source_glyphs']>=2 for r in output)
result={'verdict':'TRAIN_AGGREGATE_OPPORTUNITY_ONLY' if signal else 'NO_NONLOCAL_EQUALITY_EXCESS_IN_STORED_SCOPE','u_nonempty_prefix_groups':a[6],'unique_counted_Han_events':a[5],'weighted_Han_events_by_prefix_length':dict(a[7]),'relations':[{k:v for k,v in r.items() if k!='joint_source_target_field_counts'} for r in output],'native_unicode_exact_equal':True,'document_support_recoverable':False,'natural_raw_documents_read':0,'new_prediction_calls':0,'new_fit_calls':0,'new_quality_evidence':False,'priority_ready':False,'seconds_child':time.perf_counter()-t}
with (H/'CONTINGENCIES.json').open('x',encoding='utf-8') as f:json.dump(output,f,ensure_ascii=False,indent=2)
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
