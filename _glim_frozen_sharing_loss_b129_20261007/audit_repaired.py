"""Unicode/Counter audit of frozen loss, independently of the native analysis."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,math,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_parent_excluded_credit_b128_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for item in load(H/'LOCK_REPAIR.json')['files']:assert sha(item['path'])==item['sha256']
tick=time.perf_counter();assert not(H/'AUDIT.json').exists()
spec=importlib.util.spec_from_file_location('b129_encoder_check',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc)
codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')['native58']
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(11172)]==codec
res=load(OLD/'RESULT.json');new=load(H/'RESULT.json');m=load(OLD/'MODEL.json')
w=m['RLOO_D_WHOLE_TRUE'];p=m['RLOO_D_PARTIAL_TRUE'];groups=w['groups']
assert groups[1:]==p['groups'] and w['hist'][1:]==p['hist']
assert all(a&b==0 for i,a in enumerate(groups) for b in groups[i+1:])
for name,model in [('RLOO_D_WHOLE_TRUE',w),('RLOO_D_PARTIAL_TRUE',p)]:
    binary=sum(mask<<(7+28*i) for i,mask in enumerate(model['groups']))|(len(model['groups'])<<2)
    expected=binary.to_bytes((7+28*len(model['groups'])+7)//8,'little')
    assert expected==(OLD/(name+'_SELECTOR.bin')).read_bytes()
A=[0,9,13,24,28,32,38,49,53,69,80,84,88];B=res['doc_ids']
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
with np.load(OLD/'PREDICTIONS.npz') as z:prob=z['probability'];meta=z['rows']
with np.load(H/'FROZEN_ROWS.npz') as z:recorded=z['rows'];recorded_loss=z['loss_bits']
comps=[('WHOLE_MINUS_SEPARATE',33,7),('PARTIAL_MINUS_SEPARATE',34,7),('PARTIAL_MINUS_WHOLE',34,33),('SEPARATE_MINUS_POOL',7,3),('WHOLE_MINUS_POOL',33,3)]
axes={'by_group':[6],'by_source':[5],'by_output_C':[7],'by_document':[0],'by_group_source_output_document':[6,5,7,0]}
bins={name:defaultdict(list) for name in axes};all_values=[];i=0;maxerror=0.
for d in B:
    last=[];prefix=[]
    for pos,y in enumerate(docs[d]):
        active=len(last)==2 and 0xac00<=y<=0xd7a3
        source=(last[-1]-0xac00)%28 if active else -1
        memberships=[j for j,mask in enumerate(groups) if active and source in [s for s in range(28) if mask&(1<<s)]]
        group=memberships[0] if memberships else (3 if active else -1)
        output=(y-0xac00)//588 if active else -1
        row=(d,pos,y,int(len(last)==2),int(len(prefix)==0),source,group,output)
        assert tuple(recorded[i])==row and tuple(meta[i])==row[:5]
        values=tuple(math.log2(float(prob[i,b])/float(prob[i,a])) for name,a,b in comps)
        maxerror=max(maxerror,max(abs(values[j]-recorded_loss[i,j]) for j in range(5)))
        assert abs(values[1]-values[0]-values[2])<1e-12
        if not active:assert max(map(abs,values))<1e-12
        if group==3:assert abs(math.log2(float(prob[i,33])/float(prob[i,3])))<1e-12
        all_values.append(values)
        for name,cols in axes.items():bins[name][tuple(row[k] for k in cols)].append(values)
        if 0xac00<=y<=0xd7a3:last=(last+[y])[-2:]
        if y==0x110000 or chr(y).isspace():prefix=[]
        else:prefix.append(y)
        i+=1
assert i==24040 and maxerror<1e-12
parts=load(H/'LOSS_PARTITIONS.json');checked=0
assert parts['comparisons']==[n for n,a,b in comps]
for name,book in bins.items():
    actual={tuple(x['key']):x for x in parts[name]};assert set(actual)==set(book)
    for key,values in book.items():
        row=actual[key];assert row['events']==len(values)
        for j in range(5):
            signed=math.fsum(v[j] for v in values);pos=math.fsum(max(v[j],0) for v in values);neg=math.fsum(min(v[j],0) for v in values)
            assert max(abs(signed-row['signed_bits'][j]),abs(pos-row['positive_bits'][j]),abs(neg-row['negative_bits'][j]))<1e-8
            assert row['loss_events'][j]==sum(v[j]>1e-12 for v in values) and row['gain_events'][j]==sum(v[j] < -1e-12 for v in values)
            assert row['numerically_neutral_events'][j]==sum(abs(v[j])<=1e-12 for v in values)
            checked+=3
totals=[math.fsum(v[j] for v in all_values) for j in range(5)]
assert max(abs(x-y) for x,y in zip(totals,new['total_signed_loss_bits']))<1e-8
assert max(abs(x-(res['bits'][a]-res['bits'][b])) for x,(name,a,b) in zip(totals,comps))<1e-7
counts=[Counter() for _ in range(28)];pooled=Counter()
for d in A:
    last=[]
    for y in docs[d]:
        if len(last)==2 and 0xac00<=y<=0xd7a3:
            source=(last[-1]-0xac00)%28;out=(y-0xac00)//588;counts[source][out]+=1;pooled[out]+=1
        if 0xac00<=y<=0xd7a3:last=(last+[y])[-2:]
sep=load(ROOT/'_glim_partial_output_merge_b126_20261007'/'MODEL.json')['SEPARATE_C_TRUE']
assert [dict(x) for x in counts]+[dict(pooled)]==[dict(h) for h in sep['hist']]
poolglyph=load(OLD/'POOLED_GLYPH_COUNTS.json');poolC=Counter()
for glyph,n in poolglyph:poolC[int(glyph)//588]+=int(n)
assert poolC==pooled
dist=load(H/'COUNT_DISTINCTIONS.json');maxjs=0.
def js(book):
    total=sum((Counter(x) for x in book),Counter());N=sum(total.values());terms=[]
    for count in book:
        n=sum(count.values())
        if n:
            terms.extend(v*math.log2((v/n)/(total[c]/N)) for c,v in count.items() if v)
    return math.fsum(terms)
for j,g in enumerate(dist['groups']):
    members=[s for s in range(28) if groups[j]&(1<<s)];t=sum((counts[s] for s in members),Counter())
    assert g['mask']==groups[j] and t==dict(w['hist'][j]) and g['N']==sum(t.values())
    assert dict(enumerate(g['count']))=={c:t.get(c,0) for c in range(19)}
    value=js([counts[s] for s in members]);maxjs=max(maxjs,abs(value-g['weighted_empirical_divergence_bits']))
    assert abs(g['parent_weight_tau64']-64/(sum(t.values())+64))<1e-15
    for rec,s in zip(g['members'],members):
        n=sum(counts[s].values());assert rec['source']==s and rec['N']==n
        assert rec['count']==[counts[s].get(c,0) for c in range(19)]
        assert all(abs(rec['empirical_C'][c]-(counts[s].get(c,0)/n if n else 0))<1e-15 for c in range(19))
        assert abs(rec['parent_weight_tau64']-64/(n+64))<1e-15
assert maxjs<1e-8 and abs(js([{0:2,1:2},{0:20,1:20}]))<1e-12 and abs(js([{0:8},{1:8}])-16)<1e-12
same=[{0:2,1:2},{0:20,1:20}];delta=[(22+64*pi)/(44+64)-(2+64*pi)/(4+64) for pi in [.8,.2]]
assert max(abs(a-b) for a,b in zip(delta,dist['synthetic_equal_empirical_smoothed_difference']))<1e-15
assert max(map(abs,delta))>0.01
for item in load(H/'LOCK_REPAIR.json')['files']:assert sha(item['path'])==item['sha256']
out={'status':'PASS','events_and_metadata_checked':i,'native_encoder_codes_checked':11172,'new_main_imported':False,
    'partition_numeric_values_checked':checked,'max_row_logloss_error':maxerror,'A_count_cells_checked':29*19,
    'group_count_and_parent_weight_checks':3,'max_empirical_divergence_error_bits':maxjs,'fixed_remaining_count_identity_verified':True,
    'all_domain_and_additivity_checks':True,'same_empirical_different_shrink_counterexample_checked':True,
    'new_fits':0,'new_models':0,'independent_final_test':False,'seconds_internal':time.perf_counter()-tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
