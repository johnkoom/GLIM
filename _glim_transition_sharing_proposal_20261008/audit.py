"""Independent scalar prefix/count replay; no production import or refitting."""
import math,json,hashlib,time,random
from pathlib import Path
from collections import Counter,defaultdict
H=Path(__file__).resolve().parent;ROOT=H.parent;EOS=0x110000;start=time.perf_counter()
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256']
for n,v in load(H/'MODEL_FREEZE.json')['files'].items():assert sha(H/n)==v
data=load(H/'DATA.json');train,M=data['training'],data['M'];test=load(H/'TEST_DATA.json')['testing']
rng=random.Random(20261008143);expected=[];largest=0
for a,b in [(44032,46972),(45208,47560)]:
    for i in range(1024):
        k=1
        while rng.random()>=.25:k+=1
        largest=max(largest,k);expected.append([a]+[45796]*k+[b,EOS])
assert train==expected and M==largest
expected_test=[]
for k in [M+1,M+3,M+7,M+15]:
    for a,b in [(44032,46972),(45208,47560)]:expected_test.extend([[a]+[45796]*k+[b,EOS] for i in range(64)])
assert test==expected_test
book=load(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
pred=load(H/'PREDICTIONS.json');result=load(H/'RESULT.json');worst=0.;counts_checked=0;graphs_checked=0
causal=load(H/'CAUSAL_CHECK.json');causal_checks=0
def scalar_code(value,fields):
    if value==EOS:return '1'
    x=value-44032;return '0'+fields[0][x//588]+fields[1][x//28%21]+fields[2][x%28]
def prior_for_prefix(prefix,fields):
    if not prefix:return [11172/11173,1/11173]
    assert prefix[0]=='0';bits=prefix[1:]
    for choices in fields:
        width=len(choices[0])
        if len(bits)<width:
            matched=[v for v in choices if v.startswith(bits)];assert matched
            return [sum(v[len(bits)]==str(b) for v in matched)/len(matched) for b in (0,1)]
        assert bits[:width] in choices;bits=bits[width:]
    assert bits=='';return [11172/11173,1/11173]
total_hist=Counter();one_hist=defaultdict(Counter)
for trace in train:
    prev=-1
    for y in trace:total_hist[y]+=1;one_hist[prev][y]+=1;prev=y
for rep in ('TRUE','JAMO'):
    widths=[21,14,23] if rep=='TRUE' else [5,5,5]
    values=[book['cho_values'],book['jung_values'],book['jong_values']] if rep=='TRUE' else [list(range(19)),list(range(21)),list(range(28))]
    fields=[[format(v,'0'+str(w)+'b') for v in vals] for vals,w in zip(values,widths)]
    G=load(H/(rep+'_GRAMMAR.json'));P=load(H/(rep+'_PTA.json'));A=load(H/(rep+'_MODEL.json'));L=load(H/(rep+'_LOOKUP.json'));F=load(H/(rep+'_FALLBACK.json'))
    assert A['rollback_verified_attempts']==A['rejected']
    for gg,row in enumerate(G):
        assert abs(sum(row['prob'])-1)<1e-14
        if row['field']==-1:assert gg==0 and row['child'][1]==0
        else:
            f=row['field'];prefix=row['prefix'];eligible=[v for v in fields[f] if v.startswith(prefix)]
            assert eligible
            for b,dest in enumerate(row['child']):
                matching=[v for v in eligible if v.startswith(prefix+str(b))]
                assert abs(row['prob'][b]-len(matching)/len(eligible))<1e-14
                if not matching:assert dest==-1;continue
                if len(prefix)+1==len(matching[0]):
                    assert (dest==0) if f==2 else (G[dest]['field']==f+1 and G[dest]['prefix']=='')
                else:
                    other=G[dest];assert other['field']==f
                    tails=sorted(v[len(prefix)+1:] for v in matching)
                    other_tails=sorted(v[len(other['prefix']):] for v in fields[f] if v.startswith(other['prefix']))
                    assert tails==other_tails
    independent_edges={};independent_parents=[-1];independent_bits=[-1];independent_boundary=[0]
    raw=Counter();raw_g=[[0,0] for _ in G];future={};width=len(scalar_code(44032,fields))+1
    for trace in train:
        cursor=0
        for j,y in enumerate(trace):
            boundary=cursor;independent_boundary[cursor]=cursor
            arr=future.setdefault(boundary,[[0]*width for _ in range(4)]+[0]*4)
            for hi,h in enumerate((1,2,4,8)):
                if j+h-1<len(trace):
                    y2=trace[j+h-1];bits=[0]*(width-1)+[1] if y2==EOS else [int(b) for b in scalar_code(y2,fields)]+[0]
                    arr[4+hi]+=1
                    for k,b in enumerate(bits):arr[hi][k]+=b
            for bit in scalar_code(y,fields):
                q=cursor;edge=(q,int(bit));raw[edge]+=1;raw_g[P['g'][q]][int(bit)]+=1
                if edge not in independent_edges:
                    independent_edges[edge]=len(independent_parents)
                    independent_parents.append(q);independent_bits.append(int(bit));independent_boundary.append(boundary)
                cursor=independent_edges[edge]
    assert independent_parents==P['parent'] and independent_bits==P['incoming'] and independent_boundary==P['boundary']
    assert {str(k):v for k,v in future.items()}==P['future']
    aggregate=[[0,0] for _ in A['g']];lookup_aggregate=[[0,0] for _ in L['counts']]
    for q in range(len(P['g'])):
        for b in (0,1):
            assert P['counts'][q][b]==raw[q,b];counts_checked+=1
            aggregate[A['member'][q]][b]+=raw[q,b];lookup_aggregate[L['member'][q]][b]+=raw[q,b]
            dest=P['children'][q][b]
            assert dest==independent_edges.get((q,b),-1)
            if dest>=0:assert A['children'][A['member'][q]][b]==A['member'][dest]
        assert P['g'][q]==A['g'][A['member'][q]]
    assert aggregate==A['counts'] and raw_g==F and lookup_aggregate==L['counts']
    expected_edges=[[set(),set()] for _ in A['g']]
    for q in range(len(P['g'])):
        for b,dest in enumerate(P['children'][q]):
            if dest>=0:expected_edges[A['member'][q]][b].add(A['member'][dest])
    for q,row in enumerate(expected_edges):
        for b,targets in enumerate(row):
            assert len(targets)<=1
            assert A['children'][q][b]==(next(iter(targets)) if targets else -1)
    labels={}
    for q,arr in future.items():
        seq=[]
        for j in range(4):
            n=arr[4+j];seq.extend([-1]*width if n==0 else [0 if x/n<=.25 else 2 if x/n>=.75 else 1 for x in arr[j]])
        labels[q]=tuple(seq)
    assigned={}
    for q,g in enumerate(P['g']):
        key=(g,labels[P['boundary'][q]]);assert L['member'][q]==assigned.setdefault(key,len(assigned))
    for q,gg in enumerate(A['g']):
        assert all(v>=0 for v in A['counts'][q])
        p=[(A['counts'][q][b]+G[gg]['prob'][b])/(sum(A['counts'][q])+1) for b in (0,1)]
        assert abs(sum(p)-1)<1e-12
        for b in (0,1):
            if G[gg]['prob'][b]==0:assert A['counts'][q][b]==0 and p[b]==0
        for b,dest in enumerate(A['children'][q]):
            if dest>=0:assert A['g'][dest]==G[gg]['child'][b]
        graphs_checked+=1
    actual=[];meta=[];missing=[0,0,0]
    fixture_traces=causal[rep]['traces']
    assert fixture_traces==[[44032,45796,45796]+suffix for suffix in ([46972,EOS],[45208,EOS],[45796,45796,47560,EOS])]
    test_symbols=sum(map(len,test));saved_missing=None
    for trace_index,trace in enumerate(test+fixture_traces):
        s=A['root'];lookup=0;previous=-1
        for pos,y in enumerate(trace):
            reset=A['root'];loss=[0.,0.,0.];partial=''
            for character in scalar_code(y,fields):
                b=int(character);prior=prior_for_prefix(partial,fields)
                for k in (0,1,2):
                    state=s if k==0 else lookup if k==1 else reset
                    g=A['g'][state] if k!=1 and state>=0 else P['g'][state] if state>=0 else -state-1
                    assert max(abs(prior[i]-G[g]['prob'][i]) for i in (0,1))<1e-14
                    hist=(A['counts'][state] if k!=1 else L['counts'][L['member'][state]]) if state>=0 else F[g]
                    prob=(hist[b]+prior[b])/(sum(hist)+1);assert 0<prob<=1;loss[k]-=math.log2(prob)
                    dest=(A['children'][state][b] if k!=1 else P['children'][state][b]) if state>=0 else -1
                    if dest<0:dest=-G[g]['child'][b]-1;missing[k]+=1
                    if k==0:s=dest
                    elif k==1:lookup=dest
                    else:reset=dest
                partial+=character
            for hist in (total_hist,one_hist.get(previous,Counter())):loss.append(-math.log2((hist[y]+1/11173)/(sum(hist.values())+1)))
            previous=y;actual.append(loss);meta.append([len(trace)-3,pos,y])
        if trace_index==len(test)-1:saved_missing=missing.copy()
    offset=test_symbols;fixture_prefix=[]
    for trace in fixture_traces:
        fixture_prefix.append([row[:3] for row in actual[offset:offset+3]]);offset+=len(trace)
    assert fixture_prefix[0]==fixture_prefix[1]==fixture_prefix[2]
    assert max(abs(x-y) for a,b in zip(fixture_prefix,causal[rep]['prefix_losses']) for r,s in zip(a,b) for x,y in zip(r,s))<=1e-12
    causal_checks+=len(fixture_prefix)*3*3
    actual=actual[:test_symbols];meta=meta[:test_symbols];missing=saved_missing
    assert meta==pred[rep]['meta']
    for a,b in zip(actual,pred[rep]['loss']):
        for x,y in zip(a,b):worst=max(worst,abs(x-y))
    assert worst<=1e-12 and missing==result['scores'][rep]['missing_bit_queries']
    totals=[sum(row[k] for row in actual) for k in range(5)];N=len(actual)
    assert max(abs(a-b) for a,b in zip(totals,result['scores'][rep]['bits']))<1e-8
    gate=all((totals[k]-totals[0])/N>=.02 for k in (1,2,4));assert gate==result['scores'][rep]['gate']
    for length,group in result['length_results'][rep].items():
        rows=[a for a,m in zip(actual,meta) if m[0]==int(length)];assert len(rows)==group['symbols']
        assert max(abs(sum(row[k] for row in rows)/len(rows)-group['bpc'][k]) for k in range(5))<1e-12
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256']
for n,v in load(H/'MODEL_FREEZE.json')['files'].items():assert sha(H/n)==v
out={'verdict':'PASS_INDEPENDENT_SYNTHETIC_REPLAY','symbols_checked_each':len(pred['TRUE']['loss']),
  'maximum_symbol_loss_error':worst,'original_counts_checked':counts_checked,'graph_states_checked':graphs_checked,
  'fits_repeated':0,'natural_text_checked':0,'model_and_lookup_membership_checked':True,'seconds_internal':time.perf_counter()-start}
out.update(future_suffix_prefix_loss_checks=causal_checks,full_legal_mass_checked_by_local_normalization=True,
  exhaustive_all_glyph_all_state_mass_enumeration=False,rollback_first_change_assertions_executed=True)
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(out)
