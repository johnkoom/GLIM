"""One exact arithmetic/cost diagnostic; no CAL/TEST data or new LM scores."""
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from joint import BIT_NAMES, BitLedger, Scan, Cube, roles, object_bytes

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREV=ROOT/'_glim_natural_soft_rules_20260909'
NAMES=('SCAN','CUBE')+BIT_NAMES


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):
    with (HERE/name).open('x',encoding='utf8') as f: json.dump(obj,f,ensure_ascii=False,separators=(',',':'))
def make(name): return Scan() if name=='SCAN' else Cube() if name=='CUBE' else BitLedger(name)
def h(c): return 44032<=c<55204
def kind(c): return 0 if c<0 else 1 if chr(c).isspace() else 2 if h(c) else 3


def read_fixture():
    expected={(r['group'],r['x']):{int(y):n for y,n in r['counts'].items()}
              for r in json.loads((PREV/'TOKEN_COUNTS.json').read_text(encoding='utf8'))}
    events=[]
    for line in (PREV/'TRAIN.jsonl').read_text(encoding='utf8').splitlines():
        row=json.loads(line); older=prev=-1
        for c in row['text']:
            y=ord(c)
            if h(prev) and h(y): events.append(((kind(older),prev-44032),y-44032))
            older,prev=prev,y
    return expected,events


def queries_for(counts,rng):
    queries=[]
    for context,row in sorted(counts.items()):
        for y in (min(row),rng.randrange(11172)):
            r=roles(y)
            for mask in range(8): queries.append((context,tuple(r[k] if mask>>k&1 else None for k in range(3))))
    rng.shuffle(queries)
    return queries


def bench(models,queries):
    output={n:{'raw_round_seconds':[],'kernel_round_seconds':[]} for n in models}
    prepared={}
    for name,model in models.items():
        t=time.perf_counter(); q=[model.prepare(c,p) for c,p in queries]
        output[name]['prepare_seconds']=time.perf_counter()-t
        output[name]['prepared_python_object_bytes']=object_bytes(q)
        prepared[name]=q
    for rep in range(5):
        order=list(models); order=order[rep%len(order):]+order[:rep%len(order)]
        sums={}
        for name in order:
            model=models[name]
            t=time.perf_counter(); value=sum(model.mass(c,p) for c,p in queries)
            output[name]['raw_round_seconds'].append(time.perf_counter()-t)
            t=time.perf_counter(); kernel=sum(model.mass_prepared(q) for q in prepared[name])
            output[name]['kernel_round_seconds'].append(time.perf_counter()-t)
            assert kernel==value; sums[name]=value
        assert len(set(sums.values()))==1
    for name,r in output.items():
        r['raw_median_seconds']=statistics.median(r['raw_round_seconds'])
        r['kernel_median_seconds']=statistics.median(r['kernel_round_seconds'])
        r['queries']=len(queries)
    return output


def gate(candidate,reference,benches,metadata):
    t=benches[candidate]['raw_median_seconds']/benches[reference]['raw_median_seconds']
    b=metadata[candidate]['actual_file_bytes']/metadata[reference]['actual_file_bytes']
    return dict(time_ratio=t,bytes_ratio=b,pass_cost=((t<=.8 and b<=1.1) or (b<=.8 and t<=1.1)))


def main():
    assert not (HERE/'START.json').exists()
    started=time.perf_counter()
    protected_paths=[ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',PREV/'core.py',PREV/'RESULT.json',
        PREV/'MODEL_LOCK.json',PREV/'TOKEN_COUNTS.json',PREV/'TRAIN.jsonl',PREV/'BASE_COUNTS.json']
    protected={str(p):sha(p) for p in protected_paths}
    save('START.json',dict(protected=protected,contract_sha256=sha(HERE/'CONTRACT.md'),
        sources={p.name:sha(p) for p in HERE.glob('*.py')}))
    for p in HERE.glob('*.py'): compile(p.read_text(encoding='utf8'),str(p),'exec')
    t=time.perf_counter(); expected,events=read_fixture(); input_seconds=time.perf_counter()-t
    assert len(expected)==984 and sum(map(len,expected.values()))==3977 and len(events)==10642
    checks={'carry_cases':0,'crossed_combinations':0,'shard_merges':0,'binary_reload_cells':0}
    # +1 and large carries change only the selected character's exact count.
    for name in BIT_NAMES:
        toy=BitLedger(name)
        for y,n in ((0,255),(589,17),(440,65535)): toy.add((1,7),y,n)
        toy.add((1,7),0,1); toy.add((1,7),440,1<<24)
        assert toy.unpack_counts()=={(1,7):{0:256,589:17,440:65535+(1<<24)}}
        checks['carry_cases']+=1
        crossed=BitLedger(name)
        crossed.add((2,0),0,2); crossed.add((2,0),616,3) # (0,0,0), (1,1,0)
        assert crossed.mass((2,0),(0,1,None))==0
        assert crossed.mass((2,0),(None,None,0))==5
        checks['crossed_combinations']+=1
    models={}; metadata={}
    for name in NAMES:
        t=time.perf_counter(); model=make(name); init=time.perf_counter()-t
        t=time.perf_counter()
        for context,y in events: model.add(context,y)
        writing=time.perf_counter()-t
        assert model.unpack_counts()==expected
        t=time.perf_counter(); payload=model.payload(); serialization=time.perf_counter()-t
        with (HERE/(name+'.bin')).open('xb') as f: f.write(payload)
        metadata[name]=dict(init_seconds=init,write_seconds=writing,serialization_seconds=serialization,
            actual_file_bytes=len(payload),python_object_bytes=object_bytes(model),sha256=sha(HERE/(name+'.bin')),
            codec_bytes=(len(model.codec.payload()) if name in BIT_NAMES else 0))
        if name in BIT_NAMES:
            t=time.perf_counter(); reloaded=BitLedger.reload(payload)
            metadata[name]['reload_seconds']=time.perf_counter()-t
            assert reloaded.unpack_counts()==expected
            assert reloaded.payload()==payload
            checks['binary_reload_cells']+=3977
        models[name]=model
    merge_seconds={}
    for name in BIT_NAMES:
        merge_seconds[name]={}
        for shard_n in (2,3):
            shards=[BitLedger(name) for _ in range(shard_n)]
            for i,(context,y) in enumerate(events): shards[i%shard_n].add(context,y)
            t=time.perf_counter(); merged=BitLedger(name)
            for shard in shards: merged.merge(shard)
            merge_seconds[name][str(shard_n)]=time.perf_counter()-t
            assert merged.unpack_counts()==expected
            checks['shard_merges']+=1
    queries=queries_for(expected,random.Random(97091))
    assert len(queries)==15744
    save('QUERIES.json',queries)
    answers={name:[model.mass(c,p) for c,p in queries] for name,model in models.items()}
    assert all(v==answers['SCAN'] for v in answers.values())
    save('ANSWERS.json',answers)
    natural=bench(models,queries)
    groups={label:bench(models,[q for q in queries if condition(q[1])]) for label,condition in (
        ('POINT',lambda p:None not in p),('PARTIAL',lambda p:0<p.count(None)<3),
        ('TOTAL',lambda p:p.count(None)==3))}
    density={}
    rng=random.Random(97092)
    for degree in (4,16,64,256,1024):
        ids=rng.sample(range(11172),degree); values=[rng.randrange(1,16) for _ in ids]
        dm={name:make(name) for name in NAMES}
        for model in dm.values():
            for y,n in zip(ids,values): model.add((2,99),y,n)
        dq=[]
        for _ in range(128):
            y=rng.choice(ids); r=roles(y)
            mask=rng.randrange(1,7) # Partial predicates only, diagnostic intentionally labeled.
            dq.append(((2,99),tuple(r[k] if mask>>k&1 else None for k in range(3))))
        density[str(degree)]=dict(partial_queries=bench(dm,dq),
            file_bytes={n:len(m.payload()) for n,m in dm.items()},
            synthetic_joint_cells=[(y,n) for y,n in zip(ids,values)],queries=dq)
    comparisons={ref:gate('TRUE58',ref,natural,metadata) for ref in NAMES if ref!='TRUE58'}
    assert all(sha(p)==h for p,h in protected.items())
    save('RESULT.json',dict(status='COMPLETE_JOINT_ARITHMETIC_PENDING_INDEPENDENT_AUDIT',
        fixture=dict(contexts=984,joint_cells=3977,observations=10642,mean_degree=3977/984,max_degree=37),
        checks=checks,metadata=metadata,natural=natural,query_groups=groups,density=density,
        comparisons=comparisons,natural_backend_adopted=all(comparisons[n]['pass_cost'] for n in ('SCAN','CUBE')),
        true58_specific_cost_pass=all(comparisons[n]['pass_cost'] for n in ('JAMO15','ID14')),
        shard_alignment_merge_seconds=merge_seconds,input_seconds=input_seconds,
        main_seconds=time.perf_counter()-started,new_raw_lm_evaluation=False,new_predictive_law=False,
        research_goal_achieved=False))
    print(json.dumps({'metadata':metadata,'natural':{n:{k:v for k,v in r.items() if 'round' not in k} for n,r in natural.items()},
        'comparisons':comparisons,'checks':checks,'main_seconds':time.perf_counter()-started}))


if __name__=='__main__': main()
