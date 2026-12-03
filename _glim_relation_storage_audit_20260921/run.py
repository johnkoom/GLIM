"""Read-only audit of complete followup tables, reachability and inference profile."""
import cProfile
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
from collections import Counter,defaultdict
from functools import reduce
from itertools import product
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PARENT=ROOT/'_glim_context_routes_20260919'
PREV=ROOT/'_glim_compiled_routes_20260921'
spec=importlib.util.spec_from_file_location('frozen_reader',PREV/'run.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
read=reader.read;sha=reader.sha
def dump(n,x):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)

def row_key(row):return tuple(sorted((int(y),v) for y,v in row.items()))
def normalized(row):
    d=reduce(math.gcd,row.values(),0)
    return tuple((y,v//d) for y,v in row_key(row)) if d else ()
def group_keys(keys):
    groups=defaultdict(list)
    for i,k in enumerate(keys):groups[k].append(i)
    return list(groups.values())

def main():
    files=[ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',PREV/'run.py',PREV/'FROZEN_REFERENCE.json']
    files += [PARENT/n for n in ('WARM_STATE.json','FINAL_STATE.json','MODEL_LOCK.json','TEST.jsonl','PREDICTIONS.json','DOCUMENT_CHOICES.json','run.py')]
    dump('LOCK.json',dict(protected={str(p):sha(p) for p in files},code={n:sha(HERE/n) for n in ('run.py','audit.py','CONTRACT.md','watch.py')}))
    lock=read(PARENT/'MODEL_LOCK.json');pairs=lock['pairs'];summaries={};groups_out={}
    for name,code_key in [('TRUE','true_codes'),('SHUFFLE','shuffle_codes')]:
        vals=[lock[code_key][str(c)] for c in range(0xac00,0xd7a4)]
        bits=sorted({b for p in pairs for b in p});truth={b:bytes((v>>b)&1 for v in vals) for b in bits}
        support={(b,value):(truth[b] if value else bytes(1-v for v in truth[b])) for b in bits for value in (0,1)}
        conditionkeys=[(support[a,g//2],support[b,g%2]) for a,b in pairs for g in range(4)]
        summaries[name]={};groups_out[name]={}
        for snap in ('WARM','FINAL'):
            state=read(PARENT/f'{snap}_STATE.json');rows=[d for gs in state['groups'][name] for d in gs]
            odds=[v for vs in state['odds'][name] for v in vs];weights=[reader.sigmoid(v) for v in odds]
            keys=[row_key(v) for v in rows];count_groups=group_keys(keys)
            dist_groups=group_keys([normalized(v) for v in rows])
            frozen_groups=group_keys(list(zip(keys,weights)))
            persistent_groups=group_keys(list(zip(keys,odds,conditionkeys)))
            condition_groups=group_keys(conditionkeys)
            nonempty=[i for i,r in enumerate(rows) if r]
            nonempty_unique=len({keys[i] for i in nonempty})
            shared={};pooled=[]
            for k,row in zip(keys,rows):
                if k not in shared:shared[k]=row
                pooled.append(shared[k])
            # Size counts the same source objects, changing only references hypothetically.
            stats=dict(rows=len(rows),empty_rows=len(rows)-len(nonempty),cells=sum(map(len,rows)),
                distinct_count_rows=len(count_groups),duplicate_count_rows=len(rows)-len(count_groups),
                nonempty_duplicate_count_rows=len(nonempty)-nonempty_unique,
                distinct_empirical_distributions=len(dist_groups),distinct_frozen_states=len(frozen_groups),
                distinct_support_predicates=len(condition_groups),safe_full_state_rows=len(persistent_groups),
                count_objects_bytes=reader.deep(rows),hypothetical_interned_count_bytes=reader.deep(pooled),
                only_full_predicate_duplicates=len(rows)-len(condition_groups))
            groups_out[name][snap]=dict(count_duplicates=[g for g in count_groups if len(g)>1],
                  empirical_duplicates=[g for g in dist_groups if len(g)>1],
                  frozen_state_duplicates=[g for g in frozen_groups if len(g)>1],
                  persistent_state_duplicates=[g for g in persistent_groups if len(g)>1],
                  support_duplicates=[g for g in condition_groups if len(g)>1])
            summaries[name][snap]=stats
    # Frozen warm TRUE deployment: exact legal reachability, not observation-only pruning.
    code={int(k):v for k,v in lock['true_codes'].items()};choices=lock['warm_choice'];reach={};allids=set()
    for gate,j in enumerate(choices):
        if j<0:reach[str(gate)]=[];continue
        allowed=[]
        for pos,tb in enumerate(pairs[j]):
            gb=(10,15)[pos];gv=gate//2 if pos==0 else gate%2
            allowed.append({(v>>tb)&1 for v in code.values() if (v>>gb)&1==gv})
        ids=[4*j+2*a+b for a,b in product(*allowed)];reach[str(gate)]=sorted(ids);allids.update(ids)
    lk,st,raw=reader.load_common();router=reader.Router(lk,'TRUE_DIRECT');encoded=router.encode(raw)
    used=Counter()
    for h,y,z in encoded:
        j,b=router.route(z)
        if j>=0:used[4*j+b]+=1
    assert set(used)<=allids
    fullrows=[r for gs in st.groups for r in gs]
    # Common counters stay, only bank rows are compared as frozen reachability projection.
    selectedrows=[fullrows[k] for k in sorted(allids)]
    storage=dict(all_bank_rows=len(fullrows),legal_reachable_rows=len(allids),observed_rows=len(used),
           legal_reachable_ids=sorted(allids),by_gate=reach,observed_counts=dict(used),
           all_bank_cells=sum(map(len,fullrows)),reachable_cells=sum(len(fullrows[k]) for k in allids),
           all_row_objects_bytes=reader.deep(fullrows),reachable_row_objects_bytes=reader.deep(selectedrows),
           full_state_bytes=reader.deep(st),common_without_group_counters_bytes=reader.deep({k:v for k,v in st.__dict__.items() if k!='groups'}))
    ref=read(PREV/'FROZEN_REFERENCE.json');actual=reader.batch(st,router,encoded,True)
    assert actual==ref
    timings=[];profiles=[]
    for trial in range(3):
        t=time.perf_counter();s=reader.batch(st,router,encoded);timings.append(time.perf_counter()-t)
        assert abs(s-sum(ref))<1e-9
        pr=cProfile.Profile();t=time.perf_counter();pr.enable();s=reader.batch(st,router,encoded);pr.disable()
        elapsed=time.perf_counter()-t;pr.dump_stats(str(HERE/f'PROFILE_{trial}.pstats'))
        entries=[]
        for entry in pr.getstats():
            co=entry.code
            label=co if isinstance(co,str) else f'{co.co_filename}:{co.co_firstlineno}:{co.co_name}'
            entries.append(dict(function=label,calls=entry.callcount,recursive_calls=entry.reccallcount,
                                exclusive_seconds=entry.inlinetime,cumulative_seconds=entry.totaltime))
        entries.sort(key=lambda x:x['exclusive_seconds'],reverse=True)
        profiles.append(dict(elapsed_seconds=elapsed,entries=entries))
    extract=lambda term:[next(e['cumulative_seconds'] for e in p['entries'] if e['function'].endswith(term)) for p in profiles]
    ptime=extract(':probability');rtime=extract(':_bits');btime=extract(':batch')
    result=dict(verdict='READ_ONLY_STORAGE_AND_COST_DIAGNOSIS',snapshots=summaries,frozen_reachability=storage,
           timing=dict(unprofiled_seconds=timings,unprofiled_median=statistics.median(timings),
                       profiled_batch_median=statistics.median(btime),probability_cumulative_median=statistics.median(ptime),
                       router_cumulative_median=statistics.median(rtime),
                       probability_fraction=statistics.median(p/b for p,b in zip(ptime,btime)),
                       router_fraction=statistics.median(r/b for r,b in zip(rtime,btime))),
           frozen_predictions_checked=len(actual),probability_error=0.,
           note='No deduplication or deletion applied. Profiling fractions include instrumentation; reachability is frozen-only.')
    protected=read(HERE/'LOCK.json');assert all(sha(p)==v for p,v in protected['protected'].items())
    dump('DUPLICATES.json',groups_out);dump('PROFILES.json',profiles);dump('RESULT.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
