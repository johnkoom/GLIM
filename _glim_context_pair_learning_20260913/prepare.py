import hashlib
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def dump(n,v):
    (HERE/n).write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def main():
    inp=ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'
    src=ROOT/'_glim_context_pair_coverage_20260913/SELECTED_PAIRS.json'
    protected=[inp,src,ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',
               ROOT/'_glim_context_pair_coverage_20260913/RESULT.json']
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(inp)=='76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5'
    dump('START.json',{'protected':{str(p):sha(p) for p in protected},
          'code_hashes':{p.name:sha(p) for p in HERE.glob('*.py')},'contract_sha256':sha(HERE/'CONTRACT.md')})
    pairs=json.loads(src.read_text(encoding='utf8'))
    fs=[{h for p in pairs if p['fold']==f for h in p['contexts']} for f in (0,1)]
    overlap=fs[0]&fs[1]
    assert len(overlap)==232
    clean=[p for p in pairs if not set(p['contexts'])&overlap]
    groups=sorted({tuple(p['signature']) for p in clean})
    ready=[s for s in groups if all(sum(tuple(p['signature'])==s and p['fold']==f for p in clean)>=2 for f in (0,1))]
    usable=[p for p in clean if tuple(p['signature']) in ready]
    fits=[p for p in usable if p['fold']==0]
    tests=[p for p in usable if p['fold']==1]
    fitctx={h for p in fits for h in p['contexts']}
    testctx={h for p in tests for h in p['contexts']}
    assert not fitctx&testctx
    needed=fitctx|testctx
    rows={h:Counter() for h in needed}
    records=[json.loads(line) for line in inp.read_text(encoding='utf8').splitlines()]
    assert sum(len(r['text']) for r in records)==66248
    for rec in records:
        text=rec['text']
        for i in range(2,len(text)+1):
            h=text[i-2:i]
            if h in rows:
                rows[h][ord(text[i]) if i<len(text) else 0x110000]+=1
    for p in usable:
        assert [sum(rows[h].values()) for h in p['contexts']]==p['counts']
    donors={p['contexts'][0] for p in tests}
    targets={p['contexts'][1] for p in tests}
    dump('FIT.json',{'pairs':fits,'rows':{h:dict(rows[h]) for h in sorted(fitctx)}})
    dump('EVAL_DONORS.json',{'pairs':tests,'rows':{h:dict(rows[h]) for h in sorted(donors)}})
    dump('EVAL_TARGETS.json',{'rows':{h:dict(rows[h]) for h in sorted(targets)}})
    stats={'status':'READY' if ready else 'INPUT_INSUFFICIENT_IN_SCOPE',
       'original_pairs':len(pairs),'purged_contexts':len(overlap),'purged_pairs':len(pairs)-len(clean),
       'after_purge_pairs':len(clean),'ready_signatures':len(ready),'fit_pairs':len(fits),'eval_pairs':len(tests),
       'fit_contexts':len(fitctx),'eval_contexts':len(testctx),'fit_eval_context_overlap':0,
       'eval_donor_target_context_overlap':len(donors&targets),
       'eval_relation_events':sum(sum(rows[p['contexts'][1]].values()) for p in tests),
       'eval_unique_target_events':sum(sum(rows[h].values()) for h in targets),
       'eval_unique_target_contexts':len(targets)}
    dump('PREPARATION.json',stats)
    print(json.dumps(stats))
if __name__=='__main__':main()
