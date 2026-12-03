"""Freeze FIT-only sentence-position family counts."""
import collections
import json
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
B1=ROOT/'_glim_relation_family_b_20260929'
B3=ROOT/'_glim_relation_history_screen_b3_20260929'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,o):p.write_text(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':')),encoding='utf8')


def main():
    start=time.perf_counter()
    b1=read(B1/'FIT_MODEL.json')
    families=['|'.join(p['suffixes']) for p in b1['pairs']]
    events=read(B3/'FIT_CONTEXT_EVENTS.json')
    assert len(events)==3060
    global_counts=collections.Counter()
    position_counts={p:collections.Counter() for p in ('0','1-2','3+')}
    for e in events:
        if e['route']!='REL':continue
        f=e['target_family'];pos=e['history']['position']
        assert f in families and pos in position_counts
        global_counts[f]+=1;position_counts[pos][f]+=1
    assert sum(global_counts.values())==405
    out={'families':families,'global_counts':dict(global_counts),
         'position_counts':{k:dict(v) for k,v in position_counts.items()},
         'position_buckets':['0','1-2','3+'],'prior_alpha':1,'shrinkage':8,
         'fit_relation_events':405,'fit_wall_seconds':time.perf_counter()-start}
    write(HERE/'FIT_POSITION_MODEL.json',out)
    print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()
