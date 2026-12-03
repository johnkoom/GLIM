"""Train B-2 router using FIT only."""
import json
import time
from pathlib import Path

from common import extract_events, fit_router, read, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = ROOT/'_glim_natural_relation_coverage_20260929'
B1 = ROOT/'_glim_relation_family_b_20260929'


def main():
    started = time.perf_counter()
    b1 = read(B1/'FIT_MODEL.json')
    assert len(b1['pairs']) == 4
    events, source = extract_events(ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl',
                                    A/'FIT_OCCURRENCES.json',b1,20000)
    model = fit_router(events,b1)
    model['source'] = source
    model['fit_wall_seconds'] = time.perf_counter()-started
    write(HERE/'FIT_EVENTS.json',events)
    write(HERE/'ROUTER_MODEL.json',model)
    print(json.dumps({'fit_events':len(events),'source':source,
                      'route_global':model['route_global'],
                      'family_global':model['family_global'],
                      'fit_wall_seconds':model['fit_wall_seconds']},ensure_ascii=False))


if __name__ == '__main__':
    main()
