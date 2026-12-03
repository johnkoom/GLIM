"""Read locked B-2 model, then score causal events in exposed EVAL documents."""
import collections
import hashlib
import json
import math
import time
from pathlib import Path

from common import distribution, extract_events, read, shuffle_map, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = ROOT/'_glim_natural_relation_coverage_20260929'
B1 = ROOT/'_glim_relation_family_b_20260929'
NAMES = ['GLOBAL','PREFIX_TOKEN','FLAT_GATE','FLAT_LAST_SYLLABLE',
         'NO_STRUCT','NO_CONTEXT','TRUE','JAMO','UNICODE','SHUFFLE']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lock():
    lock = read(HERE/'MODEL_LOCK.json')
    for relative, value in lock['files'].items():
        if sha(ROOT/relative) != value:
            raise RuntimeError(f'LOCK_MISMATCH {relative}')
    return lock


def scores(rows):
    if not rows:
        return None
    out = {}
    for name in NAMES:
        bits = sum(e['score'][name]['bits'] for e in rows)
        correct = sum(e['score'][name]['top1_correct'] for e in rows)
        out[name] = {'bits_total':bits,'bits_per_event':bits/len(rows),
                     'accuracy':correct/len(rows),'correct':correct}
    return out


def main():
    start = time.perf_counter()
    lock = verify_lock()
    b1 = read(B1/'FIT_MODEL.json')
    model = read(HERE/'ROUTER_MODEL.json')
    assert lock['fit_model_sha256'] == sha(HERE/'ROUTER_MODEL.json')
    events, source = extract_events(ROOT/'_glim_context_routes_20260919'/'TEST.jsonl',
                                    A/'EVAL_OCCURRENCES.json',b1,10000)
    fit_lines = [json.loads(x)['text'] for x in
                 (ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl')
                 .read_text(encoding='utf8').splitlines()]
    perm = shuffle_map()
    for e in events:
        e['strict_new_raw_root'] = not any(e['root'] in text for text in fit_lines)
        e['score'] = {}
        for name in NAMES:
            dist = distribution(model,b1,e,name,perm)
            p = dist[e['label']]
            first = max(model['labels'],key=lambda x:(dist[x],-model['labels'].index(x)))
            e['score'][name] = {'probability':p,'bits':-math.log2(p),
                                'top1_correct':int(first == e['label']),
                                'normalization':sum(dist.values())}
        assert e['score']['TRUE']['bits'] == e['score']['JAMO']['bits'] == e['score']['UNICODE']['bits']
    strict = [e for e in events if e['strict_new_raw_root']]
    relation = [e for e in strict if e['label'].startswith('R:')]
    names = model['labels']
    by_label = {label:scores([e for e in strict if e['label']==label]) for label in names}
    by_category = {tag:scores([e for e in strict if
                              (('REL' if e['label'].startswith('R:') else e['label']) == tag)])
                   for tag in ('STOP','REL','OTHER')}
    docs = sorted({e['document_id'] for e in strict})
    by_document = {d:scores([e for e in strict if e['document_id']==d]) for d in docs}
    overall = scores(strict)
    enough = (len({e['root'] for e in strict})>=20 and len(docs)>=8 and
              len(relation)>=15 and len({e['document_id'] for e in relation})>=8)
    oracle = False
    context = False
    glim_specific = False
    if enough:
        oracle = (overall['NO_STRUCT']['bits_per_event']-overall['TRUE']['bits_per_event']>=.03 and
                  overall['GLOBAL']['bits_per_event']>overall['TRUE']['bits_per_event'] and
                  sum(v['TRUE']['bits_total']<v['GLOBAL']['bits_total'] for v in by_document.values())
                  > len(by_document)/2)
        context = (overall['NO_CONTEXT']['bits_per_event']-overall['TRUE']['bits_per_event']>=.03 and
                   by_category['REL']['NO_CONTEXT']['bits_per_event']>
                   by_category['REL']['TRUE']['bits_per_event'])
        glim_specific = (overall['JAMO']['bits_per_event']-overall['TRUE']['bits_per_event']>=.03 and
                         overall['UNICODE']['bits_per_event']-overall['TRUE']['bits_per_event']>=.03)
    status = 'INCONCLUSIVE_SAMPLE' if not enough else ('LIMITED_SIGNAL' if oracle else 'NO_GAIN_IN_SCOPE')
    output = {'status':status,'execution_status':'COMPLETED_PENDING_AUDIT',
              'scope':'10-way aggregate completion class at causal previously seen-word prefixes',
              'source':source, 'all_events':len(events),
              'all_scores':scores(events),
              'strict_events':len(strict),
              'strict_unique_roots':len({e['root'] for e in strict}),
              'strict_documents':len(docs),
              'strict_relation_events':len(relation),
              'strict_relation_documents':len({e['document_id'] for e in relation}),
              'strict_label_counts':dict(collections.Counter(e['label'] for e in strict)),
              'strict_scores':overall, 'by_label':by_label,
              'by_category':by_category,'by_document':by_document,
              'gates':{'sample':enough,'oracle_removal':oracle,
                       'context_selection':context,'glim_specific':glim_specific},
              'router_model_bytes':(HERE/'ROUTER_MODEL.json').stat().st_size,
              'fit_model_sha256':lock['fit_model_sha256'],
              'eval_wall_seconds':time.perf_counter()-start}
    write(HERE/'EVAL_EVENTS.json',events)
    write(HERE/'RESULT.json',output)
    print(json.dumps({'status':status,'counts':{k:output[k] for k in
                      ('all_events','strict_events','strict_unique_roots',
                       'strict_documents','strict_relation_events','strict_relation_documents')},
                      'gates':output['gates'],'strict_scores':output['strict_scores'],
                      'eval_wall_seconds':output['eval_wall_seconds']},ensure_ascii=False))


if __name__ == '__main__':
    main()
