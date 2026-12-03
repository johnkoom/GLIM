"""One forward pass of frozen B-2/B-4 models on B-6 selected raw documents."""
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = ROOT / '_glim_natural_relation_coverage_20260929'
B1 = ROOT / '_glim_relation_family_b_20260929'
B2 = ROOT / '_glim_causal_relation_router_b2_20260929'
B4 = ROOT / '_glim_position_relation_router_b4_20260929'
sys.path.insert(0, str(A))
from run import scan  # noqa: E402
sys.path.insert(0, str(B2))
from common import distribution, extract_events, prior_prob, shuffle_map, smooth_prob  # noqa: E402
sys.path.insert(0, str(B4))
from eval import new_distribution  # noqa: E402

OLD_NAMES = ('NO_CONTEXT','TRUE','JAMO','UNICODE','NO_STRUCT','SHUFFLE','GLOBAL','FLAT_GATE')
NEW_NAMES = ('POSITION_GLIM','POSITION_JAMO','POSITION_UNICODE','POSITION_NO_STRUCT','POSITION_SHUFFLE')
ROUTES = ('STOP','REL','OTHER')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')), encoding='utf-8')


def verify_lock():
    lock = load(HERE / 'MODEL_LOCK.json')
    for relative, value in lock['files'].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != value:
            raise RuntimeError('LOCK_MISMATCH ' + relative)
    return lock


def positions(raw_rows, occurrences):
    by_para = collections.defaultdict(list)
    for x in occurrences:
        by_para[(x['document_id'], x['paragraph_id'])].append(x)
    out = {}
    for line in raw_rows:
        key = (line['document_id'], line['paragraph_id'])
        pos = 0
        previous_end = None
        for x in sorted(by_para.pop(key, []), key=lambda v:v['start']):
            if previous_end is not None and set(line['text'][previous_end:x['start']]) & set('.?!'):
                pos = 0
            assert line['text'][x['start']:x['end']] == x['word']
            k = (line['document_id'], line['paragraph_id'], x['start'], x['end'])
            assert k not in out
            out[k] = '0' if pos == 0 else '1-2' if pos <= 2 else '3+'
            pos += 1
            previous_end = x['end']
    assert not by_para and len(out) == len(occurrences)
    return out


def auc(rows):
    pos = [r['route']['gate']['REL'] for r in rows if r['target']=='REL']
    neg = [r['route']['gate']['REL'] for r in rows if r['target']!='REL']
    if not pos or not neg:
        return None
    return sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))


def main():
    assert not (HERE / 'RESULT.json').exists()
    lock = verify_lock()
    raw = [json.loads(line) for line in (HERE/'FORWARD.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len({x['document_id'] for x in raw}) == 17
    b1 = load(B1/'FIT_MODEL.json')
    router = load(B2/'ROUTER_MODEL.json')
    posmodel = load(B4/'FIT_POSITION_MODEL.json')
    occurrences, chunks = scan(raw)
    assert chunks <= 30000
    write(HERE/'FORWARD_OCCURRENCES.json', occurrences)
    events, source = extract_events(HERE/'FORWARD.jsonl', HERE/'FORWARD_OCCURRENCES.json', b1, 10000)
    pmap = positions(raw, occurrences)
    fit_lines = [json.loads(line)['text'] for line in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf-8').splitlines()]
    perm = shuffle_map()
    route_global = prior_prob(router['route_global'], router['routes'])
    rows = []
    for e in events:
        assert len(rows) < 10000
        pos = pmap[(e['document_id'],e['paragraph_id'],e['start'],e['end'])]
        target = 'REL' if e['label'].startswith('R:') else e['label']
        route_gate = smooth_prob(router['route_table'], e['features']['gate'], route_global, router['routes'])
        assert abs(sum(route_gate.values()) - 1) < 1e-12
        row = {'document_id': e['document_id'], 'paragraph_id': e['paragraph_id'],
               'start': e['start'], 'end': e['end'], 'word': e['word'],
               'root': e['root'], 'label': e['label'], 'target': target,
               'gate': e['features']['gate'], 'position': pos,
               'strict': not any(e['root'] in line for line in fit_lines),
               'route': {'global':route_global, 'gate':route_gate},
               'bits':{}, 'top1':{}}
        for name in OLD_NAMES + NEW_NAMES:
            dist = (distribution(router,b1,e,name,perm) if name in OLD_NAMES else
                    new_distribution(router,b1,posmodel,e,pos,name,perm))
            assert abs(sum(dist.values())-1) < 1e-12
            p = dist[e['label']]
            row['bits'][name] = -math.log2(p)
            first = max(router['labels'],key=lambda x:(dist[x],-router['labels'].index(x)))
            row['top1'][name] = int(first == e['label'])
        assert row['bits']['TRUE'] == row['bits']['JAMO'] == row['bits']['UNICODE']
        assert row['bits']['POSITION_GLIM'] == row['bits']['POSITION_JAMO'] == row['bits']['POSITION_UNICODE']
        rows.append(row)
    strict = [r for r in rows if r['strict']]
    rel = [r for r in strict if r['target']=='REL']
    docs = sorted({r['document_id'] for r in strict})
    rel_docs = sorted({r['document_id'] for r in rel})
    sample = (len(strict)>=150 and len({r['root'] for r in strict})>=75 and len(docs)>=10 and
              len(rel)>=30 and len(rel_docs)>=8)
    def score(subset, name):
        return sum(x['bits'][name] for x in subset)/len(subset) if subset else None
    overall = {name:score(strict,name) for name in OLD_NAMES+NEW_NAMES}
    relation = {name:score(rel,name) for name in OLD_NAMES+NEW_NAMES}
    position_wins = sum(sum(r['bits']['POSITION_GLIM'] for r in rel if r['document_id']==d) <
                        sum(r['bits']['NO_CONTEXT'] for r in rel if r['document_id']==d)
                        for d in rel_docs)
    def route_loss(subset, arm):
        return sum(-math.log2(r['route'][arm][r['target']]) for r in subset)/len(subset) if subset else None
    route_scores = {'global':route_loss(strict,'global'), 'gate':route_loss(strict,'gate')}
    route_wins = sum(route_loss([r for r in strict if r['document_id']==d], 'gate') <
                     route_loss([r for r in strict if r['document_id']==d], 'global') for d in docs)
    route_auc = auc(strict)
    position_signal = bool(sample and overall['NO_CONTEXT']-overall['POSITION_GLIM']>=.03 and
                           relation['NO_CONTEXT']-relation['POSITION_GLIM']>=.10 and
                           position_wins>len(rel_docs)/2)
    route_signal = bool(sample and route_scores['global']-route_scores['gate']>=.02 and
                        route_auc>=.55 and route_wins>len(docs)/2)
    glim_quality_signal = bool(sample and overall['POSITION_JAMO']-overall['POSITION_GLIM']>=.03 and
                               overall['POSITION_UNICODE']-overall['POSITION_GLIM']>=.03)
    status = ('INCONCLUSIVE_SAMPLE' if not sample else
              'LIMITED_SIGNAL' if position_signal or route_signal else 'NO_GAIN_IN_SCOPE')
    result = {'status':status,'execution_status':'COMPLETED_PENDING_AUDIT',
              'scope':'branch-new frozen forward 10-way aggregate completion',
              'selected_documents':lock['forward_documents'],'selected_characters':lock['forward_characters'],
              'all_events':len(rows),'strict_events':len(strict),
              'strict_roots':len({r['root'] for r in strict}), 'strict_documents':len(docs),
              'strict_relation_events':len(rel),'strict_relation_documents':len(rel_docs),
              'sample_gate':sample,'overall_bits':overall,'relation_bits':relation,
              'overall_top1':{n:sum(r['top1'][n] for r in strict) for n in OLD_NAMES+NEW_NAMES},
              'relation_top1':{n:sum(r['top1'][n] for r in rel) for n in OLD_NAMES+NEW_NAMES},
              'position_relation_document_wins':position_wins,
              'route_bits':route_scores,'route_auc':route_auc,'route_document_wins':route_wins,
              'gates':{'position_selection':position_signal,'call_information':route_signal,
                       'glim_quality':glim_quality_signal},
              'by_document':{d:{'events':sum(r['document_id']==d for r in strict),
                                'relations':sum(r['document_id']==d for r in rel),
                                'position_rel_gain_bits':sum(r['bits']['NO_CONTEXT']-r['bits']['POSITION_GLIM'] for r in rel if r['document_id']==d),
                                'route_gain_bits':sum(-math.log2(r['route']['global'][r['target']])+math.log2(r['route']['gate'][r['target']]) for r in strict if r['document_id']==d)} for d in docs},
              'source':source}
    write(HERE/'FORWARD_EVENTS.json', rows)
    write(HERE/'RESULT.json', result)
    print(json.dumps({k:result[k] for k in ('status','all_events','strict_events','strict_relation_events','sample_gate','route_bits','route_auc','gates')},ensure_ascii=False))


if __name__ == '__main__':
    main()
