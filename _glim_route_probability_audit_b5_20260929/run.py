"""Read-only B-2 route probability audit; contract fixes every metric."""
import collections
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B2 = ROOT / '_glim_causal_relation_router_b2_20260929'
INPUTS = [
    ROOT / 'GLIM_DEFAULT_GOAL.md',
    B2 / 'ROUTER_MODEL.json',
    B2 / 'EVAL_EVENTS.json',
    B2 / 'RESULT.json',
    B2 / 'common.py',
    HERE / 'CONTRACT.md',
    HERE / 'run.py',
    HERE / 'audit.py',
    HERE / 'watch.py',
]
ROUTES = ('STOP', 'REL', 'OTHER')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(counts):
    den = sum(counts.get(x, 0) for x in ROUTES) + 3
    return {x: (counts.get(x, 0) + 1) / den for x in ROUTES}


def conditional(row, base):
    den = sum(row.get(x, 0) for x in ROUTES) + 8
    return {x: (row.get(x, 0) + 8 * base[x]) / den for x in ROUTES}


def auc(values):
    pos = [p for p, y in values if y]
    neg = [p for p, y in values if not y]
    assert pos and neg
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def main():
    # First create an immutable input/code ledger, then compute read-only metrics.
    lock = {'files': {str(p.relative_to(ROOT)): sha(p) for p in INPUTS}}
    save(HERE / 'INPUT_LOCK.json', lock)
    model, events, b2_result = read(B2 / 'ROUTER_MODEL.json'), read(B2 / 'EVAL_EVENTS.json'), read(B2 / 'RESULT.json')
    strict = [e for e in events if e['strict_new_raw_root']]
    assert len(events) == 849 and len(strict) == 293
    assert len({e['document_id'] for e in strict}) == 17
    assert sum(e['label'].startswith('R:') for e in strict) == 48
    assert b2_result['strict_events'] == 293 and b2_result['strict_relation_events'] == 48
    base = norm(model['route_global'])
    rows = []
    for e in strict:
        target = 'REL' if e['label'].startswith('R:') else e['label']
        assert target in ROUTES
        gate = e['features']['gate']
        gated = conditional(model['route_table'].get(gate, {}), base)
        assert abs(sum(base.values()) - 1) < 1e-12
        assert abs(sum(gated.values()) - 1) < 1e-12
        rows.append({'document_id': e['document_id'], 'root': e['root'],
                     'label': e['label'], 'target': target, 'gate': gate,
                     'stored_true_probability': e['score']['TRUE']['probability'],
                     'global': base, 'gated': gated})
    by_doc = collections.defaultdict(list)
    for row in rows:
        by_doc[row['document_id']].append(row)

    def score(name):
        out = {}
        for target in ROUTES:
            subset = [r for r in rows if r['target'] == target]
            out[target] = {'n': len(subset),
                           'mean_p_true_route': sum(r[name][target] for r in subset) / len(subset),
                           'route_loss_bits': sum(-math.log2(r[name][target]) for r in subset) / len(subset)}
        loss = sum(-math.log2(r[name][r['target']]) for r in rows) / len(rows)
        binary = sum(-math.log2(r[name]['REL'] if r['target'] == 'REL' else 1-r[name]['REL']) for r in rows) / len(rows)
        brier = sum((r[name]['REL']-int(r['target']=='REL'))**2 for r in rows) / len(rows)
        values = [(r[name]['REL'], r['target']=='REL') for r in rows]
        return {'route_logloss_bits': loss, 'rel_binary_logloss_bits': binary,
                'rel_brier': brier, 'rel_auc': auc(values),
                'p_rel_mean': sum(r[name]['REL'] for r in rows) / len(rows),
                'by_target': out}

    global_score, gate_score = score('global'), score('gated')
    wins = sum(sum(-math.log2(r['gated'][r['target']]) for r in group) <
               sum(-math.log2(r['global'][r['target']]) for r in group)
               for group in by_doc.values())
    gain = global_score['route_logloss_bits'] - gate_score['route_logloss_bits']
    passed = gain >= .02 and gate_score['rel_auc'] >= .55 and wins > len(by_doc)/2
    status = 'LIMITED_SIGNAL' if passed else ('INCONCLUSIVE' if gain > 0 else 'NO_GAIN_IN_SCOPE')
    result = {'status': status, 'execution_status': 'COMPLETED_PENDING_AUDIT',
              'scope': 'read-only exposed-development B-2 route audit',
              'input_events': len(events), 'strict_events': len(strict),
              'strict_documents': len(by_doc), 'strict_relation_events': 48,
              'global_route': global_score, 'gate_route': gate_score,
              'route_gain_bits_per_event': gain,
              'gate_document_wins': wins,
              'call_information_signal': passed,
              'relation_top1_count': sum(max(r['gated'], key=r['gated'].get) == 'REL' for r in rows if r['target']=='REL')}
    save(HERE / 'ROUTE_ROWS.json', rows)
    save(HERE / 'RESULT.json', result)
    print(json.dumps({k:result[k] for k in ('status','route_gain_bits_per_event',
          'gate_document_wins','call_information_signal','relation_top1_count')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
