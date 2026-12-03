"""Recompute the locked B-2 gate-route audit independently of run.py."""
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B2 = ROOT / '_glim_causal_relation_router_b2_20260929'
B1 = ROOT / '_glim_relation_family_b_20260929'
sys.path.insert(0, str(B2))
from common import distribution, shuffle_map  # noqa: E402


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_close(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-13), (a, b)


def main():
    lock = load(HERE / 'INPUT_LOCK.json')
    for rel, expected in lock['files'].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    model = load(B2 / 'ROUTER_MODEL.json')
    events = load(B2 / 'EVAL_EVENTS.json')
    rows = load(HERE / 'ROUTE_ROWS.json')
    result = load(HERE / 'RESULT.json')
    b1 = load(B1 / 'FIT_MODEL.json')
    strict = [e for e in events if e['strict_new_raw_root']]
    assert len(strict) == len(rows) == 293
    route_keys = ('STOP', 'REL', 'OTHER')
    counts = model['route_global']
    base_den = 3 + sum(counts.get(k, 0) for k in route_keys)
    base = {k: (1+counts.get(k, 0))/base_den for k in route_keys}
    global_loss = gate_loss = binary_gate = brier_gate = 0.0
    comparison = []
    wins = {}
    max_probability_error = 0.0
    perm = shuffle_map()
    for original, row in zip(strict, rows):
        assert (row['document_id'], row['root'], row['label'], row['gate']) == (
            original['document_id'], original['root'], original['label'], original['features']['gate'])
        target = 'REL' if original['label'].startswith('R:') else original['label']
        assert row['target'] == target
        gate_counts = model['route_table'].get(row['gate'], {})
        denominator = 8 + sum(gate_counts.get(k, 0) for k in route_keys)
        gated = {k: (gate_counts.get(k, 0)+8*base[k])/denominator for k in route_keys}
        assert abs(sum(gated.values())-1) < 1e-12
        for k in route_keys:
            check_close(row['global'][k], base[k])
            check_close(row['gated'][k], gated[k])
        full = distribution(model, b1, original, 'TRUE', perm)
        error = abs(full[original['label']] - row['stored_true_probability'])
        max_probability_error = max(max_probability_error, error)
        assert error < 1e-13
        lg, lt = -math.log2(base[target]), -math.log2(gated[target])
        global_loss += lg
        gate_loss += lt
        d = wins.setdefault(row['document_id'], [0.0, 0.0])
        d[0] += lg
        d[1] += lt
        is_rel = target == 'REL'
        binary_gate -= math.log2(gated['REL'] if is_rel else 1-gated['REL'])
        brier_gate += (gated['REL']-is_rel)**2
        comparison.append((gated['REL'], is_rel))
    pos = [p for p, y in comparison if y]
    neg = [p for p, y in comparison if not y]
    assert len(pos) == 48 and len(neg) == 245
    auc = sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))
    doc_wins = sum(x<y for y,x in wins.values())
    check_close(global_loss/293, result['global_route']['route_logloss_bits'])
    check_close(gate_loss/293, result['gate_route']['route_logloss_bits'])
    check_close(binary_gate/293, result['gate_route']['rel_binary_logloss_bits'])
    check_close(brier_gate/293, result['gate_route']['rel_brier'])
    check_close(auc, result['gate_route']['rel_auc'])
    assert doc_wins == result['gate_document_wins']
    passed = (global_loss-gate_loss)/293 >= .02 and auc >= .55 and doc_wins > len(wins)/2
    assert passed == result['call_information_signal']
    output = {'status':'PASS','locked_files':len(lock['files']), 'strict_events_verified':293,
              'strict_relation_events_verified':48, 'document_wins_verified':doc_wins,
              'max_original_true_probability_error':max_probability_error,
              'gate_route_bits_verified':gate_loss/293,'gate_auc_verified':auc}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
