"""Independent paragraph replay and summation for the posthoc scope correction."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '_glim_context_routes_20260919'
MODELS = ('BASE', 'CONTEXT_TRUE', 'CONTEXT_SHUFFLE')
EOS = 0x110000


def main():
    result = json.loads((HERE / 'POSTHOC_SCOPE_RESULT.json').read_text(encoding='utf8'))
    paras = [json.loads(x) for x in (SOURCE / 'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    preds = json.loads((SOURCE / 'PREDICTIONS.json').read_text(encoding='utf8'))
    buckets = {scope: [] for scope in result['counts']}
    n = 0
    for para in paras:
        prev2, prev1 = -2, -1
        for next_code in [ord(c) for c in para['text']] + [EOS]:
            row = preds[n]
            assert row['y'] == next_code and row['h'] == [prev2, prev1]
            eligible = (0xAC00 <= prev2 <= 0xD7A3) and (0xAC00 <= prev1 <= 0xD7A3)
            scope = ('ELIGIBLE_' if eligible else 'OUTSIDE_') + ('EOS' if next_code == EOS else 'RAW')
            buckets[scope].append(row)
            prev2, prev1 = prev1, next_code
            n += 1
    assert n == len(preds)
    assert {s: len(rows) for s, rows in buckets.items()} == result['counts']
    errors = []
    for model in MODELS:
        for scope, rows in buckets.items():
            value = math.fsum(-math.log(row['probabilities'][model], 2) for row in rows)
            errors.append(abs(value - result['loss_bits'][model][scope]))
    assert max(errors) < 1e-8
    assert not result['original_direction_flag_valid_for_two_hangul_scope']
    audit = {'verdict': 'PASS', 'events': n, 'max_loss_bits_error': max(errors),
             'original_direction_flag_invalidated': True}
    (HERE / 'POSTHOC_SCOPE_AUDIT.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
