"""Read-only post hoc coverage diagnosis; never changes the B-9 gate."""
import collections
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    result = read(HERE / 'RESULT.json')
    rows = read(HERE / 'PREDICTIONS.json')
    train = ''.join(json.loads(line)['text'] for line in
                    (HERE / 'TRAIN.jsonl').read_text(encoding='utf8').splitlines())
    selected = read(HERE / 'SELECTION.json')
    tiers = collections.Counter()
    positives = collections.Counter()
    exact_copy = collections.Counter()
    losses = collections.Counter()
    for row in rows:
        event = row['event']
        a_new = event['a']['root'] not in train
        b_new = event['b']['root'] not in train
        tier = 'both_new' if a_new and b_new else 'a_new_only' if a_new else (
            'b_new_only' if b_new else 'both_seen')
        tiers[tier] += 1
        if event['y']:
            positives[tier] += 1
            exact_copy[tier] += event['exact_source_word_copy']
            for arm in ('RECENCY', 'UNBOUND', 'BOUND', 'SWAPPED'):
                losses[arm] += -math.log2(row['p'][arm][event['y']])
    assert tiers['both_new'] == result['strict_events']
    assert positives['both_new'] == result['strict_positive']
    output = dict(status='POST_HOC_DIAGNOSIS_ONLY',
                  result_sha256=hashlib.sha256((HERE / 'RESULT.json').read_bytes()).hexdigest(),
                  eval_raw_chars=selected['eval']['chars'], eval_events=len(rows),
                  eval_positives=sum(positives.values()),
                  tier_events=dict(tiers), tier_positives=dict(positives),
                  tier_exact_source_word_copy=dict(exact_copy),
                  positive_label_loss_bits=dict(losses),
                  recency_positive_loss_divided_by_eval_raw_chars=(
                      losses['RECENCY'] / selected['eval']['chars']),
                  caveat='Three-class conditional label loss mass, not whole-text LM BPC; no model or threshold selection.')
    with (HERE / 'DIAGNOSIS.json').open('x', encoding='utf8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(json.dumps(output, ensure_ascii=False))


if __name__ == '__main__':
    main()
