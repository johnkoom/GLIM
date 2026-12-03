"""Posthoc exact scope correction for the frozen two-Hangul predicate."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '_glim_context_routes_20260919'
MODELS = ('BASE', 'CONTEXT_TRUE', 'CONTEXT_SHUFFLE')
EOS = 0x110000


def is_hangul(code):
    return 0xAC00 <= code <= 0xD7A3


def main():
    path = SOURCE / 'PREDICTIONS.json'
    preds = json.loads(path.read_text(encoding='utf8'))
    report = json.loads((HERE / 'RESULT.json').read_text(encoding='utf8'))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report['source_sha256']['PREDICTIONS.json']
    scopes = ('ELIGIBLE_RAW', 'OUTSIDE_RAW', 'ELIGIBLE_EOS', 'OUTSIDE_EOS')
    losses = {m: {s: [] for s in scopes} for m in MODELS}
    counts = {s: 0 for s in scopes}
    for row in preds:
        eligible = all(is_hangul(x) for x in row['h'])
        scope = ('ELIGIBLE_' if eligible else 'OUTSIDE_') + ('EOS' if row['y'] == EOS else 'RAW')
        counts[scope] += 1
        for model in MODELS:
            losses[model][scope].append(-math.log2(row['probabilities'][model]))
    sums = {m: {s: math.fsum(losses[m][s]) for s in scopes} for m in MODELS}
    assert counts['ELIGIBLE_RAW'] + counts['OUTSIDE_RAW'] == report['raw_characters']
    assert counts['ELIGIBLE_EOS'] + counts['OUTSIDE_EOS'] == report['eos_count']
    for model in MODELS:
        assert abs(math.fsum(sums[model][s] for s in scopes if s.endswith('RAW')) -
                   math.fsum(report['loss_bits'][model][c] for c in report['counts'] if c != 'EOS')) < 1e-8
    raw_bits = sums['CONTEXT_TRUE']['ELIGIBLE_RAW'] + sums['CONTEXT_TRUE']['OUTSIDE_RAW']
    output = {
        'kind': 'POSTHOC_SCOPE_CORRECTION',
        'original_preregistered_direction_flag': report['preregistered_direction'],
        'original_direction_flag_valid_for_two_hangul_scope': False,
        'prediction_sha256': report['source_sha256']['PREDICTIONS.json'],
        'counts': counts, 'loss_bits': sums,
        'eligible_raw_loss_fraction_context_true': sums['CONTEXT_TRUE']['ELIGIBLE_RAW'] / raw_bits,
        'outside_raw_loss_fraction_context_true': sums['CONTEXT_TRUE']['OUTSIDE_RAW'] / raw_bits,
        'gains_bits': {
            'CONTEXT_TRUE_vs_BASE': {s: sums['BASE'][s] - sums['CONTEXT_TRUE'][s] for s in scopes},
            'CONTEXT_TRUE_vs_CONTEXT_SHUFFLE': {s: sums['CONTEXT_SHUFFLE'][s] - sums['CONTEXT_TRUE'][s] for s in scopes},
        },
    }
    (HERE / 'POSTHOC_SCOPE_RESULT.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'counts': counts,
                      'eligible_raw_loss_fraction_context_true': output['eligible_raw_loss_fraction_context_true']},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
