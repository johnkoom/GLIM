"""Separate formulas and per-document trace grouping for the read-only audit."""
import json
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as x


def mixture_evidence_bits(v):
    z = v/math.log(2)
    return 1-max(z, 0)-math.log2(1+2**(-abs(z)))


def main():
    x.check_hashes()
    result = x.read(x.HERE/'RESULT.json')
    lock = x.read(x.PARENT/'MODEL_LOCK.json')
    choices = x.read(x.PARENT/'DOCUMENT_CHOICES.json')
    warm = x.read(x.PARENT/'WARM_STATE.json')
    final = x.read(x.PARENT/'FINAL_STATE.json')
    predictions = x.read(x.PARENT/'PREDICTIONS.json')
    identity_error = 0.
    identities = 0
    for state in (warm, final):
        for n in x.NAMES:
            for j in range(64):
                v = sum(map(mixture_evidence_bits, state['odds'][n][j]))
                identity_error = max(identity_error, abs(v-state['scores'][n][j]))
                identities += 1
    assert identity_error < 1e-8
    # Verify each one-step equality directly over a fixed arithmetic grid.
    step_error = 0.
    for odds in (-50., -10., -1., 0., 1., 10., 50.):
        for ratio in (.75, 1., 2., 7.):
            weight = 1/(1+math.exp(-odds))
            observed = -math.log2((1-weight)+weight*ratio)
            derived = mixture_evidence_bits(odds+math.log(ratio))-mixture_evidence_bits(odds)
            step_error = max(step_error, abs(observed-derived))
    assert step_error < 1e-12
    code = {n: {int(c): format(v, '058b') for c, v in lock['true_codes' if n == 'TRUE' else 'shuffle_codes'].items()} for n in x.NAMES}
    docs = {d['doc']: d for d in choices}
    changes = {d['doc']: {n: [[0.]*64 for _ in range(4)] for n in x.NAMES} for d in choices}
    selected_union = {n: set() for n in x.NAMES}
    index = sum(warm['hh'].values())
    with (x.PARENT/'BANK_TRACE.bin').open('rb') as stream:
        stream.seek(index*1024)
        for row in predictions:
            if not all(0xac00 <= c <= 0xd7a3 for c in row['h']):
                continue
            bank = struct.unpack('<128d', stream.read(1024))
            for offset, n in enumerate(x.NAMES):
                a, b = row['h']
                gate = 2*int(code[n][a][47])+int(code[n][b][42])
                selected_union[n].add(docs[row['doc']]['context_choices'][n][gate])
                for j in range(64):
                    changes[row['doc']][n][gate][j] += math.log2(row['probabilities']['BASE'])-math.log2(bank[offset*64+j])
            index += 1
        assert stream.read(1) == b''
    score_error = 0.
    entries = 0
    for i, d in enumerate(choices):
        next_scores = choices[i+1]['context_score_before'] if i+1 < len(choices) else final['context_scores']
        for n in x.NAMES:
            for g in range(4):
                for j in range(64):
                    expected = next_scores[n][g][j]-d['context_score_before'][n][g][j]
                    score_error = max(score_error, abs(changes[d['doc']][n][g][j]-expected))
                    entries += 1
    assert score_error < 1e-8
    for n in x.NAMES:
        assert sorted(selected_union[n]-{-1}) == result['warm_restricted_trace_diagnostic'][n]['selected_union']
    x.check_hashes()
    out = dict(status='PASS', independent_global_identities=identities,
        maximum_identity_error=identity_error, arithmetic_grid_checks=28,
        maximum_step_identity_error=step_error, independent_document_score_cells=entries,
        maximum_document_delta_error=score_error, protected_files_unchanged=True)
    x.dump('INDEPENDENT_AUDIT.json', out)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
