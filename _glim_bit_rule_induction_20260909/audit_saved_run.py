"""Independent scalar replay of frozen artifacts. Does not import learner or runner.

The canonical string encoder is used to build an independent full codebook.
Failure support inspection is post-hoc diagnosis, not a replacement evaluation.
"""
import hashlib
import json
import math
import random
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import glim_encoder as g

START = time.perf_counter()
N = 11172


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def rows(name):
    return [json.loads(line) for line in (HERE / name).read_text(encoding='utf-8').splitlines()]


def candidates(examples, width):
    choices = [set(range(4)) for _ in range(width)]
    for x, y in examples:
        for b in range(width):
            bit, target = (x >> b) & 1, (y >> b) & 1
            values = (bit, 1 - bit, 0, 1)
            choices[b] &= {op for op in range(4) if values[op] == target}
    return choices


def predict_word(choices, x):
    if any(not c for c in choices):
        return None
    return sum((((x >> b) & 1, 1 - ((x >> b) & 1), 0, 1)[min(c)]) << b
               for b, c in enumerate(choices))


def scalar_probability(prediction, target, alpha):
    if prediction is None:
        return 1.0 / N
    return (1.0 - alpha) / N + (alpha if prediction == target else 0.0)


def main():
    assert not (HERE / 'INDEPENDENT_AUDIT.json').exists()
    immutable = {p.name: sha(p) for p in HERE.iterdir() if p.is_file() and p.name != Path(__file__).name}
    lock, result = read('MODEL_LOCK.json'), read('RESULT.json')
    assert sha(HERE / 'MODEL_LOCK.json') == result['model_lock_sha256']
    train, cal, evaluation = rows('TRAIN.jsonl'), rows('CAL.jsonl'), rows('EVAL.jsonl')
    assert sha(HERE / 'TRAIN.jsonl') == lock['train_sha256']
    assert sha(HERE / 'CAL.jsonl') == lock['cal_sha256']
    for action in (f'r{i}' for i in range(9)):
        sets = [{r['input'] for r in rr if r['action'] == action} for rr in (train, cal, evaluation)]
        assert [len(s) for s in sets] == [20, 16, 128]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    target_map = list(range(N))
    random.Random(95093).shuffle(target_map)
    for row in train + cal + evaluation:
        idx = ord(row['input']) - 0xAC00
        c, rem = divmod(idx, 588)
        j, t = divmod(rem, 28)
        r = int(row['action'][1:])
        out = idx
        if r == 1: out = idx - c * 588
        if r == 2: out = idx + (9 - c) * 588
        if r == 3: out = idx - j * 28
        if r == 4: out = idx + (13 - j) * 28
        if r == 5: out = idx - t
        if r == 6: out = idx + 4 - t
        if r == 7: out = idx - t + (4 if c % 2 != j % 2 else 0)
        if r == 8: out = target_map[idx]
        assert chr(0xAC00 + out) == row['target']
    true_codes = [int(g.encode_syllable(chr(0xAC00 + i)), 2) for i in range(N)]
    tables = {
        'canonical58': true_codes,
        'jamo15': [(i // 588) * 1024 + ((i // 28) % 21) * 32 + i % 28 for i in range(N)],
        'id14': list(range(N)),
    }
    data = (HERE / 'shuffle58_CODEC.bin').read_bytes()
    permutation = struct.unpack('<' + 'H' * N, data[272:272 + 2 * N])
    tables['shuffle58'] = [true_codes[i] for i in permutation]
    expected_predictions = {(r['arm'], r['action'], r['input']): r for r in rows('PREDICTIONS.jsonl')}
    max_error = max_score_error = 0.0
    compared, failures = 0, []
    for arm, table in tables.items():
        inverse = {code: chr(0xAC00 + i) for i, code in enumerate(table)}
        assert len(inverse) == N
        encode = lambda char: table[ord(char) - 0xAC00]
        for action, model in lock['models'][arm].items():
            examples = [(encode(r['input']), encode(r['target'])) for r in train if r['action'] == action]
            choices = candidates(examples, model['width'])
            masks = [sum(1 << b for b, c in enumerate(choices) if op in c) for op in range(4)]
            assert masks == model['masks']
            assert math.prod(map(len, choices)) == model['syntactic_candidates']
            slices = [candidates(examples[i::3], model['width']) for i in range(3)]
            assert [a & b & c for a, b, c in zip(*slices)] == choices
            cal_rows = [r for r in cal if r['action'] == action]
            good = sum(inverse.get(predict_word(choices, encode(r['input']))) == r['target'] for r in cal_rows)
            assert model['alpha'] == (good + 1) / 18
            total_bits = identity_bits = 0.0
            correct = legal = 0
            for row in (r for r in evaluation if r['action'] == action):
                code = predict_word(choices, encode(row['input']))
                pred = inverse.get(code)
                p = scalar_probability(pred, row['target'], model['alpha'])
                saved = expected_predictions[(arm, action, row['input'])]
                assert pred == saved['prediction']
                max_error = max(max_error, abs(p - saved['target_probability']))
                total_bits -= math.log2(p)
                identity_bits -= math.log2(scalar_probability(row['input'], row['target'], model['identity_alpha']))
                correct += pred == row['target']
                legal += pred is not None
                compared += 1
                if arm == 'canonical58' and int(action[1:]) < 7 and pred != row['target']:
                    force_zero = force_one = 0
                    ambiguous_bits = []
                    x = encode(row['input'])
                    for bit, ops in enumerate(choices):
                        values = ((x >> bit) & 1, 1 - ((x >> bit) & 1), 0, 1)
                        outcomes = {values[op] for op in ops}
                        if outcomes == {0}: force_zero |= 1 << bit
                        if outcomes == {1}: force_one |= 1 << bit
                        if len(outcomes) > 1:
                            ambiguous_bits.append({'lsb_position': bit, 'allowed_actions': sorted(ops),
                                                   'input_bit': (x >> bit) & 1,
                                                   'train_input_values': sorted({(a >> bit) & 1 for a, _ in examples})})
                    support = [chr(0xAC00 + i) for i, y in enumerate(true_codes)
                               if y & force_zero == 0 and y & force_one == force_one]
                    failures.append({'action': action, 'input': row['input'], 'target': row['target'],
                                     'original_prediction': pred, 'raw_program_output_code': code,
                                     'legal_support_count_in_original_version_space': len(support),
                                     'legal_support_first_20': support[:20], 'target_is_in_support': row['target'] in support,
                                     'ambiguous_bits': ambiguous_bits,
                                     'scope': 'post-hoc support inspection; no changed predictor or rescore'})
            saved_scores = result['results'][arm][action]
            assert (correct, legal) == (saved_scores['correct'], saved_scores['legal_predictions'])
            max_score_error = max(max_score_error, abs(total_bits / 128 - saved_scores['conditional_bits_per_output']),
                                  abs(identity_bits / 128 - saved_scores['identity_conditional_bits_per_output']))
    assert compared == 4608 and max_error == 0 and max_score_error <= 1e-12
    assert all(sha(HERE / name) == expected for name, expected in immutable.items())
    assert all(sha(path) == expected for path, expected in read('RUN_STARTED.json')['protected_sha256'].items())
    duration = time.perf_counter() - START
    assert duration <= 6.0
    audit = {'status': 'PASS_INDEPENDENT_SAVED_RESULT_AUDIT',
             'independent_learner': 'per-bit truth-table sets; no original learner or runner import',
             'independent_codec': 'full canonical string encoder codebook; arithmetic jamo/ID; saved permutation',
             'conditional_predictions_recomputed': compared, 'max_probability_error': max_error,
             'max_conditional_score_error': max_score_error,
             'three_way_summary_intersections_verified': 36,
             'all_original_artifacts_unchanged': True,
             'synthetic_generator_pairs_verified': len(train) + len(cal) + len(evaluation),
             'post_hoc_failure_support': failures,
             'audit_elapsed_seconds': duration,
             'main_plus_audit_script_seconds': read('RUN_FINISHED.json')['elapsed_seconds'] + duration,
             'audit_code_sha256': sha(Path(__file__)), 'frozen_result_sha256': sha(HERE / 'RESULT.json')}
    with (HERE / 'INDEPENDENT_AUDIT.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
