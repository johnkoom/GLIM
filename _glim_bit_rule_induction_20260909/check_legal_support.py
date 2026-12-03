"""Parameter-free follow-up on saved constraints; no training and no quality rescore."""
import hashlib
import itertools
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import glim_encoder as g
from legal_support import component_support, answer_from_components

START = time.perf_counter()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not (HERE / 'LEGAL_SUPPORT_RESULT.json').exists()
    frozen_names = ('RESULT.json', 'MODEL_LOCK.json', 'INDEPENDENT_AUDIT.json', 'EVAL.jsonl')
    frozen = {name: sha(HERE / name) for name in frozen_names}
    models = json.loads((HERE / 'MODEL_LOCK.json').read_text(encoding='utf-8'))['models']['canonical58']
    audit = json.loads((HERE / 'INDEPENDENT_AUDIT.json').read_text(encoding='utf-8'))
    parts_flat = struct.unpack('<' + 'I' * 68, (HERE / 'canonical58_CODEC.bin').read_bytes())
    parts = (parts_flat[:19], parts_flat[19:40], parts_flat[40:])
    codes = [int(g.encode_syllable(chr(0xAC00 + i)), 2) for i in range(11172)]

    def brute(masks, x, return_indices=False):
        # Independently derives output constraints using scalar action truth tables.
        force_zero = force_one = 0
        for bit in range(58):
            a = (x >> bit) & 1
            outputs = (a, 1 - a, 0, 1)
            values = {outputs[op] for op in range(4) if (masks[op] >> bit) & 1}
            if not values:
                return [] if return_indices else (0, None)
            if values == {0}: force_zero |= 1 << bit
            if values == {1}: force_one |= 1 << bit
        alive = [i for i, y in enumerate(codes) if not (y & force_zero) and (y & force_one) == force_one]
        if return_indices:
            return alive
        return len(alive), chr(0xAC00 + alive[0]) if len(alive) == 1 else None

    # Faster baseline for timing: same packed derivation, full legal-code scan.
    # This prevents attributing scalar-versus-packed gains to field factorization.
    def full_scan(masks, x):
        c, n, z, o = masks
        full = (1 << 58) - 1
        possible_zero = ((c & ~x) | (n & x) | z) & full
        possible_one = ((c & x) | (n & ~x) | o) & full
        if (possible_zero | possible_one) != full:
            return 0, None
        forbidden_one, required_one = full ^ possible_one, full ^ possible_zero
        count, last = 0, None
        for i, y in enumerate(codes):
            if not (y & forbidden_one) and (y & required_one) == required_one:
                count += 1
                last = i
        return count, chr(0xAC00 + last) if count == 1 else None

    queries = [(action, codes[i * 11171 // 63]) for action in models for i in range(64)]
    for case in audit['post_hoc_failure_support']:
        queries.append((case['action'], int(g.encode_syllable(case['input']), 2)))
    for action, x in queries:
        m = models[action]['masks']
        alive = component_support(m, x, parts)
        indices = [c * 588 + j * 28 + t for c, j, t in itertools.product(*alive)]
        expected = brute(m, x, True)
        assert indices == expected
        assert answer_from_components(alive) == full_scan(m, x)
    # Fixed 16 evenly spaced inputs per positive rule for bounded timing.
    timed = [(action, codes[i * 11171 // 15]) for action in list(models)[:7] for i in range(16)]
    timings = {'factorized': [], 'full_scan': []}
    for repeat in range(5):
        for arm in (('factorized', 'full_scan') if repeat % 2 == 0 else ('full_scan', 'factorized')):
            began = time.perf_counter()
            for action, x in timed:
                masks = models[action]['masks']
                if arm == 'factorized':
                    answer_from_components(component_support(masks, x, parts))
                else:
                    full_scan(masks, x)
            timings[arm].append(time.perf_counter() - began)
    began = time.perf_counter()
    chars = [chr(0xAC00 + i * 11171 // 15) for _ in range(7) for i in range(16)]
    encoded_again = [int(g.encode_syllable(char), 2) for char in chars]
    encoding_seconds = time.perf_counter() - began
    assert [x for _, x in timed] == encoded_again
    details = []
    for case in audit['post_hoc_failure_support']:
        x = int(g.encode_syllable(case['input']), 2)
        alive = component_support(models[case['action']]['masks'], x, parts)
        details.append({'input': case['input'], 'target': case['target'],
                        'support_size': math.prod(map(len, alive)),
                        'forced_output': answer_from_components(alive)[1],
                        'surviving_component_indices': alive})
    medians = {k: statistics.median(v) for k, v in timings.items()}
    assert all(sha(HERE / name) == h for name, h in frozen.items())
    elapsed = time.perf_counter() - START
    assert elapsed <= 8.0
    result = {'status': 'PASS_EXACT_LEGAL_SUPPORT_FACTORIZATION_COMPONENT',
              'same_support_queries_checked': len(queries), 'mismatches': 0,
              'support_operations_per_nonempty_query': {'component_candidates': 68, 'whole_syllable_candidates': 11172},
              'timings_seconds': timings, 'median_seconds': medians,
              'full_scan_over_factorized_speedup': medians['full_scan'] / medians['factorized'],
              'timed_queries_per_batch': len(timed),
              'input_string_encoding_seconds_for_one_batch': encoding_seconds,
              'timing_boundary': 'preencoded input; both derive constraints with packed operations; full scan and factorization return support count and unique output, not a full distribution or LM prediction',
              'original_failure_support_inspection': details,
              'elapsed_seconds': elapsed,
              'cumulative_script_seconds': audit['main_plus_audit_script_seconds'] + elapsed,
              'main_result_and_locks_unchanged': True,
              'frozen_sha256': frozen, 'new_training_runs': 0, 'new_eval_scores': 0, 'gpu_runs': 0,
              'claim_limits': ['Generalization scores remain those of the original failed mechanical gate.',
                               'The exact factorization requires separate C/J/T fields and independent per-bit constraints.',
                               'Ordinary jamo15 can use the same product legality; this is not exclusive canonical58 superiority.',
                               'Full enumeration is a correctness reference, not the strongest optimized comparator.']}
    with (HERE / 'LEGAL_SUPPORT_RESULT.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
