"""One bounded CPU diagnostic; see CONTRACT.md for its deliberately narrow scope."""
import ctypes
import hashlib
import itertools
import json
import math
import random
import statistics
import struct
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import glim_encoder as g
from bit_rules import VersionSpace, ScalarSpace, Program

N = 11172
SEED = 95091
NAMES = ('IDENTITY', 'CHO_0', 'CHO_9', 'JUNG_0', 'JUNG_13', 'JONG_0', 'JONG_4', 'COUPLED', 'RANDOM')
ARMS = ('canonical58', 'jamo15', 'id14', 'shuffle58')
LIMIT_SECONDS = 24.0  # six seconds of the cumulative contract reserved for independent audit
START = time.perf_counter()
UPDATES = 0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, obj):
    with (HERE / name).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def peak_bytes():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                    *[(x, ctypes.c_size_t) for x in ('PeakWorkingSetSize', 'WorkingSetSize',
                       'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                       'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError('Cannot measure working set')
    return counters.PeakWorkingSetSize


def budget():
    if time.perf_counter() - START > LIMIT_SECONDS:
        raise RuntimeError('Main time budget exceeded')
    if peak_bytes() > 192 * 1024**2:
        raise RuntimeError('Memory budget exceeded')
    if UPDATES > 2_000_000:
        raise RuntimeError('Update budget exceeded')


def roles(i):
    return i // 588, i // 28 % 21, i % 28


class Codec:
    def __init__(self, name):
        self.name = name
        self.width = 15 if name == 'jamo15' else 14 if name == 'id14' else 58
        self.parts = []
        self.reverse_parts = []
        specifications = ((g.CHOSUNG_LIST, 16, g.get_consonant_bits),
                          (g.JUNGSUNG_LIST, 10, g.get_vowel_bits),
                          (g.JONGSUNG_LIST, 18, g.get_consonant_bits)) if self.width == 58 else ()
        for letters, slot, getter in specifications:
            words = []
            for letter in letters:
                payload = getter(letter) if letter else ''
                words.append((len(payload) << slot) | (int(payload, 2) << (slot - len(payload)) if payload else 0))
            self.parts.append(words)
            self.reverse_parts.append({w: i for i, w in enumerate(words)})
        self.permutation = list(range(N)) if name == 'shuffle58' else []
        random.Random(SEED + 3).shuffle(self.permutation)
        self.inverse = [0] * N if name == 'shuffle58' else []
        for i, j in enumerate(self.permutation):
            self.inverse[j] = i

    def encode(self, char):
        i = ord(char) - 0xAC00
        if not 0 <= i < N:
            raise ValueError('This component only accepts modern Hangul syllables')
        if self.name == 'id14':
            return i
        if self.name == 'shuffle58':
            i = self.permutation[i]
        c, j, t = roles(i)
        if self.name == 'jamo15':
            return (c << 10) | (j << 5) | t
        return (self.parts[0][c] << 37) | (self.parts[1][j] << 23) | self.parts[2][t]

    def decode(self, x):
        if self.name == 'id14':
            return chr(0xAC00 + x) if 0 <= x < N else None
        if self.name == 'jamo15':
            c, j, t = x >> 10, (x >> 5) & 31, x & 31
            if c >= 19 or j >= 21 or t >= 28:
                return None
        else:
            vals = (x >> 37, (x >> 23) & ((1 << 14) - 1), x & ((1 << 23) - 1))
            try:
                c, j, t = (r[v] for r, v in zip(self.reverse_parts, vals))
            except KeyError:
                return None
        i = c * 588 + j * 28 + t
        if self.name == 'shuffle58':
            i = self.inverse[i]
        return chr(0xAC00 + i)

    def payload(self):
        # Minimal explicit codec tables for this implementation; inverse tables included.
        if self.name in ('id14', 'jamo15'):
            return b''
        out = b''.join(struct.pack('<I', v) for a in self.parts for v in a)
        if self.name == 'shuffle58':
            out += struct.pack('<' + 'H' * N, *self.permutation)
            out += struct.pack('<' + 'H' * N, *self.inverse)
        return out


def records(stage):
    lo, hi = {'train': (0, 20), 'cal': (20, 36), 'eval': (36, 164)}[stage]
    null_map = list(range(N))
    random.Random(SEED + 2).shuffle(null_map)
    result = []
    for r, name in enumerate(NAMES):
        ids = list(range(N))
        random.Random(SEED + 100 * r).shuffle(ids)
        for i in ids[lo:hi]:
            c, j, t = roles(i)
            if r == 1: c = 0
            if r == 2: c = 9
            if r == 3: j = 0
            if r == 4: j = 13
            if r == 5: t = 0
            if r == 6: t = 4
            if r == 7: t = 4 if ((c ^ j) & 1) else 0
            target = null_map[i] if r == 8 else c * 588 + j * 28 + t
            result.append({'action': f'r{r}', 'input': chr(0xAC00 + i), 'target': chr(0xAC00 + target)})
    return result


def write_records(name, rows):
    with (HERE / name).open('x', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def predict(codec, program, char):
    return None if program is None else codec.decode(program.apply(codec.encode(char)))


def probability(prediction, target, alpha):
    return 1 / N if prediction is None else (1 - alpha) / N + (alpha if prediction == target else 0)


def self_check(codecs):
    global UPDATES
    for i in range(N):
        char = chr(0xAC00 + i)
        assert codecs['canonical58'].encode(char) == int(g.encode_syllable(char), 2)
        for codec in codecs.values():
            assert codec.decode(codec.encode(char)) == char
    assert {codecs['canonical58'].encode(chr(0xAC00 + i)) for i in range(N)} == {
        codecs['shuffle58'].encode(chr(0xAC00 + i)) for i in range(N)}
    brute_programs = tuple(itertools.product(range(4), repeat=4))
    rng = random.Random(SEED + 4)
    tested, ambiguous = 0, 0
    for case in range(32):
        pairs = [(rng.randrange(16), rng.randrange(16)) for _ in range(6)]
        if case < 16:
            ops = rng.choice(brute_programs)
            pairs = [(x, sum((((x >> b) & 1, 1 - ((x >> b) & 1), 0, 1)[op]) << b
                             for b, op in enumerate(ops))) for x in (0, 1, 3, 5, 9, 15)]
        s, scalar = VersionSpace(4), ScalarSpace(4)
        for x, y in pairs:
            s.observe(x, y)
            scalar.observe(x, y)
            UPDATES += 2
        live = [ops for ops in brute_programs if all(
            sum((((x >> b) & 1, 1 - ((x >> b) & 1), 0, 1)[op]) << b
                for b, op in enumerate(ops)) == y for x, y in pairs)]
        assert s.candidate_count() == len(live)
        assert s.masks == scalar.masks()
        assert all(all(op in scalar.allowed[bit] for bit, op in enumerate(ops)) for ops in live)
        chunks = [VersionSpace(4) for _ in range(3)]
        for index, (x, y) in enumerate(pairs):
            chunks[index % 3].observe(x, y)
            UPDATES += 1
        assert chunks[0].merge(chunks[1]).merge(chunks[2]).masks == s.masks
        assert chunks[0].merge(chunks[1].merge(chunks[2])).masks == s.masks
        assert s.merge(s).masks == s.masks
        restored = VersionSpace(4, json.loads(json.dumps(s.masks)))
        assert restored.masks == s.masks
        p = s.compile()
        for x in range(16):
            assert (None if p is None else p.apply(x)) == scalar.apply(x)
        tested += 1
        ambiguous += len(live) > 1
    underspecified = VersionSpace(4)
    underspecified.observe(0, 0)
    assert underspecified.candidate_count() == 16
    assert underspecified.compile().apply(15) == 15  # ZERO is equally consistent with that one example.
    return {'status': 'PASS_EXACT_COMPONENT_CHECKS', 'codec_roundtrips': N * 4,
            'canonical_full_encoder_matches': N, 'exhaustive_4bit_datasets': tested,
            'programs_enumerated_per_dataset': 256, 'ambiguous_datasets': ambiguous,
            'underspecified_example_candidate_count': 16, 'observation_updates': UPDATES}


def benchmark(codec, train):
    global UPDATES
    prepared = [(r['action'], codec.encode(r['input']), codec.encode(r['target'])) for r in train]
    result = {}
    for raw_input in (False, True):
        times = {'packed': [], 'scalar': []}
        for batch in range(5):
            for which in (('packed', 'scalar') if batch % 2 == 0 else ('scalar', 'packed')):
                cls = VersionSpace if which == 'packed' else ScalarSpace
                began = time.perf_counter()
                checksum = 0
                for _ in range(20):
                    states = {f'r{r}': cls(codec.width) for r in range(9)}
                    if raw_input:
                        for row in train:
                            states[row['action']].observe(codec.encode(row['input']), codec.encode(row['target']))
                    else:
                        for action, x, y in prepared:
                            states[action].observe(x, y)
                    for state in states.values():
                        m = state.masks if which == 'packed' else state.masks()
                        checksum ^= sum(m)
                times[which].append(time.perf_counter() - began)
                UPDATES += 20 * len(train)
                budget()
        medians = {k: statistics.median(v) for k, v in times.items()}
        result['with_input_encoding' if raw_input else 'preencoded'] = {
            'seconds': times, 'median_seconds': medians,
            'scalar_over_packed_speedup': medians['scalar'] / medians['packed'],
            'observations_per_timing': 20 * len(train),
            'includes': 'state allocation and candidate-mask extraction; optionally input encoding; no inference or disk IO'}
    return result


def main():
    global UPDATES
    assert not (HERE / 'RESULT.json').exists() and not (HERE / 'MODEL_LOCK.json').exists()
    protected = [ROOT / 'GLIM_DEFAULT_GOAL.md', ROOT / 'glim_encoder.py',
                 ROOT / '_glim_mode_competition_check_20260909/RESULT.json',
                 ROOT / '_glim_selection_check_20260908/RESULT.json']
    hashes = {str(p): sha(p) for p in protected}
    save('RUN_STARTED.json', {'seed': SEED, 'protected_sha256': hashes,
                              'code_sha256': {p.name: sha(p) for p in (Path(__file__), HERE / 'bit_rules.py', HERE / 'CONTRACT.md')}})
    began = time.perf_counter()
    codecs = {name: Codec(name) for name in ARMS}
    codec_setup_seconds = time.perf_counter() - began
    save('SELF_CHECK.json', self_check(codecs))
    budget()
    train, cal = records('train'), records('cal')
    write_records('TRAIN.jsonl', train)
    write_records('CAL.jsonl', cal)
    locked = {}
    start_fit = time.perf_counter()
    for name, codec in codecs.items():
        states = {f'r{r}': VersionSpace(codec.width) for r in range(9)}
        scalars = {f'r{r}': ScalarSpace(codec.width) for r in range(9)}
        for row in train:
            x, y = codec.encode(row['input']), codec.encode(row['target'])
            states[row['action']].observe(x, y)
            scalars[row['action']].observe(x, y)
            UPDATES += 2
        locked[name] = {}
        for action, state in states.items():
            assert state.masks == scalars[action].masks()
            program = state.compile()
            rows = [r for r in cal if r['action'] == action]
            correct = sum(predict(codec, program, r['input']) == r['target'] for r in rows)
            identity_correct = sum(r['input'] == r['target'] for r in rows)
            locked[name][action] = {'width': codec.width, 'masks': state.masks,
                                    'syntactic_candidates': state.candidate_count(),
                                    'program': asdict(program) if program else None,
                                    'alpha': (correct + 1) / (len(rows) + 2),
                                    'identity_alpha': (identity_correct + 1) / (len(rows) + 2),
                                    'calibration_correct': correct, 'calibration_count': len(rows)}
    fit_cal_seconds = time.perf_counter() - start_fit
    save('MODEL_LOCK.json', {'models': locked, 'train_sha256': sha(HERE / 'TRAIN.jsonl'),
                             'cal_sha256': sha(HERE / 'CAL.jsonl'),
                             'evaluation_generated': False,
                             'codec_seed': SEED + 3})
    lock_hash = sha(HERE / 'MODEL_LOCK.json')
    evaluation = records('eval')  # First materialization of evaluation pairs occurs after lock.
    write_records('EVAL.jsonl', evaluation)
    input_sets = {s: {f'r{r}': {x['input'] for x in rows if x['action'] == f'r{r}'} for r in range(9)}
                  for s, rows in (('train', train), ('cal', cal), ('eval', evaluation))}
    assert all(not (input_sets[a][r] & input_sets[b][r])
               for a, b in (('train', 'cal'), ('train', 'eval'), ('cal', 'eval')) for r in input_sets[a])
    results, predictions = {}, []
    eval_started = time.perf_counter()
    for name, codec in codecs.items():
        results[name] = {}
        for action, model in locked[name].items():
            program = Program(**model['program']) if model['program'] else None
            scalar = ScalarSpace(codec.width)
            scalar.allowed = [{op for op, m in enumerate(model['masks']) if (m >> b) & 1} for b in range(codec.width)]
            rows = [r for r in evaluation if r['action'] == action]
            correct = legal = 0
            loss = identity_loss = 0.0
            for row in rows:
                prediction = predict(codec, program, row['input'])
                ref = scalar.apply(codec.encode(row['input']))
                assert prediction == (None if ref is None else codec.decode(ref))
                correct += prediction == row['target']
                legal += prediction is not None
                p = probability(prediction, row['target'], model['alpha'])
                loss -= math.log2(p)
                identity_loss -= math.log2(probability(row['input'], row['target'], model['identity_alpha']))
                predictions.append({'arm': name, **row, 'prediction': prediction, 'target_probability': p})
            results[name][action] = {'generator_label_for_reporting': NAMES[int(action[1:])],
                                     'correct': correct, 'count': len(rows), 'legal_predictions': legal,
                                     'accuracy': correct / len(rows), 'conditional_bits_per_output': loss / len(rows),
                                     'identity_conditional_bits_per_output': identity_loss / len(rows),
                                     'exact_lookup_unseen_conditional_bits_per_output': math.log2(N),
                                     'consistent_program_exists': program is not None}
    eval_seconds = time.perf_counter() - eval_started
    write_records('PREDICTIONS.jsonl', predictions)
    bench = benchmark(codecs['canonical58'], train)
    for name, codec in codecs.items():
        with (HERE / (name + '_CODEC.bin')).open('xb') as f:
            f.write(codec.payload())
    payloads = {}
    for name, models in locked.items():
        counts = {'candidate_masks_bytes': 9 * 4 * 8,
                  'compiled_program_words_bytes': sum(3 * 8 for m in models.values() if m['program']),
                  'confidence_scalars_bytes': 9 * 8,
                  'codec_tables_bytes': len(codecs[name].payload())}
        payloads[name] = {**counts, 'sum_packed_payload_bytes': sum(counts.values()),
                          'boundary': 'payload estimate; excludes action labels, object headers and executable code; actual saved JSON and process peak reported separately'}
    assert all(sha(path) == expected for path, expected in hashes.items())
    assert sha(HERE / 'MODEL_LOCK.json') == lock_hash
    budget()
    result = {
        'status': 'COMPLETED_LIMITED_BIT_RULE_INDUCTION_DIAGNOSTIC',
        'exact_checks': 'PASS',
        'mechanical_positive_gate': {name: all(results[name][f'r{i}']['accuracy'] >= .98 for i in range(7))
                                     for name in ('canonical58', 'jamo15')},
        'kernel_speed_gate': bench['preencoded']['scalar_over_packed_speedup'] >= 2,
        'results': results, 'benchmark': bench, 'packed_payloads': payloads,
        'model_lock_sha256': lock_hash, 'scope': 'provided relation/action ID; synthetic unary per-bit program language; not raw-language discovery or a full LM',
        'input_counts': {'train_pairs': len(train), 'cal_pairs': len(cal), 'eval_pairs': len(evaluation),
                         'distinct_inputs_per_action_between_splits': True},
        'resources': {'codec_setup_seconds': codec_setup_seconds, 'fit_and_scalar_check_and_calibration_seconds': fit_cal_seconds,
                      'eval_with_scalar_check_seconds': eval_seconds, 'main_elapsed_seconds_before_final_json': time.perf_counter() - START,
                      'peak_working_set_bytes': peak_bytes(), 'observation_updates': UPDATES,
                      'files_bytes_before_result': sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())},
        'training_scope': 'synthetic pair-to-program induction and calibration only',
        'natural_training_runs': 0, 'gpu_runs': 0, 'transformer_comparisons': 0,
        'protected_files_unchanged': True,
        'claim_limits': ['The positive task family is deliberately aligned to jamo copying/replacement.',
                         '4^width counts independent syntactic bit programs, not all possible algorithms or semantic functions on legal Hangul.',
                         'Packed versus scalar compares the same algorithm in Python, not optimized C/AVX or a Transformer.',
                         'No unique canonical58 advantage or natural-language performance is established.']}
    save('RESULT.json', result)
    save('RUN_FINISHED.json', {'elapsed_seconds': time.perf_counter() - START, 'peak_working_set_bytes': peak_bytes(),
                               'all_current_file_bytes_before_this_file': sum(p.stat().st_size for p in HERE.iterdir() if p.is_file()),
                               'result_sha256': sha(HERE / 'RESULT.json'), 'status': 'COMPLETE_MAIN_RUN'})
    print(json.dumps({'status': result['status'], 'positive_gates': result['mechanical_positive_gate'],
                      'speed': {k: v['scalar_over_packed_speedup'] for k, v in bench.items()},
                      'accuracy': {name: {r: round(v['accuracy'], 5) for r, v in rows.items()} for name, rows in results.items()},
                      'elapsed_seconds': time.perf_counter() - START, 'peak_bytes': peak_bytes()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
