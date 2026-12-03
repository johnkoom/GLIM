"""Bounded learned pair-condition diagnostic; no natural corpus or GPU."""
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from glim_encoder import encode_syllable

SCALES = (64, 256, 1024, 4096)
SEEDS = (97101, 97102, 97103)
PROTECTED = [ROOT/'glim_encoder.py', ROOT/'GLIM_DEFAULT_GOAL.md',
             ROOT/'_glim_natural_soft_rules_20260909/RESULT.json',
             ROOT/'_glim_joint_mass_bits_20260909/RESULT.json']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name, value):
    with (HERE/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def codebook():
    codes = np.array([int(encode_syllable(chr(0xAC00+i)), 2)
                      for i in range(11172)], dtype=np.uint64)
    columns, seen, bits = [], set(), []
    for b in range(58):
        c = ((codes >> b) & 1).astype(np.int64)
        sig = c.astype(np.uint8).tobytes()
        if c.min() == c.max() or sig in seen:
            continue
        seen.add(sig)
        bits.append(b)
        columns.append(c)
    return codes, bits, np.stack(columns, axis=1)


def episodes(rng, n, pools, seen, signal):
    rows = []
    while len(rows) < n:
        cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
        rng.shuffle(cells)
        for a, b in cells:
            while True:
                x, z = rng.choice(pools[a]), rng.choice(pools[b])
                if (x, z) not in seen:
                    seen.add((x, z))
                    break
            y = ((a ^ b) ^ int(rng.random() < .1)) if signal else rng.randrange(2)
            rows.append([x, z, y])
    return rows


def as_inputs(rows, codes, bits, lookup, table=False):
    a = np.asarray(rows, dtype=np.int64)
    if table:
        u, v = lookup[a[:, 0]], lookup[a[:, 1]]
    else:
        shift = np.asarray(bits, dtype=np.uint64)
        u = ((codes[a[:, 0], None] >> shift) & 1).astype(np.int64)
        v = ((codes[a[:, 1], None] >> shift) & 1).astype(np.int64)
    return u, v, a[:, 2]


def from_moments(n, ones, su, sv, both, yu, yv, yboth):
    k = len(su)
    out = np.zeros((k, k, 4, 2), dtype=np.int64)
    totals = [n-su[:, None]-sv[None, :]+both,
              sv[None, :]-both, su[:, None]-both, both]
    ys = [ones-yu[:, None]-yv[None, :]+yboth,
          yv[None, :]-yboth, yu[:, None]-yboth, yboth]
    for cell in range(4):
        out[:, :, cell, 1] = ys[cell]
        out[:, :, cell, 0] = totals[cell]-ys[cell]
    return out


def numpy_counts(u, v, y):
    return from_moments(len(y), int(y.sum()), u.sum(0), v.sum(0), u.T@v,
                        u.T@y, v.T@y, u.T@(v*y[:, None]))


def bitset_counts(u, v, y):
    def packed(a):
        return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little').tobytes(), 'little')
    us = [packed(c) for c in u.T]
    vs = [packed(c) for c in v.T]
    yy = packed(y)
    k = len(us)
    su = np.array([a.bit_count() for a in us], dtype=np.int64)
    sv = np.array([a.bit_count() for a in vs], dtype=np.int64)
    yu = np.array([(a & yy).bit_count() for a in us], dtype=np.int64)
    yv = np.array([(a & yy).bit_count() for a in vs], dtype=np.int64)
    both = np.empty((k, k), dtype=np.int64)
    yboth = np.empty_like(both)
    for i, a in enumerate(us):
        for j, b in enumerate(vs):
            mask = a & b
            both[i, j] = mask.bit_count()
            yboth[i, j] = (mask & yy).bit_count()
    return from_moments(len(y), int(y.sum()), su, sv, both, yu, yv, yboth)


def scalar_counts(u, v, y):
    ul, vl, yl = u.T.tolist(), v.T.tolist(), y.tolist()
    k = u.shape[1]
    result = np.zeros((k, k, 4, 2), dtype=np.int64)
    for i in range(k):
        for j in range(k):
            c = [[0, 0] for _ in range(4)]
            for a, b, target in zip(ul[i], vl[j], yl):
                c[2*a+b][target] += 1
            result[i, j] = c
    return result


def single_counts(u, v, y):
    cols = np.concatenate((u, v), axis=1)
    sums = cols.sum(0)
    positive = cols.T@y
    counts = np.zeros((cols.shape[1], 2, 2), dtype=np.int64)
    counts[:, 1, 1] = positive
    counts[:, 1, 0] = sums-positive
    counts[:, 0, 1] = y.sum()-positive
    counts[:, 0, 0] = len(y)-sums-y.sum()+positive
    return counts


def fit(counts):
    probs = (counts+.5)/(counts.sum(-1, keepdims=True)+1)
    score = -(counts*np.log2(probs)).sum(axis=(-1, -2))
    idx = int(np.argmin(score))
    dimensions = counts.shape[:-2]
    chosen = tuple(int(x) for x in np.unravel_index(idx, dimensions))
    return dict(indices=list(chosen), counts=counts[chosen].tolist(),
                probabilities=probs[chosen].tolist(), train_bits=float(score[chosen]))


def predicted(model, kind, u, v):
    if kind == 'base':
        return np.broadcast_to(np.asarray(model['probabilities']), (len(u), 2))
    if kind == 'single':
        i = model['indices'][0]
        states = u[:, i] if i < u.shape[1] else v[:, i-u.shape[1]]
    else:
        i, j = model['indices']
        states = 2*u[:, i]+v[:, j]
    return np.asarray(model['probabilities'])[states]


def score(model, kind, u, v, y):
    p = predicted(model, kind, u, v)
    return float(-np.log2(p[np.arange(len(y)), y]).sum())


def benchmark(rows, codes, bits, lookup):
    records = {'bitset': [], 'numpy': [], 'scalar': []}
    funcs = dict(bitset=bitset_counts, numpy=numpy_counts, scalar=scalar_counts)
    for rep in range(3):
        names = list(funcs)
        names = names[rep:]+names[:rep]
        for name in names:
            start = time.perf_counter()
            u, v, y = as_inputs(rows, codes, bits, lookup)
            prepare = time.perf_counter()-start
            c = funcs[name](u, v, y)
            count = time.perf_counter()-start-prepare
            model = fit(c)
            total = time.perf_counter()-start
            records[name].append(dict(prepare=prepare, count=count,
                                     score=total-prepare-count, total=total,
                                     winner=model['indices']))
    return {name: dict(rounds=rr, median={key: statistics.median(r[key] for r in rr)
                         for key in ('prepare', 'count', 'score', 'total')})
            for name, rr in records.items()}


def main():
    assert not (HERE/'START.json').exists(), 'Do not overwrite this run.'
    protected = {str(p): sha(p) for p in PROTECTED}
    start = time.perf_counter()
    write('START.json', dict(protected=protected, contract_sha256=sha(HERE/'CONTRACT.md'),
                            run_sha256=sha(HERE/'run.py'), seeds=SEEDS, scales=SCALES))
    codes, bits, lookup = codebook()
    hidden = min(range(len(bits)), key=lambda i: (abs(int(lookup[:, i].sum())*2-11172), bits[i]))
    pools = [np.flatnonzero(lookup[:, hidden] == value).tolist() for value in (0, 1)]
    preparation = time.perf_counter()-start
    datasets, pending, models = {}, {}, {}
    checks = dict(candidate_count_mismatches=0, lookup_mismatches=0, shard_mismatches=0)
    benchmarks = {}
    count_cells = 0
    for condition in ('SIGNAL', 'NULL'):
        for seed in SEEDS:
            key = f'{condition}_{seed}'
            rng, seen = random.Random(seed+(0 if condition == 'SIGNAL' else 100000)), set()
            train = episodes(rng, 4096, pools, seen, condition == 'SIGNAL')
            cal = episodes(rng, 1024, pools, seen, condition == 'SIGNAL')
            datasets[key] = dict(train=train, cal=cal)
            pending[key] = (rng, seen, condition)
            cu, cv, cy = as_inputs(cal, codes, bits, lookup)
            for n in SCALES:
                u, v, y = as_inputs(train[:n], codes, bits, lookup)
                t0 = time.perf_counter()
                count = bitset_counts(u, v, y)
                pair = fit(count)
                train_seconds = time.perf_counter()-t0
                independent = numpy_counts(u, v, y)
                scalar = scalar_counts(u, v, y)
                checks['candidate_count_mismatches'] += int(np.count_nonzero(count != independent))
                checks['candidate_count_mismatches'] += int(np.count_nonzero(count != scalar))
                count_cells += count.size*2
                assert np.array_equal(count, independent) and np.array_equal(count, scalar)
                lu, lv, ly = as_inputs(train[:n], codes, bits, lookup, table=True)
                checks['lookup_mismatches'] += int(np.count_nonzero(u != lu)+np.count_nonzero(v != lv))
                assert np.array_equal(u, lu) and np.array_equal(v, lv)
                assert fit(numpy_counts(lu, lv, ly)) == pair
                midpoint = n//2
                merged = bitset_counts(u[:midpoint], v[:midpoint], y[:midpoint])+bitset_counts(u[midpoint:], v[midpoint:], y[midpoint:])
                checks['shard_mismatches'] += int(np.count_nonzero(merged != count))
                assert np.array_equal(merged, count)
                single = fit(single_counts(u, v, y))
                bc = np.bincount(y, minlength=2)
                base = dict(counts=bc.tolist(), probabilities=((bc+.5)/(n+1)).tolist())
                choices, losses = {}, {}
                for kind, model in [('base', base), ('single', single), ('pair', pair)]:
                    losses[kind] = score(model, kind, cu, cv, cy)
                    if kind != 'base':
                        choices[kind] = kind if losses[kind] < losses['base'] else 'base'
                models[f'{key}_{n}'] = dict(base=base, single=single, pair=pair,
                                            selected=choices, cal_bits=losses,
                                            bitset_fit_seconds=train_seconds)
                if key == 'SIGNAL_97101' and n in (64, 4096):
                    benchmarks[str(n)] = benchmark(train[:n], codes, bits, lookup)
            print(key, 'trained and selected', flush=True)
    write('TRAIN_CAL.json', datasets)
    lock = dict(bits=bits, model=models, checks=checks, count_cells_checked=count_cells,
                legal_codebook_sha256=hashlib.sha256(codes.tobytes()).hexdigest(),
                same_feature_lookup_array_bytes=lookup.nbytes,
                codebook_array_bytes=codes.nbytes, preparation_seconds=preparation,
                benchmarks=benchmarks, hidden_generator_bit=bits[hidden],
                hidden_not_passed_to_fit=True)
    write('MODEL_LOCK.json', lock)
    lock_hash = sha(HERE/'MODEL_LOCK.json')
    lock = json.loads((HERE/'MODEL_LOCK.json').read_text(encoding='utf8'))
    testdata, rows, positive, null = {}, [], [], []
    for key, (rng, seen, condition) in pending.items():
        test = episodes(rng, 2048, pools, seen, condition == 'SIGNAL')
        testdata[key] = test
        u, v, y = as_inputs(test, codes, bits, lookup)
        assert len(seen) == 7168
        for n in SCALES:
            model = lock['model'][f'{key}_{n}']
            raw = {kind: score(model[kind], kind, u, v, y)/len(y)
                   for kind in ('base', 'single', 'pair')}
            selected = {kind: raw[model['selected'][kind]] for kind in ('single', 'pair')}
            for kind in ('base', 'single', 'pair'):
                p = predicted(model[kind], kind, u, v)
                assert np.all(p > 0) and np.max(np.abs(p.sum(1)-1)) < 1e-12
            row = dict(dataset=key, n=n, raw_target_bits=raw,
                       selected_target_bits=selected, selected=model['selected'],
                       pair_indices=model['pair']['indices'])
            rows.append(row)
            if n == 4096:
                if condition == 'SIGNAL':
                    positive.append(selected['single']-selected['pair'] >= .05)
                else:
                    null.append(selected['pair']-raw['base'] <= .02)
    write('TEST.json', testdata)
    assert sha(HERE/'MODEL_LOCK.json') == lock_hash
    assert {str(p): sha(p) for p in PROTECTED} == protected
    assert all(v == 0 for v in checks.values())
    result = dict(status='COMPLETE_PAIR_CONDITION_SYNTHETIC', rows=rows,
                  checks=checks, positive_gate=all(positive), null_gate=all(null),
                  positive_seed_gates=positive, null_seed_gates=null,
                  count_cells_checked=count_cells, model_lock_sha256=lock_hash,
                  source_sha256=sha(HERE/'run.py'), input_chars_scored='one target per episode only',
                  natural_bpc_measured=False, transformer_compared=False,
                  elapsed_internal_seconds=time.perf_counter()-start)
    write('RESULT.json', result)
    print(json.dumps(dict(checks=checks, positive=positive, null=null,
                          columns=len(bits), elapsed=result['elapsed_internal_seconds'])), flush=True)


if __name__ == '__main__':
    main()
