"""One-event common-frequency reads; fixed five-arm component diagnostic."""
import importlib.util
import json
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT / '_glim_factored_counts_20260921'
spec = importlib.util.spec_from_file_location('factored_parent', PREVIOUS / 'run.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
read, sha, deep = p.read, p.sha, p.deep


def dump(name, value):
    with (HERE / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


class DirectScalar(p.Direct):
    def query_all(self, f, y):
        return [self.query(j, 2*f[a]+f[b], y) for j, (a, b) in enumerate(self.pairs)]


class FactoredScalar(p.Factored):
    def query_all(self, f, y):
        return [self.query(j, 2*f[a]+f[b], y) for j, (a, b) in enumerate(self.pairs)]


class DirectBatch(p.Direct):
    def query_all(self, f, y):
        rows, ns = self.rows, self.ns
        out = []
        for j, (a, b) in enumerate(self.pairs):
            g = 2*f[a]+f[b]
            out.append((rows[j][g].get(y, 0), ns[j][g]))
        return out


class FactoredBatchUnshared(p.Factored):
    def query_all(self, f, y):
        N, n, M, mn, J, jn = self.N, self.n, self.M, self.mn, self.J, self.jn
        out = []
        for j, (a, b) in enumerate(self.pairs):
            g = 2*f[a]+f[b]
            c, total = J[j].get(y, 0), jn[j]
            if g == 3:
                out.append((c, total))
            elif g == 2:
                out.append((M[a].get(y, 0)-c, mn[a]-total))
            elif g == 1:
                out.append((M[b].get(y, 0)-c, mn[b]-total))
            else:
                out.append((N.get(y, 0)-M[a].get(y, 0)-M[b].get(y, 0)+c,
                            n-mn[a]-mn[b]+total))
        return out


class FactoredBatchShared(p.Factored):
    def query_all(self, f, y):
        # These values exist only until this query returns; never persist over update().
        nc, n = self.N.get(y, 0), self.n
        mc, mn = [r.get(y, 0) for r in self.M], self.mn
        J, jn = self.J, self.jn
        out = []
        for j, (a, b) in enumerate(self.pairs):
            g = 2*f[a]+f[b]
            c, total = J[j].get(y, 0), jn[j]
            if g == 3:
                out.append((c, total))
            elif g == 2:
                out.append((mc[a]-c, mn[a]-total))
            elif g == 1:
                out.append((mc[b]-c, mn[b]-total))
            else:
                out.append((nc-mc[a]-mc[b]+c, n-mn[a]-mn[b]+total))
        return out


CLASSES = dict(DIRECT_SCALAR=DirectScalar, FACTORED_SCALAR=FactoredScalar,
               DIRECT_BATCH=DirectBatch, FACTORED_BATCH_UNSHARED=FactoredBatchUnshared,
               FACTORED_BATCH_SHARED=FactoredBatchShared)
REPS = ('TRUE', 'TOKEN')


def replay(be, data):
    checksum = 0
    for f, y in data:
        values = be.query_all(f, y)
        for count, total in values:
            checksum += count + total
        be.update(f, y)
    return checksum


class GetCounter(dict):
    calls = 0

    def get(self, key, default=None):
        GetCounter.calls += 1
        return super().get(key, default)


def measured_gets(be, data):
    be.N = GetCounter(be.N)
    if isinstance(be, p.Direct):
        be.rows = [[GetCounter(r) for r in rows] for rows in be.rows]
    else:
        be.M = [GetCounter(r) for r in be.M]
        be.J = [GetCounter(r) for r in be.J]
    GetCounter.calls = 0
    for f, y in data:
        be.query_all(f, y)
    return GetCounter.calls


def lock_files():
    files = [ROOT/'GLIM_DEFAULT_GOAL.md', ROOT/'glim_encoder.py',
             Path('C:/Users/kenlu/.codex/skills/glim-experiment/SKILL.md')]
    files += [p.PARENT/n for n in ('FIT.jsonl', 'TEST.jsonl', 'WARM_STATE.json',
                                 'FINAL_STATE.json', 'MODEL_LOCK.json', 'run.py')]
    files += [p.PREV/n for n in ('run.py', 'FROZEN_REFERENCE.json')]
    files += [PREVIOUS/n for n in ('run.py', 'CONTRACT.md', 'RESULT.json', 'INDEPENDENT_AUDIT.json',
                                 'WARM_DIRECT.json', 'WARM_FACTORED.json',
                                 'FINAL_DIRECT.json', 'FINAL_FACTORED.json')]
    dump('LOCK.json', dict(protected={str(f): sha(f) for f in files},
                          code={n: sha(HERE/n) for n in ('CONTRACT.md', 'run.py', 'audit.py', 'watch.py')}))


def verify_hashes():
    locked = read(HERE/'LOCK.json')
    assert all(sha(f) == h for f, h in locked['protected'].items())
    assert all(sha(HERE/n) == h for n, h in locked['code'].items())


def main():
    lock_files()
    started = time.perf_counter()
    lock = read(p.PARENT/'MODEL_LOCK.json')
    warm, test, rawtest = p.inputs(lock)
    snapshots = {n: read(p.PARENT/f'{n}_STATE.json') for n in ('WARM', 'FINAL')}
    common_load = time.perf_counter()-started
    assert (len(warm), len(test), len(rawtest)) == (13184, 6838, 16573)
    raw = warm+test
    features = {rep: p.Features(lock, rep) for rep in REPS}
    data = features['TRUE'].encode(raw)
    assert data == features['TOKEN'].encode(raw)
    fs = features['TRUE']
    backends = {k: cls(fs.pairs, len(fs.keys)) for k, cls in CLASSES.items()}
    prequential = 0
    state_checks = 0
    evidence = {}
    for stage, part in (('WARM', data[:len(warm)]), ('FINAL', data[len(warm):])):
        for f, y in part:
            reference = backends['DIRECT_SCALAR'].query_all(f, y)
            for k, be in backends.items():
                if k != 'DIRECT_SCALAR':
                    assert be.query_all(f, y) == reference
                    prequential += len(reference)
                be.update(f, y)
        evidence[stage] = {}
        for k, be in backends.items():
            state_checks += p.statecheck(be, snapshots[stage])
            family = 'DIRECT' if isinstance(be, p.Direct) else 'FACTORED'
            saved = read(PREVIOUS/f'{stage}_{family}.json')
            # JSON normalizes integer keys for comparison with preserved prior artifacts.
            assert json.loads(json.dumps(be.serialize())) == saved
            evidence[stage][k] = dict(backend_bytes=deep(be),
                backend_codec_bytes={r: deep((be, features[r])) for r in REPS},
                backend_codec_raw_feature_bytes={r: deep((be, features[r], raw, data)) for r in REPS},
                cells=sum(map(len, be.rows_all())))
    print('correctness and historical states PASS', flush=True)
    # Count actual dict.get calls in a separate, non-timed empty-state pass.
    gets = {k: measured_gets(cls(fs.pairs, len(fs.keys)), data) for k, cls in CLASSES.items()}
    branches = [sum(2*f[a]+f[b] == g for f, _ in data for a, b in fs.pairs) for g in range(4)]
    expected_gets = dict(DIRECT_SCALAR=64*len(data), DIRECT_BATCH=64*len(data),
        FACTORED_SCALAR=64*len(data)+3*branches[0]+branches[1]+branches[2],
        FACTORED_BATCH_UNSHARED=64*len(data)+3*branches[0]+branches[1]+branches[2],
        FACTORED_BATCH_SHARED=(1+len(fs.keys)+len(fs.pairs))*len(data))
    assert gets == expected_gets
    timing = {f'{r}/{k}': [] for r in REPS for k in CLASSES}
    rng = random.Random(20260921)
    checksums = set()
    for roundno in range(6):
        order = list(timing)
        rng.shuffle(order)
        for method in order:
            rep, kind = method.split('/')
            t0 = time.perf_counter()
            feature = p.Features(lock, rep)
            t1 = time.perf_counter()
            prepared = feature.encode(raw)
            t2 = time.perf_counter()
            be = CLASSES[kind](feature.pairs, len(feature.keys))
            checksum = replay(be, prepared)
            t3 = time.perf_counter()
            assert be.N == backends[kind].N
            checksums.add(checksum)
            if roundno:
                timing[method].append(dict(round=roundno, codec=t1-t0, encode=t2-t1,
                    read_write=t3-t2, total_read_write=t3-t0))
            del be, prepared, feature
        print('timing round', roundno, flush=True)
    assert len(checksums) == 1
    # Frozen single-route read retains the same scalar query; bank sharing is irrelevant here.
    reference = read(p.PREV/'FROZEN_REFERENCE.json')
    frozen = {}
    st = p.reader.State(snapshots['WARM'])
    frozen_be = {}
    for kind in ('DIRECT_BATCH', 'FACTORED_BATCH_SHARED'):
        be = CLASSES[kind](fs.pairs, len(fs.keys))
        for f, y in data[:len(warm)]:
            be.update(f, y)
        frozen_be[kind] = be
    full_jobs = {}
    for rep in REPS:
        router = p.reader.Router(lock, rep+'_DIRECT')
        encoded = router.encode(rawtest)
        for kind, be in frozen_be.items():
            method = f'{rep}/{kind}'
            probs = p.full_read(st, be, router, encoded, True)
            error = max(abs(a-b) for a, b in zip(reference, probs))
            assert error == 0
            frozen[method] = dict(max_probability_error=error, events=len(probs), seconds=[])
            full_jobs[method] = (be, router, encoded)
    for roundno in range(6):
        order = list(full_jobs)
        rng.shuffle(order)
        for method in order:
            be, router, encoded = full_jobs[method]
            t = time.perf_counter()
            value = p.full_read(st, be, router, encoded)
            elapsed = time.perf_counter()-t
            assert abs(value-sum(reference)) < 1e-9
            if roundno:
                frozen[method]['seconds'].append(elapsed)
    for v in frozen.values():
        v['median_seconds'] = statistics.median(v['seconds'])
    metrics = ('codec', 'encode', 'read_write', 'total_read_write')
    medians = {m: {k: statistics.median(v[k] for v in rows) for k in metrics} for m, rows in timing.items()}
    ranges = {m: {k: [min(v[k] for v in rows), max(v[k] for v in rows)] for k in metrics} for m, rows in timing.items()}
    signals = {}
    for rep in REPS:
        s, u, d = (f'{rep}/{k}' for k in ('FACTORED_BATCH_SHARED', 'FACTORED_BATCH_UNSHARED', 'DIRECT_BATCH'))
        share = 1-medians[s]['total_read_write']/medians[u]['total_read_write']
        direct = 1-medians[s]['total_read_write']/medians[d]['total_read_write']
        memory = 1-evidence['FINAL']['FACTORED_BATCH_SHARED']['backend_codec_bytes'][rep]/evidence['FINAL']['DIRECT_BATCH']['backend_codec_bytes'][rep]
        frozen_slowdown = frozen[s]['median_seconds']/frozen[d]['median_seconds']-1
        signals[rep] = dict(shared_read_signal=share >= .1, sharing_total_time_reduction=share,
            direct_total_time_reduction=direct, backend_codec_memory_reduction=memory,
            frozen_read_slowdown=frozen_slowdown,
            adoption=share >= .1 and direct >= .1 and memory >= .1 and frozen_slowdown <= .1)
    shared = backends['FACTORED_BATCH_SHARED']
    example_y = data[-1][1]
    marginal_values = [r.get(example_y, 0) for r in shared.M]
    scratch = dict(shared_marginal_list_shallow_bytes=__import__('sys').getsizeof(marginal_values),
        shared_marginal_list_deep_bytes=deep(marginal_values),
        note='Per-query 75-element temporary list; scalar integers and common 64-tuple result also exist. No persistent cache.')
    result = dict(verdict='SHARED_READ_SIGNAL' if all(v['shared_read_signal'] for v in signals.values()) else 'NO_SHARED_READ_GAIN_AT_GATE',
        signals=signals, medians_seconds=medians, ranges_seconds=ranges, frozen_probability_read=frozen,
        memory=evidence, query_dictionary_gets=gets, branch_counts=branches, scratch=scratch,
        input_sizes=dict(raw_bytes=deep(raw), feature_bytes=deep(data), common_load_seconds=common_load),
        prequential_candidate_checks=prequential, snapshot_count_checks=state_checks,
        hh_events=len(data), full_probability_events=len(reference), feature_equivalence=True,
        note='Five fixed counter-reader implementations on historical replay; excludes score/credit cost, no new BPC or GLIM-only advantage.')
    verify_hashes()
    dump('TIMINGS.json', timing)
    dump('RESULT.json', result)
    print(json.dumps(dict(verdict=result['verdict'], signals=signals, gets=gets, medians=medians), ensure_ascii=False))


if __name__ == '__main__':
    main()
