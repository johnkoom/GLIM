"""Internal correctness only: no natural data, timing or quality claim."""
import json, random, pickle, time
from pathlib import Path
from collections import Counter
from radix import Pool, CountMap

def main():
    started = time.perf_counter()
    results = []
    for width in (1, 7, 22, 60):
        rng = random.Random(20261018 + width)
        pool = Pool(width)
        maps = [CountMap(pool) for _ in range(8)]
        expected = [Counter() for _ in maps]
        checks = 0
        for step in range(1200):
            if time.perf_counter()-started > 50:
                raise TimeoutError('preparation cap')
            index = rng.randrange(len(maps))
            if step % 71 == 0:
                other = (index+1) % len(maps)
                maps[other].close()
                maps[other] = maps[index].clone()
                expected[other] = expected[index].copy()
            else:
                key = rng.randrange(1 << width)
                # Repeated long prefixes exercise compressed-edge splits.
                if width > 7 and step % 2:
                    key = ((1 << (width-5)) | rng.randrange(128)) & ((1 << width)-1)
                amount = 1 + step % 3
                maps[index].increment(key, amount)
                expected[index][key] += amount
            if step % 19 == 0 or step == 1199:
                for m, counter in zip(maps, expected):
                    assert dict(m.items()) == dict(counter), 'complete count map'
                    assert m.total == sum(counter.values()), 'total'
                    queries = range(1 << width) if width <= 7 else list(counter) + [rng.randrange(1 << width) for _ in range(15)]
                    for key in queries:
                        assert m.get(key) == counter[key], 'query'
                        checks += 1
                pool.audit_references([m.root for m in maps])
        restored = pickle.loads(pickle.dumps(maps, protocol=5))
        assert all(m.pool is restored[0].pool for m in restored)
        for m, counter in zip(restored,expected):
            m.increment(0)
            updated = counter.copy(); updated[0] += 1
            assert dict(m.items()) == dict(updated), 'reloaded online increment'
        restored[0].pool.audit_references([m.root for m in restored])
        live = pool.audit_references([m.root for m in maps])
        for m in maps:
            m.close()
        assert pool.audit_references([]) == 0
        results.append({'width':width,'operations':1200,'queries_checked':checks,'live_before_close':live,
                        'created':pool.created,'reused':pool.reused,'reclaimed':pool.reclaimed})
    value = {'status':'PASS_INTERNAL_CORRECTNESS','scope':'synthetic exact count maps only; no LM or efficiency result',
             'wall_seconds':time.perf_counter()-started,'cases':results}
    path = Path(__file__).with_name('PREPARATION_CHECK.json')
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2)
    print(json.dumps(value))

if __name__ == '__main__':
    main()
