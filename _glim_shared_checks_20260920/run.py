"""Frozen single-variable matcher cost diagnostic. Never trains a model."""
import hashlib
import importlib.util
import json
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / '_glim_boundary_alternatives_20260919'
spec = importlib.util.spec_from_file_location('frozen_core', ROOT / '_glim_raw_variable_rules_20260919/run.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
METHODS = ('ORIGINAL', 'DIRECT_BLOCK', 'DIRECT_ATOM', 'SHARED_ATOM', 'SHARED_FIELD')
REPS = ('TRUE', 'SHUFFLE', 'TOKEN')
FILES = ('CAL_VARIABLE.json', 'CAL_FIXED.json', 'TEST_VARIABLE.json', 'TEST_FIXED.json')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(name, value):
    with (HERE/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)

def frozen(x):
    return tuple(frozen(y) for y in x) if isinstance(x, list) else x

def fields(code):
    return code >> 37, (code >> 23) & ((1 << 14)-1), code & ((1 << 23)-1)

def deep_size(value, seen=None):
    if seen is None: seen = set()
    if id(value) in seen: return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(deep_size(k,seen)+deep_size(v,seen) for k,v in value.items())
    elif isinstance(value, (list,tuple)):
        size += sum(deep_size(v,seen) for v in value)
    return size

class Engine:
    def __init__(self, models, rep, method):
        self.rep, self.method = rep, method
        m = models[rep]
        self.codebook = {int(k):v for k,v in m['codebook'].items()} if rep != 'TOKEN' else {}
        self.restore = {}
        if method == 'SHARED_FIELD' and rep != 'TRUE':
            self.restore = {m['codebook'][k]: fields(v) for k,v in models['TRUE']['codebook'].items()}
        self.rules = [dict(prefix=frozen(r['prefix']), suffix=frozen(r['suffix']), target=r['target'])
                      for g in m['roots'] for r in g['rules']]
        self.plans = {}
        if method == 'ORIGINAL':
            return
        for i, rule in enumerate(self.rules):
            p = rule['prefix']
            assert [v for t,v in p if t == 'V'] == [0]
            for n in range(1,7):
                pos, blocks, atoms, predicates, start = 0, [], [], [], None
                for tag,arg in p:
                    if tag == 'V':
                        start = pos
                        pos += n
                    else:
                        blocks.append((pos,arg))
                        for offset,code in enumerate(arg):
                            at = pos+offset
                            atoms.append((at,code))
                            if method == 'SHARED_FIELD' and code >= 0:
                                fv = fields(code) if rep == 'TRUE' else self.restore[code]
                                predicates.extend((at,j,v) for j,v in enumerate(fv))
                            else:
                                predicates.append((at,-1,code))
                        pos += len(arg)
                if method == 'DIRECT_BLOCK': data = blocks
                elif method == 'SHARED_FIELD': data = predicates
                else: data = atoms
                self.plans.setdefault(pos, []).append((i,start,n,tuple(data)))

    def encode(self,text):
        if self.rep == 'TOKEN':
            return tuple(ord(c) if 0xAC00 <= ord(c) <= 0xD7A3 else -(ord(c)+1) for c in text)
        return tuple(self.codebook.get(ord(c),-(ord(c)+1)) for c in text)

    def match_all(self, text, stats=None):
        results = [()] * len(self.rules)
        if self.method == 'ORIGINAL':
            return tuple(tuple(core.match(r['prefix'],text)) for r in self.rules)
        cache, input_fields = {}, {}
        for i,start,n,predicates in self.plans.get(len(text), ()):
            if stats is not None: stats['eligible_rules'] += 1
            ok = True
            for predicate in predicates:
                if stats is not None: stats['requested_checks'] += 1
                shared = self.method.startswith('SHARED')
                if shared and predicate in cache:
                    passed = cache[predicate]
                    if stats is not None: stats['cache_hits'] += 1
                else:
                    if stats is not None: stats['executed_checks'] += 1
                    if self.method == 'DIRECT_BLOCK':
                        pos,value = predicate
                        passed = text[pos:pos+len(value)] == value
                    elif self.method == 'SHARED_FIELD':
                        pos,role,value = predicate
                        if role < 0:
                            passed = text[pos] == value
                        elif text[pos] < 0:
                            passed = False
                        else:
                            if pos not in input_fields:
                                input_fields[pos] = fields(text[pos]) if self.rep == 'TRUE' else self.restore[text[pos]]
                                if stats is not None: stats['field_decodes'] += 1
                            passed = input_fields[pos][role] == value
                    else:
                        pos,value = predicate
                        passed = text[pos] == value
                    if shared: cache[predicate] = passed
                if not passed:
                    ok = False
                    break
            if ok: results[i] = ((text[start:start+n],),)
        return tuple(results)

    def outputs(self, text):
        results = []
        for rule,envs in zip(self.rules,self.match_all(text)):
            cp = Counter()
            for env in envs:
                seq = tuple(c for tag,arg in rule['suffix'] for c in (arg if tag == 'L' else env[arg]))
                cp[seq] += 1/len(envs)
            results.append(dict(cp))
        return results

def run_pass(engine, docs):
    checksum = 0
    for seq in docs:
        for pos in range(len(seq)):
            checksum += sum(len(envs) for envs in engine.match_all(seq[:pos]))
    return checksum

def main():
    start = time.perf_counter()
    protected = [ROOT/'glim_encoder.py', ROOT/'GLIM_DEFAULT_GOAL.md',
                 ROOT/'_glim_raw_variable_rules_20260919/run.py']
    protected += list(PARENT.glob('*.json')) + [PARENT/'run.py',PARENT/'audit.py',PARENT/'CONTRACT.md']
    hashes = {str(p):sha(p) for p in protected}
    lock = dict(protected=hashes, scripts={n:sha(HERE/n) for n in ('run.py','audit.py','CONTRACT.md','watch.py')})
    dump('LOCK.json',lock)
    model = read(PARENT/'MODEL.json')
    assert sha(PARENT/'MODEL.json') == read(PARENT/'MODEL_LOCK.json')['model_sha']
    docs = [d for name in FILES for d in read(PARENT/name)]
    assert len(docs) <= 300 and sum(map(len,docs)) <= 20000
    load_seconds = time.perf_counter()-start
    correctness, counts, sizes = {}, {}, {}
    total_calls = 0
    for rep in REPS:
        base = Engine(model,rep,'ORIGINAL')
        encoded = [base.encode(d) for d in docs]
        engines = {method:Engine(model,rep,method) for method in METHODS}
        assert len(base.rules) <= 16
        counter = {method:Counter() for method in METHODS if method != 'ORIGINAL'}
        positive = 0
        for seq in encoded:
            for pos in range(len(seq)):
                prefix = seq[:pos]
                ref = base.match_all(prefix)
                positive += sum(len(envs) for envs in ref)
                total_calls += len(ref)
                for method,engine in engines.items():
                    if method != 'ORIGINAL':
                        assert engine.match_all(prefix,counter[method]) == ref, (rep,method,pos)
        correctness[rep] = dict(bindings=positive, queries=sum(map(len,docs)),rules=len(base.rules))
        counts[rep] = counter
        sizes[rep] = {method:dict(resident_codec_plan_bytes=deep_size((e.codebook,e.restore,e.rules,e.plans)),
                                 encoded_fixture_bytes=deep_size(encoded),
                                 serialized_codec_plan_bytes=len(json.dumps([e.codebook,e.restore,e.rules,e.plans],separators=(',',':')).encode()))
                      for method,e in engines.items()}
        print(rep, 'correct',correctness[rep],flush=True)
    timings = {rep:{m:[] for m in METHODS} for rep in REPS}
    rng = random.Random(20260920)
    for round_id in range(8):
        order = [(rep,m) for rep in REPS for m in METHODS]
        rng.shuffle(order)
        for rep,method in order:
            t0 = time.perf_counter()
            engine = Engine(model,rep,method)
            t1 = time.perf_counter()
            encoded = [engine.encode(d) for d in docs]
            t2 = time.perf_counter()
            checksum = run_pass(engine,encoded)
            t3 = time.perf_counter()
            assert checksum == correctness[rep]['bindings']
            if round_id:
                timings[rep][method].append(dict(prepare=t1-t0,encode=t2-t1,match=t3-t2,total=t3-t0))
        print('timing round',round_id,flush=True)
    medians = {rep:{m:{k:statistics.median(r[k] for r in runs) for k in ('prepare','encode','match','total')}
                    for m,runs in methods.items()} for rep,methods in timings.items()}
    token = medians['TOKEN']
    generic_best = min(token[m]['total'] for m in ('DIRECT_BLOCK','DIRECT_ATOM'))
    shared_gain = generic_best/token['SHARED_ATOM']['total']
    competitors = [(rep,m) for rep in REPS for m in METHODS if (rep,m) != ('TRUE','SHARED_FIELD')]
    best = min(competitors,key=lambda x:medians[x[0]][x[1]]['total'])
    true_gain = medians[best[0]][best[1]]['total']/medians['TRUE']['SHARED_FIELD']['total']
    memory_pass = sizes['TRUE']['SHARED_FIELD']['resident_codec_plan_bytes'] <= sizes[best[0]][best[1]]['resident_codec_plan_bytes']
    result = dict(verdict='LIMITED_SIGNAL' if true_gain >= 1/0.9 and memory_pass else 'NO_GAIN_IN_SCOPE',
                  generic_sharing_pass=shared_gain>=1/0.9,generic_sharing_speed_ratio=shared_gain,
                  structural_speed_ratio=true_gain,structural_memory_pass=memory_pass,strongest=best,
                  documents=len(docs),characters=sum(map(len,docs)),rule_binding_comparisons=total_calls,
                  correctness=correctness,counts=counts,medians_seconds=medians,sizes=sizes,
                  common_lock_and_json_load_seconds=load_seconds,main_seconds=time.perf_counter()-start,
                  note='Frozen synthetic matcher regression and Python costs; no new learning or generalization evidence.')
    assert all(sha(p)==h for p,h in hashes.items())
    dump('TIMINGS.json',timings)
    dump('RESULT.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__ == '__main__': main()
