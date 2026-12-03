"""Bounded raw-text variable discovery. No role/answer metadata enters fit/calibrate."""
from __future__ import annotations
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import glim_encoder

U = 0x110000 - 0x800 + 1
MAXLEN = 6
EOS = 0x110000


def dump(name, obj):
    p = HERE / name
    with p.open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weights(logs):
    m = max(logs)
    vals = [math.exp(x-m) for x in logs]
    z = sum(vals)
    return [x/z for x in vals]


class Codec:
    def __init__(self, mode):
        self.mode = mode
        true = [int(glim_encoder.encode_syllable(chr(0xAC00+i)), 2) for i in range(11172)]
        assert len(set(true)) == 11172
        if mode == 'TOKEN':
            codes = list(range(0xAC00, 0xD7A4))
        else:
            codes = list(true)
            if mode == 'SHUFFLE':
                random.Random(98704).shuffle(codes)
        self.forward = dict(zip(range(0xAC00, 0xD7A4), codes))
        self.backward = {v:k for k,v in self.forward.items()}

    def encode(self, text):
        return tuple(self.forward.get(ord(c), -(ord(c)+1)) for c in text)

    def decode(self, seq):
        return ''.join(chr(self.backward[c] if c >= 0 else -c-1) for c in seq)


class Base:
    def __init__(self, docs):
        self.zero = Counter()
        self.one = {}
        self.two = {}
        for seq in docs:
            for i, c in enumerate(seq):
                self.zero[c] += 1
                if i:
                    self.one.setdefault(seq[i-1], Counter())[c] += 1
                if i >= 2:
                    self.two.setdefault(tuple(seq[i-2:i]), Counter())[c] += 1
        self.total = sum(self.zero.values())
        self.tot1 = {k:sum(v.values()) for k,v in self.one.items()}
        self.tot2 = {k:sum(v.values()) for k,v in self.two.items()}

    def prob(self, prefix, c):
        p = (self.zero[c] + 1/U) / (self.total + 1)
        if prefix:
            key = prefix[-1]
            p = (self.one.get(key, {}).get(c, 0) + 8*p)/(self.tot1.get(key, 0)+8)
        if len(prefix) >= 2:
            key = tuple(prefix[-2:])
            p = (self.two.get(key, {}).get(c, 0) + 16*p)/(self.tot2.get(key, 0)+16)
        return p


def match(pattern, text):
    """Enumerate ALL bounded bindings, anchored at both ends, using atom equality."""
    answers = []
    def rec(j, pos, env):
        if j == len(pattern):
            if pos == len(text):
                answers.append(env)
                assert len(answers) <= 64, 'BINDING_CAP'
            return
        tag, arg = pattern[j]
        if tag == 'L':
            n = len(arg)
            if tuple(text[pos:pos+n]) == tuple(arg):
                rec(j+1, pos+n, env)
        elif arg < len(env):
            value = env[arg]
            if tuple(text[pos:pos+len(value)]) == value:
                rec(j+1, pos+len(value), env)
        else:
            assert arg == len(env)
            for n in range(1, min(MAXLEN, len(text)-pos)+1):
                rec(j+1, pos+n, env+(tuple(text[pos:pos+n]),))
    rec(0, 0, ())
    return answers


def generalize(a, b):
    pattern, holes = [], {}
    for tag, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == 'equal':
            pattern.append(('L', tuple(a[i:j])))
        else:
            if not (1 <= j-i <= MAXLEN and 1 <= l-k <= MAXLEN):
                return None
            key = (tuple(a[i:j]), tuple(b[k:l]))
            if key not in holes:
                holes[key] = len(holes)
            pattern.append(('V', holes[key]))
    if not 1 <= len(holes) <= 4:
        return None
    if sum(len(v) for t,v in pattern if t == 'L') < 8:
        return None
    vs = [v for t,v in pattern if t == 'V']
    if len(vs) == len(set(vs)):
        return None
    return tuple(pattern)


def fit(docs):
    found = {}
    for i in range(len(docs)):
        for j in range(i+1, len(docs)):
            p = generalize(docs[i], docs[j])
            if p is not None and p not in found:
                found[p] = len(found)
    supported = []
    for p, first in found.items():
        ids = [i for i, d in enumerate(docs) if match(p, d)]
        if len(ids) >= 3:
            supported.append((p, ids, first))
    supported.sort(key=lambda r: (-len(r[1]), r[2]))
    selected = supported[:48]
    rules, seen = [], set()
    for p, ids, first in selected:
        previous = set()
        for j, (tag, v) in enumerate(p):
            if tag != 'V':
                continue
            if v in previous and all(t == 'L' or x in previous for t,x in p[j:]):
                key = (p[:j], p[j:])
                if key not in seen:
                    seen.add(key)
                    rules.append(dict(prefix=p[:j], suffix=p[j:], target=v,
                                      support=ids, logs=[0.,0.,0.]))
            previous.add(v)
    assert len(rules) <= 192
    return rules, dict(pairs=len(docs)*(len(docs)-1)//2,
                       unique_candidates=len(found), supported=len(supported),
                       selected_patterns=len(selected), rules=len(rules))


def outcomes(rule, prefix):
    envs = match(rule['prefix'], prefix)
    copy, pool = Counter(), Counter()
    for env in envs:
        def expand(override):
            out = []
            for tag, x in rule['suffix']:
                out.extend(x if tag == 'L' else (env[override] if x == rule['target'] else env[x]))
            return tuple(out)
        copy[expand(rule['target'])] += 1/len(envs)
        for v in range(len(env)):
            pool[expand(v)] += 1/(len(envs)*len(env))
    return dict(copy), dict(pool), envs


def first_prob(dist, c):
    return sum(w for seq,w in dist.items() if seq[0] == c)


def calibrate(rules, docs, base):
    events = []
    for d, seq in enumerate(docs):
        for pos, c in enumerate(seq):
            prefix = seq[:pos]
            b = base.prob(prefix, c)
            for r, rule in enumerate(rules):
                cp, pl, envs = outcomes(rule, prefix)
                if not envs:
                    continue
                ps = [.95*first_prob(cp,c)+.05*b, .95*first_prob(pl,c)+.05*b, b]
                rule['logs'] = [x+math.log(p) for x,p in zip(rule['logs'],ps)]
                events.append([d,pos,r,ps])
    return events


def evaluate(rules, prefix, c, base):
    active, copy_words, pool_words = [], Counter(), Counter()
    b = base.prob(prefix, c)
    rule_ps, pool_ps = [], []
    for r, rule in enumerate(rules):
        cp, pl, envs = outcomes(rule, prefix)
        if not envs:
            continue
        ws = weights(rule['logs'])
        ps = [.95*first_prob(cp,c)+.05*b, .95*first_prob(pl,c)+.05*b, b]
        rule_ps.append(sum(w*p for w,p in zip(ws,ps)))
        pool_ps.append(ps[1])
        for seq,p in cp.items():
            copy_words[seq] += .95*ws[0]*p
        for seq,p in pl.items():
            copy_words[seq] += .95*ws[1]*p
            pool_words[seq] += .95*p
        active.append(dict(rule=r, bindings=envs, weights=ws))
    n = len(active)
    prob = .5*b + .5*sum(rule_ps)/n if n else b
    pool_prob = .5*b + .5*sum(pool_ps)/n if n else b
    def best(words):
        return max(words, key=words.get) if words else ()
    return dict(base_p=b, full_p=prob, no_link_p=pool_prob,
                completion=best(copy_words), no_link_completion=best(pool_words),
                active=active)


FORMATS = [
    ('{a}가 {b}를 {c}에게 건넸다. 지금 가진 사람은 ', 'c'),
    ('{c}에게 {b}를 건넨 사람은 {a}였다. 지금 가진 사람은 ', 'c'),
    ('{a}가 {b}를 {c}에게 건네지 않았다. 지금 가진 사람은 ', 'a'),
    ('{a}가 {b}를 {c}에게 건넬 계획이다. 지금 가진 사람은 ', 'a'),
    ('{a}와 {b}와 {c}가 추첨에 참여했다. 이번 추첨의 선택은 ', 'coin'),
    ('{a}가 {b}를 {c}에게 건넸다고 말했다. 지금 가진 사람은 ', 'a'),
]


def make_rows(seed, n, lengths, used, groups=range(5)):
    rng = random.Random(seed)
    constants = set(''.join(x[0] for x in FORMATS))
    pool = [chr(x) for x in range(0xAC00, 0xD7A4) if chr(x) not in constants]
    random.Random(98700).shuffle(pool)
    pool = pool[:512]
    def fresh():
        while True:
            word = ''.join(rng.choices(pool, k=rng.choice(lengths)))
            if word not in used:
                used.add(word)
                return word
    rows = []
    for g in groups:
        fmt, role = FORMATS[g]
        for i in range(n):
            vals = {k:fresh() for k in 'abc'}
            target = ('a' if i%2 == 0 else 'c') if role == 'coin' else role
            prompt = fmt.format(**vals)
            answer = vals[target]+'.'
            rows.append(dict(id=f'{seed}-{g}-{i}', group=str(g), text=prompt+answer,
                             answer_at=len(prompt), answer=answer, variables=vals))
    rng.shuffle(rows)
    return rows


def summarize(rows):
    result = {}
    for group in sorted({x['group'] for x in rows}):
        sub = [x for x in rows if x['group'] == group]
        n = len(sub)
        result[group] = dict(n=n, exact=sum(x['completion']==x['answer'] for x in sub),
                             no_link_exact=sum(x['no_link_completion']==x['answer'] for x in sub),
                             active=sum(bool(x['active']) for x in sub),
                             base_bits=sum(-math.log2(x['base_p']) for x in sub)/n,
                             full_bits=sum(-math.log2(x['full_p']) for x in sub)/n,
                             no_link_bits=sum(-math.log2(x['no_link_p']) for x in sub)/n)
    return result


def main():
    start = time.perf_counter()
    assert not (HERE/'MODEL_LOCK.json').exists()
    protected = {f:sha(ROOT/f) for f in ('glim_encoder.py','GLIM_DEFAULT_GOAL.md')}
    used = set()
    tr = make_rows(98701, 12, [2,3], used)
    ca = make_rows(98702, 12, [2,3,4], used)
    dump('TRAIN.json', [dict(id=r['id'],text=r['text']) for r in tr])
    dump('CAL.json', [dict(id=r['id'],text=r['text']) for r in ca])
    dump('TRAIN_CAL_META.json', dict(train=tr,cal=ca))
    models, runtime = {}, {}
    for mode in ('TRUE','SHUFFLE','TOKEN'):
        codec = Codec(mode)
        train = [codec.encode(x['text']) for x in tr]
        cal = [codec.encode(x['text']) for x in ca]
        rules, discovery = fit(train)
        base = Base(train)
        events = calibrate(rules, cal, base)
        models[mode] = dict(rules=rules, discovery=discovery, codebook=codec.forward,
                            cal_events=events,
                            readable=[dict(prefix=[codec.decode(v) if t=='L' else {'var':v} for t,v in r['prefix']],
                                           suffix=[codec.decode(v) if t=='L' else {'var':v} for t,v in r['suffix']],
                                           weights=weights(r['logs']),support=r['support']) for r in rules])
        runtime[mode] = (codec,rules,base)
        print(mode, discovery, 'cal events',len(events), flush=True)
    dump('MODEL.json', models)
    lock = dict(model_sha256=sha(HERE/'MODEL.json'), code_sha256=sha(__file__),
                train_sha256=sha(HERE/'TRAIN.json'), cal_sha256=sha(HERE/'CAL.json'),
                contract_sha256=sha(HERE/'CONTRACT.md'), protected=protected)
    dump('MODEL_LOCK.json', lock)
    # The evaluator-only test metadata is created only AFTER model lock.
    te = make_rows(98703, 24, [1,2,3,4,5,6], used)
    extra = make_rows(98705, 12, [1,2,3,4,5,6], used, groups=[5])
    long = make_rows(98706, 12, [7,8], used, groups=[0])
    for r in long:
        r['group'] = 'LONG'
    te += extra+long
    assert sum(len(r['text']) for r in tr+ca+te) <= 60000
    dump('TEST.json', [dict(id=r['id'],text=r['text']) for r in te])
    dump('TEST_META.json', te)
    outputs = {}
    for mode,(codec,rules,base) in runtime.items():
        rows = []
        for item in te:
            prefix = codec.encode(item['text'][:item['answer_at']])
            target = codec.encode(item['answer'])[0]
            row = evaluate(rules,prefix,target,base)
            row['completion'] = codec.decode(row['completion'])
            row['no_link_completion'] = codec.decode(row['no_link_completion'])
            for act in row['active']:
                act['bindings'] = [[codec.decode(v) for v in env] for env in act['bindings']]
            row.update(id=item['id'], group=item['group'], answer=item['answer'])
            rows.append(row)
        outputs[mode] = rows
    dump('PREDICTIONS.json', outputs)
    # Predeclared boundary ambiguity witness, separate from primary dataset.
    witness = ['민수가 왔다. 민수는 앉았다.', '철수가 왔다. 철수는 앉았다.', '영수가 왔다. 영수는 앉았다.']
    codec = runtime['TRUE'][0]
    wrules, wd = fit([codec.encode(x) for x in witness])
    wp = codec.encode('영희가 왔다. ')
    wb = Base([codec.encode(x) for x in witness])
    wout = evaluate(wrules,wp,codec.encode('영')[0],wb)
    dump('BOUNDARY_WITNESS.json', dict(train=witness, prompt='영희가 왔다. ',discovery=wd,
                                      learned_templates=[{'prefix':[codec.decode(v) if t=='L' else {'var':v} for t,v in r['prefix']],
                                                          'suffix':[codec.decode(v) if t=='L' else {'var':v} for t,v in r['suffix']]} for r in wrules],
                                      active=len(wout['active']), completion=codec.decode(wout['completion'])))
    groups = summarize(outputs['TRUE'])
    main_rows = [r for r in outputs['TRUE'] if r['group'] in ('0','1','2','3')]
    delta = sum(math.log2(r['full_p']/r['no_link_p']) for r in main_rows)/len(main_rows)
    exact = sum(r['completion']==r['answer'] for r in main_rows)
    gate = exact/len(main_rows) >= .9 and all(groups[g]['exact']/groups[g]['n'] >= .9 for g in ('2','3')) and delta >= .5
    for mode in ('SHUFFLE','TOKEN'):
        assert models['TRUE']['readable'] == models[mode]['readable'], 'CODE_RENAMING_CHANGED_MODEL'
        assert outputs['TRUE'] == outputs[mode], 'CODE_RENAMING_CHANGED_PREDICTION'
    assert sha(HERE/'MODEL.json') == lock['model_sha256']
    assert all(sha(ROOT/f)==h for f,h in protected.items())
    dump('RESULT.json', dict(verdict='LIMITED_SIGNAL_COMPONENT_ONLY' if gate else 'NO_GAIN_IN_SCOPE',
                            groups=groups, relational_exact=exact,relational_n=len(main_rows),
                            relational_first_char_gain_vs_no_link=delta,
                            representation_identity=True, boundary_witness_active=len(wout['active']),
                            seconds=time.perf_counter()-start,
                            data_characters=sum(len(r['text']) for r in tr+ca+te),
                            model_file_bytes=(HERE/'MODEL.json').stat().st_size))
    print(json.dumps(json.loads((HERE/'RESULT.json').read_text(encoding='utf8')),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
