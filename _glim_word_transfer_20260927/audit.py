"""Independent raw scanner, rational counts, and string-bit reference. No run.py import."""
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from glim_encoder import encode_syllable

def get(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))

def put(name, value):
    with (HERE/name).open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]

def scan(rows):
    result = []
    chunks = 0
    for row in rows:
        text = row['text']
        pos = 0
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            begin = pos
            while pos < len(text) and not text[pos].isspace(): pos += 1
            word = text[begin:pos]
            chunks += 1
            if 3 <= len(word) <= 16 and all(0xAC00 <= ord(c) <= 0xD7A3 for c in word):
                result.append(dict(document_id=row['document_id'],paragraph_id=row['paragraph_id'],
                                   start=begin,end=pos,word=word))
    return result, chunks

def families(occ):
    counts = Counter(o['word'] for o in occ)
    groups = defaultdict(dict)
    for word,n in sorted(counts.items()): groups[word[:-2]][word[-2:]] = n
    return {B: g for B,g in groups.items() if len({w[0] for w in g}) >= 2}

def expand(groups):
    output = {}
    for B,g in groups.items():
        totals = Counter()
        for tail,n in g.items(): totals[tail[0]] += n
        npairs = len(totals)*(len(totals)-1)
        for ab,n in g.items():
            for cy,m in g.items():
                a,b = ab
                c,y = cy
                if a != c:
                    output[(B,a,b,c,y)] = F(n*m,npairs*totals[a]*totals[c])
    return output

def ek(e):
    return tuple(e[k] for k in ('B','a','b','c','y'))

fit_rows = load(ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl')
eval_raw = load(ROOT/'_glim_context_routes_20260919/TEST.jsonl')
fit_text = set(r['text'] for r in fit_rows)
eval_rows = [r for r in eval_raw if r['text'] not in fit_text]
fit_occ, fit_chunks = scan(fit_rows)
eval_occ, eval_chunks = scan(eval_rows)
assert fit_occ == get('FIT_OCCURRENCES.json')
assert eval_occ == get('EVAL_OCCURRENCES.json')
assert not ({r['document_id'] for r in fit_rows} & {r['document_id'] for r in eval_raw})
fit_groups = families(fit_occ)
eval_groups = families(eval_occ)
purged = {B:[r['paragraph_id'] for r in fit_rows if B in r['text']]
          for B in eval_groups if any(B in r['text'] for r in fit_rows)}
assert purged == get('PURGED_FAMILIES.json')
clean = {B:g for B,g in eval_groups.items() if B not in purged}
fit_es = expand(fit_groups)
clean_es = expand(clean)
saved_fit = get('FIT_EVENTS.json')
saved_eval = get('EVAL_EVENTS_AND_PROBABILITIES.json')
assert set(fit_es) == {ek(e) for e in saved_fit}
assert set(clean_es) == {ek(e) for e in saved_eval}
max_weight_error = max(abs(float(fit_es[ek(e)])-e['weight']) for e in saved_fit)
for group in [fit_es,clean_es]:
    masses = defaultdict(F)
    for k,w in group.items(): masses[k[0]] += w
    assert all(w == 1 for w in masses.values())

book = get('CODEBOOK.json')
alphabet = [chr(0xAC00+i) for i in range(11172)]
bitstrings = {c:encode_syllable(c) for c in alphabet}
assert len(set(book['true'].values())) == len(set(book['shuffle'].values())) == 11172
perm = sorted(alphabet,key=lambda c:hashlib.sha256(('GLIM-word-transfer-20260927:'+c).encode()).digest())
assert all(int(bitstrings[c],2) == book['true'][c] for c in alphabet)
assert all(int(bitstrings[p],2) == book['shuffle'][c] for c,p in zip(alphabet,perm))
shuffled_bits = {c:bitstrings[p] for c,p in zip(alphabet,perm)}

def rk(arm,a,b,c):
    if arm == 'SOURCE': value = [b]
    elif arm == 'TARGET': value = [c]
    elif arm == 'TOKEN': value = [a,c,b]
    elif arm == 'JAMO':
        ar,at = divmod(ord(a)-0xAC00,28)
        ac,av = divmod(ar,21)
        cr,ct = divmod(ord(c)-0xAC00,28)
        cc,cv = divmod(cr,21)
        value = [[[i,x,y] for i,(x,y) in enumerate(zip([ac,av,at],[cc,cv,ct])) if x != y],b]
    else:
        lookup = bitstrings if arm == 'TRUE' else shuffled_bits
        before,after = lookup[a],lookup[c]
        removed = ''.join('1' if x=='1' and y=='0' else '0' for x,y in zip(before,after))
        added = ''.join('1' if x=='0' and y=='1' else '0' for x,y in zip(before,after))
        value = [int(removed,2),int(added,2),b]
    return json.dumps(value,ensure_ascii=False,separators=(',',':'))

model = get('MODEL.json')
arms = list(model['tables'])
ref = {a:defaultdict(lambda:defaultdict(F)) for a in arms}
for (_,a,b,c,y),w in fit_es.items():
    for arm in arms: ref[arm][rk(arm,a,b,c)][y] += w
max_count_error = 0.0
cells = 0
for arm in arms:
    assert set(ref[arm]) == set(model['tables'][arm])
    for k,row in ref[arm].items():
        assert set(row) == set(model['tables'][arm][k])
        for y,w in row.items():
            max_count_error = max(max_count_error,abs(float(w)-model['tables'][arm][k][y]))
            cells += 1
qcount = Counter(o['word'][-1] for o in fit_occ)
assert qcount == model['q']
qn = sum(qcount.values())
qt = {a:{k:sum(row.values()) for k,row in t.items()} for a,t in ref.items()}

def reference(a,b,c,y):
    q = (F(qcount[y])+F(1,11172))/(qn+1)
    p = {'GLOBAL':q}
    for arm in arms:
        k = rk(arm,a,b,c)
        row = ref[arm].get(k,{})
        prior = q if arm in ['SOURCE','TARGET'] else (p['SOURCE']+p['TARGET'])/2
        p[arm] = (row.get(y,F(0))+prior)/(qt[arm].get(k,0)+1)
    p['BACKOFF'] = (p['SOURCE']+p['TARGET'])/2
    return p

max_probability_error = 0.0
for e in saved_eval:
    expected = reference(e['a'],e['b'],e['c'],e['y'])
    for arm,v in expected.items():
        max_probability_error = max(max_probability_error,abs(float(v)-e['probabilities'][arm]))

# Full legal output enumeration for every distinct retained (a,b,c) query.
norm_error = 0.0
qvec = [(qcount[c]+1/11172)/(qn+1) for c in alphabet]
queries = sorted({(e['a'],e['b'],e['c']) for e in saved_eval})
for a,b,c in queries:
    distributions = {'GLOBAL':qvec}
    for arm in arms:
        k = rk(arm,a,b,c)
        row = ref[arm].get(k,{})
        prior = qvec if arm in ('SOURCE','TARGET') else [
            (x+y)/2 for x,y in zip(distributions['SOURCE'],distributions['TARGET'])]
        den = float(qt[arm].get(k,0)+1)
        arr = [(float(row.get(ch,0))+p)/den for ch,p in zip(alphabet,prior)]
        assert min(arr) > 0
        norm_error = max(norm_error,abs(math.fsum(arr)-1))
        distributions[arm] = arr
    norm_error = max(norm_error,abs(math.fsum(qvec)-1))

all_arms = list(saved_eval[0]['probabilities']) if saved_eval else list(get('RESULT.json')['primary']['bits_per_family'])
def losses(es):
    by_B = defaultdict(Counter)
    for (B,a,b,c,y),w in es.items():
        p = reference(a,b,c,y)
        for arm in all_arms: by_B[B][arm] -= float(w)*math.log2(float(p[arm]))
    return by_B

result = get('RESULT.json')
loss_errors = []
for es,label in [(clean_es,'primary'),(expand(eval_groups),'unpurged_development_only')]:
    by_B = losses(es)
    for arm in all_arms:
        score = sum(v[arm] for v in by_B.values())/len(by_B) if by_B else None
        recorded = result[label]['bits_per_family'][arm]
        if score is None: assert recorded is None
        else: loss_errors.append(abs(score-recorded))
    assert len(by_B) == result[label]['families']
for B,rec in get('FAMILY_LOSSES.json').items():
    for arm,v in rec.items(): assert abs(v-losses(clean_es)[B][arm]) < 1e-10
assert max_count_error < 1e-10 and max_probability_error < 1e-12
assert max(loss_errors,default=0) < 1e-10 and norm_error < 1e-12
assert max_weight_error < 1e-12

# Attrition is a diagnosis only: no new split/model or changed threshold.
attrition = Counter()
lengths = defaultdict(Counter)
for B in eval_groups:
    reason = 'kept_unseen_raw_prefix'
    if B in purged:
        if B in fit_groups: reason = 'seen_as_fit_relation_prefix'
        elif any(o['word'].startswith(B) for o in fit_occ): reason = 'seen_as_other_fit_word_prefix'
        else: reason = 'seen_raw_substring_only'
    attrition[reason] += 1
    lengths[str(len(B))][reason] += 1
raw_by_id = {r['paragraph_id']:r for r in eval_rows}
examples = []
for B in clean:
    occurrences = [o for o in eval_occ if o['word'][:-2] == B]
    examples.append(dict(B=B,words=sorted({o['word'] for o in occurrences}),
                         provenance=[dict(**o,raw_paragraph=raw_by_id[o['paragraph_id']]['text']) for o in occurrences]))
diagnosis = dict(analysis_status='POST_HOC_DESCRIPTIVE_ONLY_NO_MODEL_CHANGE',
                 attrition=dict(attrition),prefix_length_attrition={k:dict(v) for k,v in lengths.items()},
                 retained_examples=examples,
                 interpretation='A fixed last-two-character alignment does not certify shared lemma or morphological transformation. Strict substring purging can also remove unrelated homographic strings. Neither issue proves that transferable natural rules do not exist.')
put('INPUT_DIAGNOSIS.json',diagnosis)
for path,expected in get('LOCK.json')['protected'].items(): assert sha(Path(path)) == expected
ml = get('MODEL_LOCK.json')
assert sha(HERE/'MODEL.json') == ml['model_sha256']
assert sha(HERE/'CODEBOOK.json') == ml['codebook_sha256']
assert sha(HERE/'FIT_EVENTS.json') == ml['fit_events_sha256']
audit = dict(status='PASS',raw_occurrences_checked=len(fit_occ)+len(eval_occ),
             rational_training_events=len(fit_es),rational_count_cells_checked=cells,
             retained_event_rows=len(clean_es),probabilities_checked=len(saved_eval)*len(all_arms),
             full_legal_normalization_queries=len(queries),legal_alphabet_size=11172,
             max_weight_error=max_weight_error,max_count_error=max_count_error,
             max_probability_error=max_probability_error,max_loss_error=max(loss_errors,default=0),
             max_normalization_error=norm_error,protected_hashes_unchanged=True,
             method='Independent whitespace scanner, full raw provenance, Fraction event/count/probability reference, string-bit directed edits, exhaustive legal-output normalization; no import of main run.',
             operator='root alternate implementation; not a second agent')
put('INDEPENDENT_AUDIT.json',audit)
print(json.dumps({'audit':audit,'attrition':dict(attrition),'examples':[{k:v for k,v in e.items() if k!='provenance'} for e in examples]},ensure_ascii=False))
