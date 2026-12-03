"""Independent raw scanner and pair/count reconstruction; never import run.py."""
import hashlib
import itertools
import json
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

def get(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))

def put(name, value):
    with (HERE/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]

def reference_scan(records):
    out, chunks = [], 0
    for r in records:
        src = r['text']
        pos = 0
        while pos < len(src):
            if src[pos].isspace():
                pos += 1
                continue
            begin = pos
            while pos < len(src) and not src[pos].isspace(): pos += 1
            chunk = src[begin:pos]
            chunks += 1
            spans = []
            k = 0
            while k < len(chunk):
                if 0xAC00 <= ord(chunk[k]) <= 0xD7A3:
                    left = k
                    while k < len(chunk) and 0xAC00 <= ord(chunk[k]) <= 0xD7A3: k += 1
                    spans.append((left,k))
                else: k += 1
            if len(spans) != 1: continue
            lo,hi = spans[0]
            if not 2 <= hi-lo <= 16: continue
            if any(unicodedata.category(c)[0] not in ('P','S') for c in chunk[:lo]+chunk[hi:]): continue
            out.append(dict(document_id=r['document_id'],paragraph_id=r['paragraph_id'],
                            start=begin+lo,end=begin+hi,raw_chunk=chunk,word=chunk[lo:hi]))
    return out,chunks

def reference_pairs(occ):
    by_doc = defaultdict(dict)
    counts = defaultdict(Counter)
    for o in occ:
        doc,word = o['document_id'],o['word']
        counts[doc][word] += 1
        by_doc[doc].setdefault(word,o)
    out, roots = [], {}
    for doc, first in sorted(by_doc.items()):
        used = set()
        for a,b in itertools.combinations(sorted(first),2):
            prefix = os.path.commonprefix([a,b])
            if len(prefix)<2: continue
            x,y = a[len(prefix):],b[len(prefix):]
            if len(x)>4 or len(y)>4: continue
            if x>y: x,y,a,b = y,x,b,a
            used.add(prefix)
            out.append(dict(document_id=doc,root=prefix,u=x,v=y,first=a,second=b,
                            first_paragraph_id=first[a]['paragraph_id'],
                            first_start=first[a]['start'],first_end=first[a]['end'],
                            second_paragraph_id=first[b]['paragraph_id'],
                            second_start=first[b]['start'],second_end=first[b]['end']))
        roots[doc] = sorted(used)
    forms = {doc:dict(sorted(v.items())) for doc,v in sorted(counts.items())}
    return out, forms, roots

fit_raw = rows(ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl')
eval_raw = rows(ROOT/'_glim_context_routes_20260919/TEST.jsonl')
assert len({x['document_id'] for x in fit_raw}) == 51
assert len({x['document_id'] for x in eval_raw}) == 17
assert not ({x['document_id'] for x in fit_raw} & {x['document_id'] for x in eval_raw})
fit_occ, fit_chunks = reference_scan(fit_raw)
eval_rows = [r for r in eval_raw if r['text'] not in {x['text'] for x in fit_raw}]
eval_occ, eval_chunks = reference_scan(eval_rows)
assert fit_occ == get('FIT_OCCURRENCES.json')
assert eval_occ == get('EVAL_OCCURRENCES.json')
fit_pairs,fit_forms,fit_roots = reference_pairs(fit_occ)
eval_pairs,eval_forms,eval_roots = reference_pairs(eval_occ)
assert fit_pairs == get('FIT_PAIRS.json')
assert eval_pairs == get('EVAL_PAIRS.json')
assert fit_forms == get('FIT_DOCUMENT_WORD_COUNTS.json')
assert eval_forms == get('EVAL_DOCUMENT_WORD_COUNTS.json')
assert fit_roots == get('FIT_DOCUMENT_ROOTS.json')
assert eval_roots == get('EVAL_DOCUMENT_ROOTS.json')
paragraphs = {x['paragraph_id']:x['text'] for x in fit_raw+eval_raw}
for e in fit_pairs+eval_pairs:
    for part,field in [('first','first'),('second','second')]:
        text = paragraphs[e[field+'_paragraph_id']]
        assert text[e[field+'_start']:e[field+'_end']]==e[part]
        assert e[part].startswith(e['root'])
        assert e[part][len(e['root']):] == e['u' if part=='first' else 'v']

support = defaultdict(lambda:dict(roots=set(),docs=set()))
for e in fit_pairs:
    z=support[(e['u'],e['v'])]
    z['roots'].add(e['root']);z['docs'].add(e['document_id'])
chosen={k:z for k,z in support.items() if len(z['roots'])>=3 and len(z['docs'])>=2}
locked=get('LOCKED_RULES.json')
rulekey=lambda k:json.dumps(k,ensure_ascii=False,separators=(',',':'))
assert set(locked)=={rulekey(k) for k in chosen}
for k,z in chosen.items():
    assert sorted(z['roots'])==locked[rulekey(k)]['roots']
    assert sorted(z['docs'])==locked[rulekey(k)]['documents']
    assert all(x in fit_pairs for x in locked[rulekey(k)]['examples'])

fit_prefixes={e['root'] for e in fit_pairs}
eligible=[e for e in eval_pairs if (e['u'],e['v']) in chosen]
coarse=[e for e in eligible if e['root'] not in fit_prefixes]
strict=[e for e in coarse if all(e['root'] not in r['text'] for r in fit_raw)]
assert strict==get('STRICT_EVAL_PAIR_EVENTS.json')

def reference_tier(events):
    per=defaultdict(lambda:dict(roots=set(),docs=set()))
    for e in events:
        z=per[(e['u'],e['v'])]
        z['roots'].add(e['root']);z['docs'].add(e['document_id'])
    return dict(event_rows=len(events),unique_roots=len({e['root'] for e in events}),
                documents=len({e['document_id'] for e in events}),
                matched_rules=len(per),rules_with_five_roots_two_docs=sum(
                    len(z['roots'])>=5 and len(z['docs'])>=2 for z in per.values()),
                roots=sorted({e['root'] for e in events}),
                document_ids=sorted({e['document_id'] for e in events}),
                rule_support={rulekey(k):dict(roots=len(z['roots']),documents=len(z['docs']))
                              for k,z in sorted(per.items())})

result=get('RESULT.json')
assert result['tiers']['all']==reference_tier(eligible)
assert result['tiers']['new_relation_root']==reference_tier(coarse)
assert result['tiers']['strict_new_raw_root']==reference_tier(strict)
assert result['readiness_gate_passed']==(
    result['tiers']['strict_new_raw_root']['unique_roots']>=20 and
    result['tiers']['strict_new_raw_root']['documents']>=8 and
    result['tiers']['strict_new_raw_root']['rules_with_five_roots_two_docs']>=2)
assert result['input']['fit_chunks']==fit_chunks
assert result['input']['eval_chunks_after_duplicate_purge']==eval_chunks

def check_independent(k,word_counts,root_lists):
    u,v=k
    actual=0
    chance=0.0
    for doc,Ss in root_lists.items():
        if not Ss: continue
        words=word_counts[doc]
        x=sum((S+u) in words for S in Ss)
        y=sum((S+v) in words for S in Ss)
        actual+=sum((S+u) in words and (S+v) in words for S in Ss)
        chance+=x*y/len(Ss)
    return actual,chance

detail=get('RULE_DETAILS.json')
max_expected_error=0.0
for k in chosen:
    row=detail[rulekey(k)]
    assert row['fit_roots']==len(chosen[k]['roots'])
    assert row['fit_documents']==len(chosen[k]['docs'])
    es=[e for e in eligible if (e['u'],e['v'])==k]
    assert row['eval_rows']==len(es)
    assert row['eval_roots']==len({e['root'] for e in es})
    for scope,forms,roots in [('fit',fit_forms,fit_roots),('eval',eval_forms,eval_roots)]:
        actual,chance=check_independent(k,forms,roots)
        saved=row[scope+'_independence']
        assert saved['actual_doc_root_pairs']==actual
        max_expected_error=max(max_expected_error,abs(saved['independent_expected_doc_root_pairs']-chance))
        if chance: assert abs(saved['descriptive_lift']-actual/chance)<1e-12
    assert row['strict_examples']==[e for e in strict if (e['u'],e['v'])==k][:3]
assert max_expected_error < 1e-12

for p, expected in get('LOCK.json')['protected'].items(): assert sha(Path(p))==expected
lock=get('MODEL_LOCK.json')
assert sha(HERE/'FIT_PAIRS.json')==lock['fit_pairs_sha256']
assert sha(HERE/'LOCKED_RULES.json')==lock['locked_rules_sha256']

audit=dict(status='PASS',independent_implementation='manual whitespace walker plus os.path.commonprefix pairs; no main import',
           raw_occurrences_checked=len(fit_occ)+len(eval_occ),
           pair_rows_checked=len(fit_pairs)+len(eval_pairs),
           locked_rules_checked=len(chosen),
           provenance_slices_checked=2*(len(fit_pairs)+len(eval_pairs)),
           descriptive_reference_rules_checked=2*len(chosen),
           max_expected_error=max_expected_error,
           protected_hashes_unchanged=True)
put('INDEPENDENT_AUDIT.json',audit)

# Explicitly exploratory: labels below are selected by a reader after seeing the results.
suffix_pairs=[('','을'),('','를'),('','은'),('','는'),('','이'),('','가')]
explore={}
for k in suffix_pairs:
    events=[e for e in strict if (e['u'],e['v'])==k]
    rootset={e['root'] for e in events}
    classes=Counter('받침있음' if (ord(S[-1])-0xAC00)%28 else '받침없음' for S in rootset)
    explore[rulekey(k)]=dict(distinct_strict_roots=len(rootset),final_jong_classes=dict(classes))
put('POST_HOC_ALLOMORPH_HINT.json',dict(status='EXPLORATORY_AFTER_EVAL_NOT_A_LEARNED_RULE',
      note='Human-chosen surface suffix pairs illustrate possible conditional outputs. Unicode jong condition also represents the same signal; do not use as final-test rule selection.',
      suffix_pairs=explore))
print(json.dumps({'audit':audit,'posthoc_hint':explore},ensure_ascii=False))
