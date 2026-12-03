"""Natural raw-word relation coverage only; frozen CONTRACT.md is authoritative."""
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIT = ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'
EVAL = ROOT/'_glim_context_routes_20260919/TEST.jsonl'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name, value):
    with (HERE/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, separators=(',', ':'))

def read(p):
    return [json.loads(line) for line in p.read_text(encoding='utf8').splitlines()]

def scan(rows):
    out = []
    chunks = 0
    for row in rows:
        for m in re.finditer(r'\S+', row['text']):
            chunks += 1
            s = m.group()
            spans = list(re.finditer(r'[가-힣]+', s))
            if len(spans) != 1:
                continue
            z = spans[0]
            flanks = s[:z.start()]+s[z.end():]
            if not all(unicodedata.category(c)[0] in ('P', 'S') for c in flanks):
                continue
            word = z.group()
            if not 2 <= len(word) <= 16:
                continue
            out.append(dict(document_id=row['document_id'], paragraph_id=row['paragraph_id'],
                            start=m.start()+z.start(), end=m.start()+z.end(),
                            raw_chunk=s, word=word))
    assert chunks <= 30000
    return out, chunks

def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n

def collect(occ):
    by_doc = defaultdict(lambda:defaultdict(list))
    for o in occ: by_doc[o['document_id']][o['word']].append(o)
    pairs = []
    forms = {}
    doc_roots = {}
    for doc, wordmap in sorted(by_doc.items()):
        first = {word: infos[0] for word, infos in wordmap.items()}
        forms[doc] = {w:len(infos) for w,infos in sorted(wordmap.items())}
        roots = set()
        by_two = defaultdict(list)
        for word in first: by_two[word[:2]].append(word)
        for two, ws in sorted(by_two.items()):
            ws.sort()
            for i, a in enumerate(ws):
                for b in ws[i+1:]:
                    n = common_prefix(a,b)
                    if n < 2: continue
                    S, u, v = a[:n], a[n:], b[n:]
                    if len(u)>4 or len(v)>4: continue
                    if u>v:
                        u,v = v,u
                        a,b = b,a
                    roots.add(S)
                    pairs.append(dict(document_id=doc, root=S, u=u, v=v,
                                      first=a, second=b,
                                      first_paragraph_id=first[a]['paragraph_id'],
                                      first_start=first[a]['start'], first_end=first[a]['end'],
                                      second_paragraph_id=first[b]['paragraph_id'],
                                      second_start=first[b]['start'], second_end=first[b]['end']))
                    assert len(pairs)<=200000
        doc_roots[doc] = sorted(roots)
    return pairs, forms, doc_roots

def summarize_rules(pairs):
    stats = defaultdict(lambda:dict(roots=set(),docs=set(),examples=[]))
    for e in pairs:
        k = (e['u'],e['v'])
        s = stats[k]
        s['roots'].add(e['root'])
        s['docs'].add(e['document_id'])
        if len(s['examples'])<3: s['examples'].append(e)
    return stats

def rule_name(k):
    return json.dumps(k, ensure_ascii=False, separators=(',',':'))

def expected_independent(k, forms, doc_roots):
    u,v = k
    expected = 0.0
    actual = 0
    for doc, rootlist in doc_roots.items():
        n = len(rootlist)
        if not n: continue
        f = forms[doc]
        nu = sum(S+u in f for S in rootlist)
        nv = sum(S+v in f for S in rootlist)
        both = sum((S+u in f) and (S+v in f) for S in rootlist)
        expected += nu*nv/n
        actual += both
    return dict(actual_doc_root_pairs=actual, independent_expected_doc_root_pairs=expected,
                descriptive_lift=actual/expected if expected else None)

def primary(rows, n_rules):
    unique_roots = sorted({x['root'] for x in rows})
    docs = sorted({x['document_id'] for x in rows})
    per_rule = defaultdict(lambda:dict(roots=set(),docs=set()))
    for x in rows:
        z = per_rule[(x['u'],x['v'])]
        z['roots'].add(x['root'])
        z['docs'].add(x['document_id'])
    good = sum(len(z['roots'])>=5 and len(z['docs'])>=2 for z in per_rule.values())
    return dict(event_rows=len(rows), unique_roots=len(unique_roots), documents=len(docs),
                matched_rules=len(per_rule), rules_with_five_roots_two_docs=good,
                roots=unique_roots, document_ids=docs,
                rule_support={rule_name(k):dict(roots=len(z['roots']),documents=len(z['docs']))
                              for k,z in sorted(per_rule.items())})

def main():
    start = time.perf_counter()
    lock = json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    for p, sha in lock['protected'].items(): assert digest(Path(p))==sha, p
    fit_rows = read(FIT)
    assert len({r['document_id'] for r in fit_rows})==51
    fit_occ, fit_chunks = scan(fit_rows)
    fit_pairs, fit_forms, fit_roots = collect(fit_occ)
    stats = summarize_rules(fit_pairs)
    selected = {k:v for k,v in stats.items() if len(v['roots'])>=3 and len(v['docs'])>=2}
    fixed = {rule_name(k):dict(roots=sorted(z['roots']),documents=sorted(z['docs']),
                               examples=z['examples']) for k,z in sorted(selected.items())}
    save('FIT_OCCURRENCES.json', fit_occ)
    save('FIT_PAIRS.json', fit_pairs)
    save('FIT_DOCUMENT_WORD_COUNTS.json', fit_forms)
    save('FIT_DOCUMENT_ROOTS.json', fit_roots)
    save('LOCKED_RULES.json', fixed)
    save('MODEL_LOCK.json',dict(fit_pairs_sha256=digest(HERE/'FIT_PAIRS.json'),
                                locked_rules_sha256=digest(HERE/'LOCKED_RULES.json'),
                                contract='EVAL text not parsed or scored until this lock is written.'))
    # Only integrity hashes were read earlier; now parse EVAL text after selection lock.
    eval_raw = read(EVAL)
    assert len({r['document_id'] for r in eval_raw})==17
    assert not ({r['document_id'] for r in fit_rows} & {r['document_id'] for r in eval_raw})
    assert sum(len(r['text']) for r in fit_rows+eval_raw)<=100000
    fit_text = {r['text'] for r in fit_rows}
    eval_rows = [r for r in eval_raw if r['text'] not in fit_text]
    eval_occ, eval_chunks = scan(eval_rows)
    eval_pairs, eval_forms, eval_roots = collect(eval_occ)
    fit_all_roots = {e['root'] for e in fit_pairs}
    eligible = [e for e in eval_pairs if rule_name((e['u'],e['v'])) in fixed]
    coarse = [e for e in eligible if e['root'] not in fit_all_roots]
    fit_text_list = [r['text'] for r in fit_rows]
    strict_roots = {e['root'] for e in coarse if not any(e['root'] in s for s in fit_text_list)}
    strict = [e for e in coarse if e['root'] in strict_roots]
    arms = dict(all=primary(eligible,len(selected)), new_relation_root=primary(coarse,len(selected)),
                strict_new_raw_root=primary(strict,len(selected)))
    gate = (arms['strict_new_raw_root']['unique_roots']>=20 and
            arms['strict_new_raw_root']['documents']>=8 and
            arms['strict_new_raw_root']['rules_with_five_roots_two_docs']>=2)
    # The descriptive independence reference uses all admissible roots in each document.
    rule_details = {}
    eval_by_rule = defaultdict(list)
    for e in eligible: eval_by_rule[(e['u'],e['v'])].append(e)
    for k,z in sorted(selected.items()):
        rs = eval_by_rule[k]
        rule_details[rule_name(k)] = dict(
            fit_roots=len(z['roots']),fit_documents=len(z['docs']),
            eval_rows=len(rs),eval_roots=len({e['root'] for e in rs}),
            eval_documents=len({e['document_id'] for e in rs}),
            fit_independence=expected_independent(k,fit_forms,fit_roots),
            eval_independence=expected_independent(k,eval_forms,eval_roots),
            strict_examples=[e for e in strict if (e['u'],e['v'])==k][:3])
    save('EVAL_OCCURRENCES.json',eval_occ)
    save('EVAL_PAIRS.json',eval_pairs)
    save('EVAL_DOCUMENT_WORD_COUNTS.json',eval_forms)
    save('EVAL_DOCUMENT_ROOTS.json',eval_roots)
    save('RULE_DETAILS.json',rule_details)
    save('STRICT_EVAL_PAIR_EVENTS.json',strict)
    result = dict(status='INPUT_COVERAGE_PASS_PROVISIONAL' if gate else 'INCONCLUSIVE_SAMPLE',
                  execution_status='COMPLETED_PENDING_INDEPENDENT_AUDIT',
                  readiness_gate_passed=gate,
                  input=dict(fit_documents=51,eval_documents=17,
                             fit_chars=sum(len(r['text']) for r in fit_rows),
                             eval_chars=sum(len(r['text']) for r in eval_raw),
                             fit_chunks=fit_chunks,eval_chunks_after_duplicate_purge=eval_chunks,
                             fit_occurrences=len(fit_occ),eval_occurrences=len(eval_occ),
                             fit_unique_words=len({o['word'] for o in fit_occ}),
                             eval_unique_words=len({o['word'] for o in eval_occ}),
                             fit_pair_rows=len(fit_pairs),eval_pair_rows=len(eval_pairs),
                             fit_relation_roots=len(fit_all_roots),locked_rules=len(selected),
                             exact_duplicate_eval_paragraphs=len(eval_raw)-len(eval_rows)),
                  tiers=arms,
                  top_fit_rules=[dict(rule=rule_name(k),fit_roots=len(z['roots']),fit_docs=len(z['docs']),
                                      strict_eval_roots=len({e['root'] for e in strict if (e['u'],e['v'])==k}))
                                 for k,z in sorted(selected.items(),
                                                   key=lambda kv:(-len(kv[1]['roots']),-len(kv[1]['docs']),kv[0]))[:15]],
                  limitation=['same-document surface forms do not prove morphology or meaning',
                              'candidate suffix pairs have fixed outputs and do not prove GLIM-bit conditional rules',
                              'all fixtures previously exposed development data',
                              'right context and full LM prediction not modeled',
                              'strict raw substring criterion may over-exclude homographs'],
                  internal_seconds=time.perf_counter()-start)
    save('RESULT.json',result)
    for p, sha in lock['protected'].items(): assert digest(Path(p))==sha, p
    print(json.dumps({k:result[k] for k in ['status','readiness_gate_passed','input','tiers','top_fit_rules']},ensure_ascii=False))

if __name__=='__main__': main()
