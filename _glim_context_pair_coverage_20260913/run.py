import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from glim_encoder import encode_syllable


def dump(name, value):
    (HERE/name).write_text(json.dumps(value, ensure_ascii=False, separators=(',',':')), encoding='utf8')


def main():
    inp = ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'
    protected = [inp, ROOT/'glim_encoder.py', ROOT/'GLIM_DEFAULT_GOAL.md']
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    hashes = {str(p):sha(p) for p in protected}
    assert hashes[str(inp)] == '76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5'
    dump('START.json', {'protected':hashes, 'code_hashes':{p.name:sha(p) for p in HERE.glob('*.py')},
                        'contract_sha256':sha(HERE/'CONTRACT.md')})
    records = [json.loads(line) for line in inp.read_text(encoding='utf8').splitlines()]
    nraw = sum(len(r['text']) for r in records)
    assert nraw == 66248 and len(records) == 576
    assert len({r['document_id'] for r in records}) == 51
    contexts = Counter()
    for r in records:
        a = None
        for b in r['text']:
            if a is not None and '\uac00' <= a <= '\ud7a3' and '\uac00' <= b <= '\ud7a3':
                contexts[a+b] += 1
            a = b
    eligible = {h:n for h,n in contexts.items() if n >= 4}
    def fields(c):
        v = int(encode_syllable(c),2)
        return (v>>37, (v>>23)&((1<<14)-1), v&((1<<23)-1))
    components = {h:fields(h[0])+fields(h[1]) for h in eligible}
    buckets = defaultdict(list)
    for h, f in components.items():
        for pos in range(6):
            buckets[pos, f[:pos]+f[pos+1:]].append((f[pos],h))
    signatures = defaultdict(list)
    all_pairs = []
    for (pos,anchor), entries in sorted(buckets.items()):
        for (u,h),(v,k) in itertools.combinations(sorted(entries),2):
            assert u != v
            sig = (pos,u,v)
            salt = 'context-pair-coverage-97701|'+','.join(map(str,(pos,)+anchor))
            fold = int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8],'big')%2
            pair = {'signature':sig, 'anchor':anchor, 'contexts':[h,k],
                    'counts':[eligible[h],eligible[k]], 'weight':min(eligible[h],eligible[k]), 'fold':fold}
            signatures[sig].append(pair)
            all_pairs.append(pair)
    repeated = [s for s,ps in signatures.items() if len(ps)>=4]
    repeated.sort(key=lambda s:(-sum(p['weight'] for p in signatures[s]),s))
    chosen = repeated[:64]
    pairs = [p for s in chosen for p in signatures[s]]
    pairs.sort(key=lambda p:(-p['weight'],p['signature'],p['anchor'],p['contexts']))
    pre_cap = len(pairs)
    pairs = pairs[:20000]
    kept = defaultdict(list)
    for p in pairs:
        kept[p['signature']].append(p)
    summary = []
    fold_contexts = [set(),set()]
    for s in chosen:
        ps = kept[s]
        fs = [set(),set()]
        ns = [0,0]
        for p in ps:
            ns[p['fold']] += 1
            fs[p['fold']].update(p['contexts'])
            fold_contexts[p['fold']].update(p['contexts'])
        assert not fs[0]&fs[1]
        summary.append({'signature':s, 'cases_all':len(signatures[s]), 'cases_kept':len(ps),
                        'weight_all':sum(p['weight'] for p in signatures[s]), 'fold_cases':ns,
                        'split_ready':min(ns)>=2, 'within_signature_context_overlap':0})
    covered = {h for p in pairs for h in p['contexts']}
    selected_events = sum(contexts[h] for h in covered)
    split_ready = sum(s['split_ready'] for s in summary)
    result = {'status':'SUPPORT_AVAILABLE_NOT_LEARNED' if split_ready else 'INPUT_INSUFFICIENT_IN_SCOPE',
              'raw_characters':nraw, 'paragraphs':len(records), 'documents':51,
              'all_events_including_eos':nraw+len(records), 'hh_events':sum(contexts.values()),
              'unique_hh_contexts':len(contexts), 'eligible_contexts':len(eligible),
              'eligible_events':sum(eligible.values()), 'all_pair_cases':len(all_pairs),
              'all_signatures':len(signatures), 'repeated_signatures':len(repeated),
              'selected_signatures':len(chosen), 'split_ready_signatures':split_ready,
              'signature_cap_dropped':max(0,len(repeated)-64),
              'selected_pairs_before_cap':pre_cap, 'selected_pairs':len(pairs),
              'pair_cap_dropped':pre_cap-len(pairs), 'covered_contexts':len(covered),
              'covered_unique_events':selected_events,
              'covered_hh_fraction':selected_events/max(1,sum(contexts.values())),
              'covered_all_event_fraction':selected_events/(nraw+len(records)),
              'cross_signature_fold_context_overlap':len(fold_contexts[0]&fold_contexts[1]),
              'signatures':summary, 'no_rule_learning':True, 'stage2_percent':83}
    dump('CONTEXT_COUNTS.json', dict(sorted(contexts.items())))
    dump('ALL_PAIRS.json', all_pairs)
    dump('SELECTED_PAIRS.json',pairs)
    dump('RESULT.json',result)
    assert all(sha(p)==hashes[str(p)] for p in protected)
    print(json.dumps({k:v for k,v in result.items() if k!='signatures'},ensure_ascii=False))


if __name__ == '__main__':
    main()
