"""Independent Unicode-neighbor enumeration; no imports from run.py."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable


def load(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))


def main():
    start = load('START.json')
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert all(digest(Path(p))==h for p,h in start['protected'].items())
    assert all(digest(HERE/p)==h for p,h in start['code_hashes'].items())
    inp = ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'
    records = [json.loads(line) for line in inp.read_text(encoding='utf8').splitlines()]
    counts = Counter(r['text'][i:i+2] for r in records for i in range(len(r['text'])-1)
                     if all(0xAC00<=ord(c)<=0xD7A3 for c in r['text'][i:i+2]))
    assert counts == load('CONTEXT_COUNTS.json')
    valid = {h:n for h,n in counts.items() if n>=4}
    # Canonical serializations for individual legal role values, computed once.
    lookups = []
    for role,card in enumerate([19,21,28]):
        values = []
        for j in range(card):
            n = [588*j,28*j,j][role]
            bits = encode_syllable(chr(0xAC00+n))
            values.append(int([bits[:21],bits[21:35],bits[35:]][role],2))
        lookups.append(values)
    def decode(h):
        out = []
        for c in h:
            n = ord(c)-0xAC00
            out.extend([n//588,n//28%21,n%28])
        return out
    def encode(v):
        return ''.join(chr(0xAC00+v[j]*588+v[j+1]*28+v[j+2]) for j in [0,3])
    unique = {}
    for h in sorted(valid):
        f = decode(h)
        for pos in range(6):
            for new in range([19,21,28][pos%3]):
                if new == f[pos]:
                    continue
                v = f.copy()
                v[pos] = new
                k = encode(v)
                if k not in valid or h>=k:
                    continue
                canon = [lookups[i%3][x] for i,x in enumerate(f)]
                u1,u2 = canon[pos],lookups[pos%3][new]
                h1,h2 = (h,k) if u1<u2 else (k,h)
                sig = (pos,min(u1,u2),max(u1,u2))
                anchor = tuple(canon[:pos]+canon[pos+1:])
                salt = 'context-pair-coverage-97701|'+','.join(str(x) for x in (pos,)+anchor)
                fold = int(hashlib.sha256(salt.encode()).hexdigest()[:16],16)%2
                pair = {'signature':list(sig),'anchor':list(anchor),'contexts':[h1,h2],
                        'counts':[valid[h1],valid[h2]],'weight':min(valid[h],valid[k]),'fold':fold}
                unique[(h,k)] = pair
    canon_pair = lambda p:tuple(p['contexts'])
    actual = {canon_pair(p):p for p in load('ALL_PAIRS.json')}
    expected = {canon_pair(p):p for p in unique.values()}
    assert expected == actual
    groups = defaultdict(list)
    for p in expected.values():
        groups[tuple(p['signature'])].append(p)
    repeated = sorted([s for s,ps in groups.items() if len(ps)>=4],
                      key=lambda s:(-sum(p['weight'] for p in groups[s]),s))
    selected = sorted([p for s in repeated[:64] for p in groups[s]],
                      key=lambda p:(-p['weight'],p['signature'],p['anchor'],p['contexts']))[:20000]
    assert selected == load('SELECTED_PAIRS.json')
    result = load('RESULT.json')
    covered = {h for p in selected for h in p['contexts']}
    assert result['covered_unique_events']==sum(counts[h] for h in covered)
    assert result['all_pair_cases']==len(expected)
    assert result['repeated_signatures']==len(repeated)
    fsets = [set(),set()]
    split = 0
    for report in result['signatures']:
        s = tuple(report['signature'])
        chosen = [p for p in selected if tuple(p['signature'])==s]
        ns = [sum(p['fold']==i for p in chosen) for i in [0,1]]
        assert report['fold_cases']==ns
        assert report['split_ready']==(min(ns)>=2)
        assert report['cases_all']==len(groups[s])
        assert report['weight_all']==sum(p['weight'] for p in groups[s])
        contexts = [{h for p in chosen if p['fold']==i for h in p['contexts']} for i in [0,1]]
        assert not contexts[0]&contexts[1]
        for i in [0,1]:
            fsets[i].update(contexts[i])
        split += min(ns)>=2
    assert split==result['split_ready_signatures']
    assert len(fsets[0]&fsets[1])==result['cross_signature_fold_context_overlap']
    assert all(digest(Path(p))==h for p,h in start['protected'].items())
    audit = {'status':'PASS_INDEPENDENT_COUNTS_PAIRS_SELECTION_SPLITS',
             'contexts_checked':len(counts),'pair_cases_checked':len(expected),
             'selected_cases_checked':len(selected),'signatures_checked':len(result['signatures']),
             'protected_hashes_unchanged':True,'no_main_algorithm_import':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
