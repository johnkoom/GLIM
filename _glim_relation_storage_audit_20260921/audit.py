"""Independent JSON rows, rational distributions and string-bit supports."""
import json
import sys
from collections import defaultdict,Counter
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as x

def group(vs):
    d=defaultdict(list)
    for i,v in enumerate(vs):d[v].append(i)
    return sorted(sorted(g) for g in d.values() if len(g)>1)
def main():
    result=x.read(x.HERE/'RESULT.json');duplicates=x.read(x.HERE/'DUPLICATES.json');lock=x.read(x.PARENT/'MODEL_LOCK.json')
    checked=0
    for name,ck in [('TRUE','true_codes'),('SHUFFLE','shuffle_codes')]:
        text={int(c):format(v,'058b') for c,v in lock[ck].items()}
        supports=[]
        for a,b in lock['pairs']:
            for branch in range(4):
                mask=format(branch,'02b')
                supports.append(tuple(frozenset(c for c,s in text.items() if s[57-bit]==mask[pos]) for pos,bit in enumerate((a,b))))
        for snap in ('WARM','FINAL'):
            state=x.read(x.PARENT/f'{snap}_STATE.json');rows=[r for g in state['groups'][name] for r in g]
            keys=[json.dumps(r,sort_keys=True,separators=(',',':')) for r in rows]
            norm=[tuple(sorted((y,Fraction(v,sum(r.values()))) for y,v in r.items())) for r in rows]
            odds=[v for g in state['odds'][name] for v in g];weight=[x.reader.sigmoid(v) for v in odds]
            target=duplicates[name][snap]
            assert group(keys)==target['count_duplicates']
            assert group(norm)==target['empirical_duplicates']
            assert group(list(zip(keys,weight)))==target['frozen_state_duplicates']
            assert group(list(zip(keys,odds,supports)))==target['persistent_state_duplicates']
            assert group(supports)==target['support_duplicates']
            stats=result['snapshots'][name][snap]
            assert sum(map(len,rows))==stats['cells'] and len(set(keys))==stats['distinct_count_rows']
            checked+=len(rows)
        del supports
    text={int(c):format(v,'058b') for c,v in lock['true_codes'].items()};reachable=set()
    for gate,j in enumerate(lock['warm_choice']):
        mask=format(gate,'02b');vals=[]
        for pos,b in enumerate(lock['pairs'][j]):
            vals.append({s[57-b] for s in text.values() if s[57-(10,15)[pos]]==mask[pos]})
        for a in vals[0]:
            for b in vals[1]:reachable.add(4*j+int(a+b,2))
    assert sorted(reachable)==result['frozen_reachability']['legal_reachable_ids']
    protected=x.read(x.HERE/'LOCK.json')
    assert all(x.sha(p)==h for p,h in protected['protected'].items())
    assert all(x.sha(x.HERE/n)==h for n,h in protected['code'].items())
    out=dict(status='PASS',independent_distribution_rows=checked,full_alphabet_supports=True,
             frozen_reachability=True,protected_unchanged=True)
    x.dump('INDEPENDENT_AUDIT.json',out);print(json.dumps(out))
if __name__=='__main__':main()
