"""Independent string-bit, set and counter verification of audit aggregates."""
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as source

def main():
    r=source.read(source.HERE/'RESULT.json');lock=source.read(source.ROUTE/'MODEL_LOCK.json')
    codes={n:{int(c):format(v,'058b') for c,v in lock[k].items()} for n,k in [('TRUE','true_codes'),('SHUFFLE','shuffle_codes')]}
    pairs=lock['pairs'];preds=source.read(source.ROUTE/'PREDICTIONS.json')
    choices={x['doc']:x for x in source.read(source.ROUTE/'DOCUMENT_CHOICES.json')}
    bit=lambda n,c,b:int(codes[n][c][57-b])
    verified=0
    for n in codes:
        sig={b:''.join(codes[n][c][57-b] for c in sorted(codes[n])) for p in pairs for b in p}
        key={b:min(s,s.translate(str.maketrans('01','10'))) for b,s in sig.items()}
        exact={(pos,b) for pair in pairs for pos,b in enumerate(pair)}
        canon={(pos,key[b]) for pair in pairs for pos,b in enumerate(pair)}
        assert len(exact)==r['bank'][n]['unique_position_bits'] and len(canon)==r['bank'][n]['unique_up_to_complement']
        duplicate=[]
        for a in range(64):
            for b in range(a+1,64):
                if all(key[pairs[a][p]]==key[pairs[b][p]] for p in (0,1)):duplicate.append([a,b])
        assert duplicate==r['bank'][n]['equivalent_partition_pairs']
        totals=Counter();groups=Counter();selected=set()
        for e in preds:
            h=e['h']
            if not all(c in codes[n] for c in h):continue
            gate=2*bit(n,h[0],10)+bit(n,h[1],15)
            j=choices[e['doc']]['context_choices'][n][gate];selected.add(j)
            req=[(0,10),(1,15)]
            if j>=0:req.extend(enumerate(pairs[j]))
            independent=sum(1 for idx,x in enumerate(req) if x not in req[:idx])
            totals['events']+=1;totals['naive_gate_and_selected_extractions']+=len(req)
            totals['unique_extractions']+=independent;totals['reused_extractions']+=len(req)-independent
            totals['unique_up_to_complement']+=len({(p,key[b]) for p,b in req})
            totals['events_with_reuse']+=independent<len(req)
            groups[f'{gate}:{j}']+=1;verified+=1
        assert all(r['inference_path'][n][k]==v for k,v in totals.items())
        assert sorted(selected)==r['selected'][n]
        assert groups=={k:v['events'] for k,v in r['by_gate'][n].items()}
    for row in r['selected_shared_marginals']:
        for sn,facts in row['states'].items():
            state=source.read(source.ROUTE/f'{sn}_STATE.json')
            a,b=row['candidates'];groups=state['groups'][row['representation']]
            position,bitno=row['shared']
            assert pairs[a][position]==pairs[b][position]==bitno
            for v in (0,1):
                indices=[k for k in range(4) if int(format(k,'02b')[position])==v]
                x={y:sum(groups[a][k].get(y,0) for k in indices) for y in set().union(*(groups[a][k] for k in indices))}
                y={z:sum(groups[b][k].get(z,0) for k in indices) for z in set().union(*(groups[b][k] for k in indices))}
                assert x==y
            assert (groups[a]==groups[b])==facts['joint_cells_identical']
    protected=source.read(source.HERE/'LOCK.json')
    assert all(source.sha(p)==v for p,v in protected['protected'].items())
    assert all(source.sha(source.HERE/p)==v for p,v in protected['code'].items())
    out=dict(status='PASS',independent_event_counts=verified,bank_partition_aliases_verified=True,marginal_checks_verified=True,
             protected_unchanged=True,new_training=False)
    source.dump('INDEPENDENT_AUDIT.json',out)
    print(json.dumps(out))

if __name__=='__main__':main()
