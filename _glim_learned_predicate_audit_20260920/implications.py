"""Exact legal-alphabet implications; no learned statistics are merged."""
import json
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as src

def main():
    lock=src.read(src.ROUTE/'MODEL_LOCK.json');pairs=lock['pairs']
    selections={r['doc']:r['context_choices'] for r in src.read(src.ROUTE/'DOCUMENT_CHOICES.json')}
    records=src.read(src.ROUTE/'PREDICTIONS.json')
    result={};checks=0
    for rep,field in [('TRUE','true_codes'),('SHUFFLE','shuffle_codes')]:
        codes={int(c):v for c,v in lock[field].items()}
        raw={c:format(v,'058b') for c,v in codes.items()}
        table={}
        candidates=sorted({j for s in selections.values() for j in s[rep] if j>=0})
        for gate in range(4):
            for j in candidates:
                entry=[]
                for pos in (0,1):
                    gb=pairs[0][pos];value=gate//2 if pos==0 else gate%2;tb=pairs[j][pos]
                    pool=[c for c,v in codes.items() if (v>>gb)&1==value]
                    support=Counter((codes[c]>>tb)&1 for c in pool)
                    got=next(iter(support)) if len(support)==1 else None
                    # Independent character-string bit reference, no shift or integer mask.
                    check={int(text[57-tb]) for text in raw.values() if int(text[57-gb])==value}
                    assert set(support)==check
                    entry.append(dict(position=pos,gate_bit=gb,gate_value=value,target_bit=tb,
                           implied=got,allowed_characters=len(pool),counts=dict(support),
                           witnesses={str(v):chr(next(c for c in pool if (codes[c]>>tb)&1==v)) for v in support}))
                    checks+=1
                table[f'{gate}:{j}']=entry
        stats=Counter();paths={}
        for e in records:
            h=e['h']
            if not all(c in codes for c in h):continue
            gate=src.address(h,pairs[0],codes);j=selections[e['doc']][rep][gate]
            if j<0:continue
            key=f'{gate}:{j}';entry=table[key];bits=[]
            for info in entry:
                pos=info['position'];actual=(codes[h[pos]]>>info['target_bit'])&1
                bits.append(info['implied'] if info['implied'] is not None else actual)
            assert 2*bits[0]+bits[1]==src.address(h,pairs[j],codes)
            required=sum(v['implied'] is None for v in entry)
            stats['events']+=1;stats['naive_extractions']+=4;stats['implied_extractions']+=2+required
            stats['saved']+=2-required
            row=paths.setdefault(key,dict(events=0,extra_checks=required,pair=pairs[j],proof=entry))
            row['events']+=1
        stats['saved_fraction']=stats['saved']/stats['naive_extractions']
        result[rep]=dict(totals=stats,paths=paths)
    original=src.read(src.HERE/'LOCK.json')
    assert all(src.sha(p)==v for p,v in original['protected'].items())
    src.dump('IMPLICATION_RESULT.json',dict(status='PASS_EXACT_COMPILATION_COUNTS_ONLY',representations=result,
                 independent_legal_implication_checks=checks,
                 source_hashes={n:src.sha(src.HERE/n) for n in ('implications.py','IMPLICATION_CONTRACT.md')},
                 protected_unchanged=True))
    print(json.dumps({r:v['totals'] for r,v in result.items()},ensure_ascii=False))

if __name__=='__main__':main()
