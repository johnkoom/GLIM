"""Independent frozen probability formula and historical route regression."""
import json
import math
import struct
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as impl

def main():
    lock,state,raw=impl.load_common();snapshot=impl.read(impl.PARENT/'WARM_STATE.json')
    code={int(k):format(v,'058b') for k,v in lock['true_codes'].items()}
    prior=impl.read(impl.HERE/'FROZEN_REFERENCE.json');maximum=0.
    for i,(h,y) in enumerate(raw):
        yy=str(y);hh=f'{h[0]},{h[1]}';one=snapshot['one'].get(str(h[1]),{});two=snapshot['two'].get(hh,{})
        p0=snapshot['global'].get(yy,0)/(sum(snapshot['global'].values())+8)+8/(sum(snapshot['global'].values())+8)/1112065
        p1=(one.get(yy,0)+16*p0)/(sum(one.values())+16)
        den=sum(two.values())+64;own=two.get(yy,0)/den;scale=64/den;base=own+scale*p1
        p=base
        if all(c in code for c in h):
            gate=2*int(code[h[0]][47])+int(code[h[1]][42]);j=lock['warm_choice'][gate]
            if j>=0:
                a,b=lock['pairs'][j];k=2*int(code[h[0]][57-a])+int(code[h[1]][57-b])
                group=snapshot['groups']['TRUE'][j][k];hhprior=(snapshot['hh'].get(yy,0)+32*p0)/(sum(snapshot['hh'].values())+32)
                rel=(group.get(yy,0)+32*hhprior)/(sum(group.values())+32)
                logit=snapshot['odds']['TRUE'][j][k]
                w=1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))
                q=own+scale*(.75*p1+.25*rel);p=base+w*(q-base)
        maximum=max(maximum,abs(p-prior[i]))
    assert maximum<1e-12
    # Check every table and every conditional simplification against independent string bits.
    proofchecks=0
    for method in impl.METHODS:
        r=impl.Router(lock,method)
        for gate,(j,const,unknown) in enumerate(r.plan):
            if j<0:continue
            for pos,tb in enumerate(lock['pairs'][j]):
                allowed=[text for text in code.values() if int(text[57-(10,15)[pos]])==(gate//2 if pos==0 else gate%2)]
                if r.compiled and not any(p==pos for p,_,_ in unknown):
                    vals={int(t[57-tb]) for t in allowed};assert len(vals)==1
                    assert ((const//2 if pos==0 else const%2))==next(iter(vals))
                proofchecks+=len(allowed)
        for b,table in r.tables.items():assert list(table)==[int(code[c][57-b]) for c in range(0xac00,0xd7a4)]
    # Replay saved document choices; no model training or statistic updates.
    choices=impl.read(impl.PARENT/'DOCUMENT_CHOICES.json');bydoc={r['doc']:r['context_choices']['TRUE'] for r in choices}
    rows=impl.read(impl.PARENT/'PREDICTIONS.json');old=impl.read(impl.PARENT/'RESULT.json')
    hhcount=sum(all(c in code for c in e['h']) for e in rows)
    plans={doc:{m:impl.Router(lock,m,cs) for m in impl.METHODS} for doc,cs in bydoc.items()}
    checked=0;traceerr=0.
    with (impl.PARENT/'BANK_TRACE.bin').open('rb') as f:
        f.seek((old['trace_rows']-hhcount)*1024)
        for e in rows:
            h=e['h'];y=e['y']
            if not all(c in code for c in h):continue
            values=struct.unpack('<128d',f.read(1024))
            gate=2*int(code[h[0]][47])+int(code[h[1]][42]);j=bydoc[e['doc']][gate]
            a,b=lock['pairs'][j];branch=2*int(code[h[0]][57-a])+int(code[h[1]][57-b])
            for m,r in plans[e['doc']].items():
                z=r.encode([(h,y)])[0][2];assert r.route(z)==(j,branch);checked+=1
            traceerr=max(traceerr,abs(values[j]-e['probabilities']['CONTEXT_TRUE']))
        assert not f.read(1)
    assert traceerr<1e-12
    protected=impl.read(impl.HERE/'LOCK.json')
    assert all(impl.sha(p)==h for p,h in protected['protected'].items())
    assert all(impl.sha(impl.HERE/n)==h for n,h in protected['code'].items())
    out=dict(status='PASS',frozen_probabilities=len(raw),max_frozen_error=maximum,
             legal_predicate_checks=proofchecks,historical_route_checks=checked,historical_trace_predictions=hhcount,
             max_trace_error=traceerr,protected_unchanged=True)
    impl.dump('INDEPENDENT_AUDIT.json',out);print(json.dumps(out))

if __name__=='__main__':main()
