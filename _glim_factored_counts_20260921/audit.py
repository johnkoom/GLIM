"""Independent raw-event Counters and full histogram reconstruction."""
import json
import math
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as x

def main():
    lock=x.read(x.PARENT/'MODEL_LOCK.json');warm,test,raw=x.inputs(lock)
    keys=sorted({(i,b) for p in lock['pairs'] for i,b in enumerate(p)})
    idx={k:i for i,k in enumerate(keys)};code={int(c):format(v,'058b') for c,v in lock['true_codes'].items()}
    n=Counter();m=[Counter() for _ in keys];j=[Counter() for _ in lock['pairs']];write=0;cells=0
    for stage,data in zip(('WARM','FINAL'),(warm,test)):
        for h,y in data:
            fv=[int(code[h[p]][57-b]) for p,b in keys];n[y]+=1;write+=1
            for i,v in enumerate(fv):
                if v:m[i][y]+=1;write+=1
            for k,(a,b) in enumerate(lock['pairs']):
                if code[h[0]][57-a]=='1' and code[h[1]][57-b]=='1':j[k][y]+=1;write+=1
        saved=x.read(x.HERE/f'{stage}_FACTORED.json');parent=x.read(x.PARENT/f'{stage}_STATE.json')
        cv=lambda d:{str(k):v for k,v in d.items()}
        assert cv(n)==saved['N'] and [cv(d) for d in m]==saved['M'] and [cv(d) for d in j]==saved['J']
        for k,(a,b) in enumerate(lock['pairs']):
            left,right=m[idx[0,a]],m[idx[1,b]];joint=j[k]
            for y in set(n)|{-999}:
                # Start with intersections, recover disjoint row masses explicitly.
                both=joint[y];left_only=left[y]-both;right_only=right[y]-both
                neither=n[y]-sum((both,left_only,right_only))
                got=(neither,right_only,left_only,both)
                expected=tuple(parent['groups']['TRUE'][k][g].get(str(y),0) for g in range(4))
                assert got==expected and min(got)>=0;cells+=4
        assert write==x.read(x.HERE/'RESULT.json')['snapshots'][stage]['FACTORED']['cumulative_count_writes']
    # Recover frozen probabilities via an alternate expression, direct counts already independently checked.
    lk,st,rawtest=x.reader.load_common();router=x.reader.Router(lk,'TRUE_DIRECT')
    reference=x.read(x.PREV/'FROZEN_REFERENCE.json');maxerr=0.
    for i,(h,y,z) in enumerate(router.encode(rawtest)):
        k,g=router.route(z)
        p0=st.c0.get(y,0)/(st.n0+8)+8/(st.n0+8)/1112065
        p1=st.c1.get(h[1],{}).get(y,0)/(st.n1.get(h[1],0)+16)+16/(st.n1.get(h[1],0)+16)*p0
        own=st.c2.get(h,{}).get(y,0)/(st.n2.get(h,0)+64);scale=64/(st.n2.get(h,0)+64)
        p=own+scale*p1
        if k>=0:
            prior=st.hh.get(y,0)/(st.nh+32)+32/(st.nh+32)*p0
            rel=st.groups[k][g].get(y,0)/(st.totals[k][g]+32)+32/(st.totals[k][g]+32)*prior
            q=own+scale*(.75*p1+.25*rel);p+=st.weights[k][g]*(q-p)
        maxerr=max(maxerr,abs(p-reference[i]))
    assert maxerr<1e-12
    protected=x.read(x.HERE/'LOCK.json');assert all(x.sha(p)==h for p,h in protected['protected'].items())
    assert all(x.sha(x.HERE/n)==h for n,h in protected['code'].items())
    out=dict(status='PASS',independently_reconstructed_cells=cells,count_writes=write,
             frozen_probability_checks=len(reference),max_probability_error=maxerr,protected_unchanged=True)
    x.dump('INDEPENDENT_AUDIT.json',out);print(json.dumps(out))

if __name__=='__main__':main()
