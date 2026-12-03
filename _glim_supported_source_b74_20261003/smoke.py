import core as k
import numpy as np,itertools,json
k.verify();p=np.asarray([.8,.15,.05]);cases=0;maximum=0.
for _field in range(3):
    for pattern in itertools.product((0,1),repeat=3):
        for rates in itertools.product(k.GRID,repeat=2):
            for order in (0,1):
                u=rates[0]*(pattern[1]==0);v=rates[1]*(pattern[2]==0);A=np.asarray([[1-u,u,0],[u,1-u,0],[0,0,1]]);B=np.asarray([[1,0,0],[0,1-v,v],[0,v,1-v]]);q=(B@A if order==0 else A@B)@p;maximum=max(maximum,abs(q.sum()-1));assert np.all(q>0) and abs(q.sum()-1)<1e-12;cases+=1
k.write('SMOKE.json',dict(status='PASS',samegate_symmetric_SWAP_cases=cases,max_mass_error=maximum));print(json.dumps(dict(status='PASS',samegate_SWAP_cases=cases)))
