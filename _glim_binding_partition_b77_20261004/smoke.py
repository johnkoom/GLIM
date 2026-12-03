import itertools,math
import numpy as np
import core as c
# Finite normalized word/boundary fixture, duplicates and missing actions included.
words=['','가','나','가나'];ends=[32,c.EOS];base={(w,d):1/8 for w in words for d in ends};boundary={32:.7,c.EOS:.3}
for hist in [[],['가'],['가','가','나']]:
    theta=np.asarray([.2]+[.1]*8);valid=np.asarray([True]*len(hist)+[False]*(8-len(hist)));total=0
    for w,d in base:
        q=(theta[0]+theta[1:][~valid].sum())*base[w,d]+boundary[d]*sum(theta[j+1] for j,x in enumerate(hist) if x==w)
        assert q>0;total+=q
    assert abs(total-1)<1e-14
    # Bayes prefix evidence telescopes to full-word mixture.
    for target,d in base:
        event=(target,d)
        def mass(prefix):
            return sum((theta[0]+theta[1:][~valid].sum())*p for (w,e),p in base.items() if (w+'|'+str(e)).startswith(prefix))+sum(theta[j+1]*boundary[e] for j,w in enumerate(hist) for e in ends if (w+'|'+str(e)).startswith(prefix))
        s=target+'|'+str(d);acc=1.
        for n in range(1,len(s)+1):acc*=mass(s[:n])/mass(s[:n-1])
        q=(theta[0]+theta[1:][~valid].sum())*base[target,d]+boundary[d]*sum(theta[j+1] for j,x in enumerate(hist) if x==target)
        assert abs(acc-q)<1e-14
assert c.rgs(['u','A','v','B','u','Q'])==c.rgs(['u','C','v','D','u','R'])==(0,1,2,3,0,4)
rng=np.random.default_rng(7701);L=np.log(rng.uniform(.001,1,(80,9)))
p=c.globalfit(L);keys=[tuple([i%4]) for i in range(80)];uk,w=c.localfit(L,keys,p)
assert np.allclose(w.sum(axis=1),1) and np.all(w>0)
c.save('SMOKE.json',dict(status='PASS',finite_mass=True,duplicate_sum=True,prefix_bayes=True,RGS_query_ambiguity=True))
print('SMOKE PASS')
