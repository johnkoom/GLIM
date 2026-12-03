import core as k
import numpy as np
k.verify();books=k.books();book=books['TRUE'];phi=k.features('TRUE');assert np.linalg.matrix_rank(phi[:8])==8
bits=[next(i for i in range(lo,hi) if len(set(map(int,(book>>np.uint64(i))&1)))==2) for lo,hi in [(0,18),(18,23),(23,33),(33,37),(37,53),(53,58)]]
signature=sum((((book>>np.uint64(bit))&1).astype(int)<<j) for j,bit in enumerate(bits));source=np.zeros(11172,dtype=int);pattern=k.pattern(source,np.arange(11172)+0xac00,book,k.MASKS);witness=None
for sig in np.unique(signature):
    ix=np.flatnonzero(signature==sig)
    different=ix[pattern[ix]!=pattern[ix[0]]]
    if len(different):witness=[int(ix[0]),int(different[0])];break
assert witness is not None
a,c=witness;assert signature[a]==signature[c] and pattern[a]!=pattern[c]
weights=np.arange(8)/7;score=phi@weights;assert score[pattern[a]]!=score[pattern[c]]
interaction=np.zeros(8);interaction[3]=1;z=phi@interaction;assert z[3]-z[1]-z[2]+z[0]==1
single=k.features('SINGLE')@np.arange(4);assert single[3]-single[1]-single[2]+single[0]==0
rng=np.random.default_rng(8302);mass=rng.random((40,9));mass/=mass.sum(axis=1)[:,None];label=rng.integers(0,9,40);weights=rng.normal(0,.1,8);value,g,h=k.objective(weights,mass,label,phi);eps=1e-5
fd=np.asarray([(k.objective(weights+eps*np.eye(8)[i],mass,label,phi)[0]-k.objective(weights-eps*np.eye(8)[i],mass,label,phi)[0])/(2*eps) for i in range(8)])
assert np.max(np.abs(fd-g))<1e-7;assert np.linalg.eigvalsh(h).min()>=k.LAMBDA-1e-10
model=k.fit(mass,label,phi);assert model['gap_nats']<=1e-8
gain=k.loggain(model,mass,label,phi);assert np.isfinite(gain).all()
for family in ('TRUE','JAMO'):
    cat=k.pattern(source,np.arange(11172)+0xac00,books[family],k.masks(family));assert np.array_equal(cat,pattern)
k.write('SMOKE.json',dict(status='PASS',basis_rank=8,B31_bits=bits,B31_indistinguishable_outputs=[chr(0xac00+a),chr(0xac00+c)],source='가',different_fullfield_patterns=[int(pattern[a]),int(pattern[c])],compound_interaction=1.,max_gradient_fd_error=float(np.max(np.abs(fd-g))),synthetic_gap_nats=model['gap_nats'],not_natural_quality=True));print('SMOKE PASS')
