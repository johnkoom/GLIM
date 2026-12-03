import core as k
import numpy as np
k.verify();books=k.old.books();ref=k.read(k.B83/'MODEL.json');modal=ref['modal_source_glyph'];weights=np.asarray(ref['models']['STATIC']['weights']);static=k.static_class(books['TRUE'],modal)
y=np.r_[np.arange(11172,dtype=np.uint64)+0xac00,np.array([32,k.old.EOS],np.uint64)];t=k.old.b.o.Table(np.zeros(len(y),np.uint64),y);tables={name:t for name in ('U','c1','c2','u','RECENT')};data={name:np.zeros(3,np.uint64) for name in ('q','c1','c2','u','b')};sources=np.asarray([modal,0,11171]);route=dict(beta=np.ones(3),target=np.full((3,8),-1),mass=np.zeros((3,8)));maximum=0.;diag_error=0.;false_independence=0.
for codec,book in books.items():
    compiled=k.compile_joint(tables,book,k.old.masks(codec),static);joint,other,worst=k.joint_groups(data,np.arange(3),sources,[tables,tables],[compiled,compiled],[],False,route,book,k.old.masks(codec),static)
    for at in range(3):
        rows=np.full(11172,at,dtype=int);p=k.old.b.predict(data,rows,np.arange(11172,dtype=np.uint64)+0xac00,tables);dy=k.old.pattern(np.full(11172,sources[at]),np.arange(11172)+0xac00,book,k.old.masks(codec));dense=np.bincount(static*8+dy,weights=p,minlength=64).reshape(8,8)
        err=float(np.max(np.abs(dense-joint[at])));maximum=max(maximum,err);assert err<3e-12
    calibrated,norm,sm,dm=k.calibrate(joint,other,weights);assert np.max(np.abs(calibrated.sum(axis=1)-1))<3e-12
    if codec in ('TRUE','JAMO'):
        off=joint[0].copy();np.fill_diagonal(off,0);diag_error=max(diag_error,float(off.max()));assert off.max()<3e-12
        outer=np.outer(joint[0].sum(axis=1),joint[0].sum(axis=0));np.fill_diagonal(outer,0);false_independence=max(false_independence,float(outer.max()));assert outer.max()>1e-5
phi=k.feature('TRUE');rng=np.random.default_rng(8402);mass=rng.random((40,9));mass/=mass.sum(axis=1)[:,None];label=rng.integers(0,9,40);w=rng.normal(0,.1,8);v,g,h=k.old.objective(w,mass,label,phi);eps=1e-5
fd=np.array([(k.old.objective(w+eps*np.eye(8)[i],mass,label,phi)[0]-k.old.objective(w-eps*np.eye(8)[i],mass,label,phi)[0])/(2*eps) for i in range(8)]);assert np.max(np.abs(fd-g))<1e-7
k.write('SMOKE.json',dict(status='PASS',three_full_codecs_dense_joint_mass_error=maximum,same_source_static_offdiagonal_mass=diag_error,false_marginal_product_impossible_mass=false_independence,finite_difference_gradient_error=float(np.max(np.abs(fd-g))),no_natural_fit_or_EVAL=True));print('SMOKE PASS')
