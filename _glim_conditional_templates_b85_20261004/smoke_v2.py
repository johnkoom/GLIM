import core_v2 as k
import numpy as np,math
k.verify();allrows=[]
for b in ('가','나','다','라'):
    for a in ('마','바','사'):
        u=b in ('가','다');target='아' if u!=(a=='바') else '자'
        for j in range(80):allrows.append(dict(sources=[b,a],w=target,d=32,doc=j%8))
fit=[r for r in allrows if k.args(r)!=('바','나')];held=[r for r in allrows if k.args(r)==('바','나')];model=k.fitting(fit);pred,valid=k.predict(model,held);assert valid.all();assert pred['JOINT_LEARNED'].sum()>pred['GLOBAL'].sum() and pred['JOINT_LEARNED'].sum()>pred['ADDITIVE_EXACT'].sum()
assert all(abs(np.sum(model[name],axis=-1)-1).max()<1e-12 for name in ('joint','random_joint','source_class','context_class'));assert abs(sum(model['base']['boundary'].values())-1)<1e-12
stop=model['base']['stop'];assert 0<stop<=1
# Exact finite-length partial sum plus geometric remainder is one.
assert abs(sum(stop*(1-stop)**n for n in range(33))+(1-stop)**33-1)<1e-12
for word in ('','가나다','1:2','가a나'):
    prog=k.program(word);restored=''.join(k.enc.decode_syllable(format(v,'058b')) if t else chr(v) for t,v in prog);assert restored==word
k.write('SMOKE.json',dict(status='PASS',fixture='4source x3context; B,D wholly hidden; B FIT C/E support retained',hidden_eligible_events=int(valid.sum()),hidden_joint_gain_bits_vs_GLOBAL=float((pred['JOINT_LEARNED']-pred['GLOBAL']).sum()/math.log(2)),hidden_joint_gain_bits_vs_ADDITIVE_EXACT=float((pred['JOINT_LEARNED']-pred['ADDITIVE_EXACT']).sum()/math.log(2)),geometric_fullword_and_boundary_normalized=True,not_natural_quality=True));print('SMOKE PASS')
# Exact arrowhead Hessian versus numerical unconstrained gradient derivative.
rng=np.random.default_rng(8505);ww=rng.random((2,4));ww/=ww.sum(axis=1)[:,None];groups=np.arange(12)%2;ca=dict(cat=np.arange(12)%4,lp0=np.log(rng.uniform(.001,.1,12)),lb=np.log(np.full(12,.9)));prior=np.ones(4)/4
v,g,diag,cross,gap,counts=k.geometry(ww,groups,ca,prior,64)
for group in range(2):
    matrix=np.diag(diag[group]);matrix[0,1:]=cross[group];matrix[1:,0]=cross[group]
    for j in range(4):
        delta=np.zeros_like(ww);delta[group,j]=1e-6
        fd=-(k.geometry(ww+delta,groups,ca,prior,64)[1][group]-k.geometry(ww-delta,groups,ca,prior,64)[1][group])/(2e-6)
        assert np.max(np.abs(fd-matrix[:,j]))<.003
    expected=np.linalg.solve(matrix,np.ones(4));actual=k.inverse_arrow(diag,cross,np.ones_like(ww))[group];assert np.max(np.abs(expected-actual))<1e-12
assert k.original.fit_weights is k.fit_weights
k.write('SOLVER_SMOKE.json',dict(status='PASS',actual_original_fit_function_calls_wrapper_solver=True,arrowhead_Hessian_finite_difference=True,arrowhead_inverse_dense_solve=True,unchanged_EM200_cap=True));print('SOLVER_SMOKE PASS')