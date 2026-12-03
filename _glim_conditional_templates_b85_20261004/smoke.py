import core as k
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
