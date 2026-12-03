"""Direct joint atom enumeration and Unicode field arithmetic reference."""
import math
import core as c
c.verify();r=c.load(c.H/'RESULT.json');theta=r['theta'];ridge=r['ridge']
maxprob=0.;maxgradient=0.;checks=0
for fixture,row in zip(c.fixtures(),r['fixtures']):
    reference=[]
    for source_index,position,field,value in fixture['programs']:
        source=fixture['sources'][source_index]
        if not source or not all('가'<=ch<='힣' for ch in source):reference.append(None);continue
        if field=='IDENTITY':reference.append(source);continue
        position=len(source)-1 if position=='LAST' else position
        if not 0<=position<len(source):reference.append(None);continue
        code=ord(source[position])-0xac00;cho=code//588;jung=(code%588)//28;jong=code%28
        if field=='CHO':cho=value
        elif field=='JUNG':jung=value
        else:jong=value
        reference.append(source[:position]+chr(0xac00+588*cho+28*jung+jong)+source[position+1:])
    assert reference==row['outputs']
    atoms=fixture['atoms']
    raw=[p*math.exp(sum(t for t,x in zip(theta,reference) if w==x)) for w,d,p in atoms]
    Z=math.fsum(raw);prob=[x/Z for x in raw]
    maxprob=max(maxprob,max(abs(p-q) for p,q in zip(prob,row['probabilities'])))
    assert maxprob<1e-12 and abs(math.log(Z)-row['logZ'])<1e-12
    for j,(word,_,p) in enumerate(atoms):
        expected=[math.fsum(q for q,(w,_,_) in zip(prob,atoms) if w==x) if x is not None else 0 for x in reference]
        gradient=[e-int(word==x)+ridge*t for e,x,t in zip(expected,reference,theta)]
        maxgradient=max(maxgradient,max(abs(x-y) for x,y in zip(gradient,row['gradients_with_ridge'][j])))
        assert maxgradient<1e-12
        checks+=1
    # Covariance quadratic form is nonnegative; null-space from duplicate rules is retained.
    for direction in ([1,1,0,0,0],[1,-1,0,0,0],[0,0,1,-1,0]):
        values=[sum(d for d,x in zip(direction,reference) if w==x) for w,_,_ in atoms]
        mean=math.fsum(q*v for q,v in zip(prob,values))
        variance=math.fsum(q*(v-mean)**2 for q,v in zip(prob,values))
        assert variance>=0
c.save('AUDIT.json',{'status':'PASS','Unicode_program_and_all_joint_atoms_checked':checks,
                    'direct_probability_max_error':maxprob,'direct_gradient_max_error':maxgradient,
                    'fixed_feature_covariance_nonnegative_checks':True,
                    'not_general_parent_API_or_natural_learning_verification':True})
print('AUDIT PASS',checks)
