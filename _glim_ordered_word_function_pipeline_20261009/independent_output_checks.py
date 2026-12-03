"""Prepared independent finite-difference and mass checks; not auto-executed.

Fixtures concern emission algebra, not Hangul relation quality. No corpus I/O.
"""
import math

def scalar_vector(row,source,context,counts,theta):
    # Independent indexing; direct exp with tiny fixture coefficients only.
    n=sum(counts);scores=[]
    for c in range(19):
        score=math.log((counts[c]+64*row['prior_c_vector'][c])/(n+64))
        if c!=18:
            score+=theta[c]
            if source!=3:score+=theta[18+18*source+c]
            if context!=3:score+=theta[72+18*context+c]
        scores.append(math.exp(score))
    total=math.fsum(scores)
    return [x/total for x in scores]

def scalar_objective(events,counts,theta,ridge):
    losses=[]
    for row,s,t in events:
        vector=scalar_vector(row,s,t,counts,theta)
        mixture=(row['lexical_probability']+row['han_mass']*row['tail']*vector[row['c']])/2
        losses.append(-math.log(mixture))
    return math.fsum(losses)+ridge/2*math.fsum(x*x for x in theta)

def check():
    import additive as candidate
    from core import probability as count_probability
    prior=[(c+1)/190 for c in range(19)];counts=[1+(c%5) for c in range(19)]
    events=[]
    for i,(source,context,cho) in enumerate(((0,0,0),(1,3,18),(3,2,7),(2,1,11))):
        row={'c':cho,'prior_c_vector':prior,'prior_c':prior[cho],
             'lexical_probability':.3*prior[cho],'han_mass':.3,'tail':1.,'fixed_probability':.1}
        events.append((row,source,context))
    theta=[((k%7)-3)*.013 for k in range(candidate.PARAMETERS)]
    objective=candidate.prepared_objective(events,counts)
    observed,gradient=objective(theta)
    assert abs(observed-scalar_objective(events,counts,theta,candidate.RIDGE))<1e-11
    step=1e-5;errors=[]
    for k in range(len(theta)):
        plus=theta.copy();minus=theta.copy();plus[k]+=step;minus[k]-=step
        finite=(scalar_objective(events,counts,plus,candidate.RIDGE)-scalar_objective(events,counts,minus,candidate.RIDGE))/(2*step)
        errors.append(abs(float(gradient[k])-finite))
    assert max(errors)<2e-8,'MIXTURE_NLL_GRADIENT'
    zeros=[0.]*candidate.PARAMETERS;zero_error=0.;normalization_error=0.
    for row,s,t in events:
        q=4*t+s
        model={'counts':counts,'coefficients':zeros}
        zero_error=max(zero_error,abs(candidate.probability(row,q,model)-count_probability(row,counts)))
        vector=candidate.probabilities(row,s,t,counts,theta)
        reference=scalar_vector(row,s,t,counts,theta)
        assert max(abs(x-y) for x,y in zip(vector,reference))<1e-13
        assert max(abs(x-y) for x,y in zip(candidate.probabilities(row,s,t,counts,zeros),candidate.baseline_vector(row,counts)))<1e-13
        masses=[(.3*prior[c]+.3*vector[c])/2 for c in range(19)]
        normalization_error=max(normalization_error,abs(math.fsum(masses)-.3))
    assert zero_error<1e-13 and normalization_error<1e-13
    return {'fixture_events':4,'gradient_coordinates':len(theta),'max_gradient_error':max(errors),
            'zero_head_error':zero_error,'abstract_Han_mass_error':normalization_error,
            'natural_rows':0,'learner_fits':0,'natural_quality_proved':False,
            'independent_parent_fit_checked':False,'complete_raw_alphabet_checked':False}
