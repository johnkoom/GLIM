import math
import core as c
c.verify()
theta=[.2,-.1,.35,-.4,0.]
rows=[];maxnorm=0.;maxzero=0.;maxfd=0.;wrong_marginal_counterexample=0.
for i,fixture in enumerate(c.fixtures()):
    out,native=c.outputs(fixture['sources'],fixture['programs'])
    prepared=c.prepare(fixture['atoms'],out)
    probs=[math.exp(c.logprob(w,d,p,theta,prepared)) for w,d,p in fixture['atoms']]
    error=abs(math.fsum(probs)-1);maxnorm=max(maxnorm,error);assert error<1e-12
    zero=[math.exp(c.logprob(w,d,p,[0.]*5,prepared)) for w,d,p in fixture['atoms']]
    maxzero=max(maxzero,max(abs(q-p) for q,(_,_,p) in zip(zero,fixture['atoms'])));assert maxzero<1e-12
    gradients=[]
    for w,d,p in fixture['atoms']:
        value,gradient=c.nll_gradient(w,p,theta,prepared,.7)
        assert abs(value-(-c.logprob(w,d,p,theta,prepared)+.35*sum(x*x for x in theta)))<1e-12
        for j in range(5):
            hi=theta.copy();lo=theta.copy();hi[j]+=1e-5;lo[j]-=1e-5
            fd=(c.nll_gradient(w,p,hi,prepared,.7)[0]-c.nll_gradient(w,p,lo,prepared,.7)[0])/2e-5
            maxfd=max(maxfd,abs(fd-gradient[j]));assert maxfd<1e-6
        gradients.append(gradient)
    if i==0:
        # Error: use one observed boundary atom as word marginal.
        bad={'outputs':out,'marginal':dict(prepared['marginal']),'rest':prepared['rest']}
        bad['marginal']['가나']=.13
        badsum=math.fsum(math.exp(c.logprob(w,d,p,theta,bad)) for w,d,p in fixture['atoms'])
        wrong_marginal_counterexample=abs(badsum-1);assert wrong_marginal_counterexample>.01
        assert out[0]==out[1]=='가나' and out[2]=='라나' and out[3]=='가낙' and out[4] is None
    if i==1: assert out[:4]==['다마','다마','라마','다막']
    if i==2:
        assert all(x is None for x in out)
        assert c.nll_gradient('abc',.13,theta,prepared,0)[1]==[0.]*5
    rows.append({'source':fixture['sources'],'outputs':out,'native_outputs':native,
                 'parent_atoms':fixture['atoms'],'probabilities':probs,'gradients_with_ridge':gradients,
                 'logZ':c.lognormalizer(theta,prepared),'normalization_error':error})
result={'status':'PASS_DYNAMIC_WORD_TILT_COMPONENT','theta':theta,'ridge':.7,'fixtures':rows,
        'normalization_max_error':maxnorm,'theta_zero_max_error':maxzero,'gradient_finite_difference_max_error':maxfd,
        'wrong_point_for_word_marginal_normalization_error':wrong_marginal_counterexample,
        'program_list_and_position_roles_supplied':True,'natural_parent_API_connected':False,
        'natural_rule_selection_or_training':False,'natural_quality_or_total_cost_claim':False,
        'not_new_algorithm_or_stage2_completion':True,'goal_active':True,'stage2_percent':83}
c.save('RESULT.json',result)
print(result['status'], 'gradient error', maxfd)
