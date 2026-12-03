"""One-shot component check; explicit authorization file required by watch.py."""
import itertools
import json
import math
from pathlib import Path
from forward_reference import forward_backward, ACTIONS
from learner import Learner, features, softmax

HERE=Path(__file__).resolve().parent
A,B,C,D=42221288919400448,42221288920629248,42221288921689088,42221288921693184
HAN=frozenset((A,B,C,D))
SPACE=('U',32);EOS=('EOS',)
PARENT={A:0.2,B:0.2,C:0.2,D:0.2,SPACE:0.15,EOS:0.05}
SEQUENCES=((A,B,SPACE,A,EOS),(A,A,B,A))

def oracle_features(prefix,current=None,write=False):
    # Separate fixed-fixture implementation: binary text, not learner bit shifts.
    history=list(reversed(prefix[-2:]))
    history += [None]*(2-len(history))
    if write: history=[current]+history
    answer=[1.0]
    for atom in history:
        category=0 if atom is None else 1 if atom in HAN else 2 if atom==SPACE else 3 if atom==EOS else 4
        bits=format(atom,'058b')[::-1] if category==1 else '0'*58
        answer.extend(float(c) for c in bits)
        answer.extend(float(k==category) for k in range(5))
    return answer

def oracle_controller(rows,x):
    scores=[sum(row[j]*x[j] for j in range(len(x))) for row in rows]
    scale=max(scores)
    numerators=[math.exp(score-scale) for score in scores]
    denominator=sum(numerators)
    return [v/denominator for v in numerators]

def enumerate_paths(sequence,model):
    # Explicit operation paths, with independently calculated state/emission.
    weights=[];paths=[]
    for choices in itertools.product(range(4),repeat=len(sequence)):
        slots=[None,None];prefix=();weight=1.0
        for y,a in zip(sequence,choices):
            read=oracle_controller(model.read,oracle_features(prefix))
            write=oracle_controller(model.write,oracle_features(prefix,y,True))
            if y in HAN:
                ph=PARENT[y]/0.8
                components=[ph]+[ph if s is None else int(s==y) for s in slots]
                e=0.8*sum(r*p for r,p in zip(read,components))
            else: e=PARENT[y]
            weight*=e*write[a]
            if a==3: slots=slots[::-1]
            elif a in (1,2) and y in HAN: slots[a-1]=y
            prefix+=(y,)
        weights.append(weight);paths.append((choices,tuple(slots)))
    total=math.fsum(weights)
    counts=[{a:0.0 for a in ACTIONS} for _ in sequence]
    final={}
    for weight,(choices,slots) in zip(weights,paths):
        posterior=weight/total
        final[slots]=final.get(slots,0.0)+posterior
        for t,a in enumerate(choices): counts[t][ACTIONS[a]]+=posterior
    return total,counts,final

def callbacks(model):
    return (lambda t,p:PARENT,
            lambda t,p:softmax(model.read,features(p,HAN)),
            lambda t,p,y:softmax(model.write,features(p,HAN,y,True)))

def main():
    model=Learner(HAN)
    errors=[];responsibility_errors=[];final_errors=[];credit=[]
    for sequence in SEQUENCES:
        trace=forward_backward(sequence,HAN,*callbacks(model))
        total,counts,final=enumerate_paths(sequence,model)
        errors.append(abs(trace['log_likelihood']-math.log(total)))
        responsibility_errors.extend(abs(counts[t][a]-trace['write_responsibilities'][t][a]) for t in range(len(sequence)) for a in ACTIONS)
        final_errors.extend(abs(final.get(s,0.0)-trace['final_belief'].get(s,0.0)) for s in set(final)|set(trace['final_belief']))
        credit.extend(abs(trace['write_responsibilities'][t][a]-0.25) for t in range(len(sequence)-1) for a in ACTIONS)
    episodes=[(s,lambda t,p:PARENT) for s in SEQUENCES]
    analytic=model.loss_gradient(episodes)
    probes=(('read',0,0),('read',1,0),('read',2,60),('write',0,0),
            ('write',1,0),('write',2,0),('write',3,0),('write',1,60),
            ('read',2,11),('read',1,74),('write',1,11),('write',2,74))
    derivative_errors=[]
    for family,k,j in probes:
        rows=getattr(model,family);old=rows[k][j];h=1e-5
        rows[k][j]=old+h;plus=model.loss_gradient(episodes,False)['loss_bits_plus_penalty']
        rows[k][j]=old-h;minus=model.loss_gradient(episodes,False)['loss_bits_plus_penalty']
        rows[k][j]=old
        derivative_errors.append(abs((plus-minus)/(2*h)-analytic[family+'_gradient'][k][j]))
    swapped=Learner(HAN,orientation=-1)
    orientation_error=abs(analytic['loss_bits_plus_penalty']-swapped.loss_gradient(episodes,False)['loss_bits_plus_penalty'])
    first=forward_backward(SEQUENCES[0],HAN,*callbacks(model))
    changed=forward_backward(SEQUENCES[0][:-1]+(B,),HAN,*callbacks(model))
    prefix_error=max(abs(first['frames'][t][2]-changed['frames'][t][2]) for t in range(4))
    assert max(errors)<1e-10
    assert max(responsibility_errors)<1e-10 and max(final_errors)<1e-10
    assert max(derivative_errors)<1e-6
    assert orientation_error<1e-10 and prefix_error<1e-12
    assert max(credit)>1e-8, 'NO_EARLIER_WRITE_CREDIT_WITNESS'
    result={'verdict':'PASS_COMPONENT_CREDIT_ONLY','log_likelihood_errors':errors,
            'max_write_posterior_error':max(responsibility_errors),'max_final_state_error':max(final_errors),
            'gradient_probes':probes,'gradient_probe_errors':derivative_errors,'slot_orientation_error':orientation_error,
            'future_suffix_prefix_prediction_error':prefix_error,'earlier_write_posterior_deviation':max(credit),
            'path_count':4**5+4**4,'new_fit':False,'natural_quality':False,
            'write_rule_learned':False,'glim_exclusive_gain':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__': main()
