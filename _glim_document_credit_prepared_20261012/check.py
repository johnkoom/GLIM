"""Frozen-parameter directional Credit comparison. Never fits a model."""
import hashlib
import json
import math
from pathlib import Path
from tangent import forward_tangent
from learner import features,softmax
from forward_reference import forward_backward

HERE=Path(__file__).resolve().parent
A,B,C,D=42221288919400448,42221288920629248,42221288921689088,42221288921693184
HAN=frozenset((A,B,C,D));SPACE=('U',32);EOS=('EOS',)
PARENT={A:.2,B:.2,C:.2,D:.2,SPACE:.15,EOS:.05}
SEQUENCES=((A,B,SPACE,A,EOS),
           (A,B,SPACE,C,D,A,SPACE,B,A,C,SPACE,D,A,B,SPACE,A,EOS))
DIRECTIONS=((('read',1,15,1.0),),(('write',1,15,1.0),),
            (('write',2,78,1.0),),(('write',3,0,1.0),),
            (('read',0,15,.5),('write',2,15,-.75)))

def controller(rows,x,direction,family):
    probabilities=softmax(rows,x)
    dz=[sum(v*x[j] for f,k,j,v in direction if f==family and k==row) for row in range(len(rows))]
    mean=math.fsum(p*z for p,z in zip(probabilities,dz))
    return probabilities,[p*(z-mean) for p,z in zip(probabilities,dz)]

def oracle(sequence,model):
    return forward_backward(sequence,HAN,lambda t,p:PARENT,
        lambda t,p:softmax(model['read'],features(p,HAN)),
        lambda t,p,y:softmax(model['write'],features(p,HAN,y,True)),
        state_cap=25,length_cap=17)

def backward_direction(trace,sequence,model,direction):
    answer=0.0;prefix=()
    for t,y in enumerate(sequence):
        for family,post,x in (
            ('read',trace['read_responsibilities'][t],features(prefix,HAN)),
            ('write',[trace['write_responsibilities'][t][a] for a in ('KEEP','LOAD1','LOAD2','SWAP')],features(prefix,HAN,y,True))):
            weights=softmax(model[family],x)
            for f,k,j,v in direction:
                if f==family: answer+=(weights[k]-post[k])*x[j]*v/math.log(2)
        prefix+=(y,)
    return answer

def main():
    frozen=HERE/'FROZEN_INPUT.json';original=frozen.read_bytes()
    model=json.loads(original)['FULL'];errors=[]
    for sequence in SEQUENCES:
        reference=oracle(sequence,model)
        for direction in DIRECTIONS:
            value=forward_tangent(sequence,HAN,lambda t,p:(PARENT[sequence[t]],.8),
                lambda t,p:controller(model['read'],features(p,HAN),direction,'read'),
                lambda t,p,y:controller(model['write'],features(p,HAN,y,True),direction,'write'),
                state_cap=25,event_cap=17)
            expected=backward_direction(reference,sequence,model,direction)
            h=1e-5;old=[model[f][k][j] for f,k,j,v in direction]
            try:
                for (f,k,j,v),initial in zip(direction,old): model[f][k][j]=initial+h*v
                plus=-oracle(sequence,model)['log_likelihood']/math.log(2)
                for (f,k,j,v),initial in zip(direction,old): model[f][k][j]=initial-h*v
                minus=-oracle(sequence,model)['log_likelihood']/math.log(2)
            finally:
                for (f,k,j,v),initial in zip(direction,old): model[f][k][j]=initial
            errors.append({'length':len(sequence),'direction':direction,
                'nll_error':abs(value['nll_bits']+reference['log_likelihood']/math.log(2)),
                'backward_error':abs(value['directional_derivative_bits']-expected),
                'finite_difference_error':abs(value['directional_derivative_bits']-(plus-minus)/(2*h)),
                'directional_derivative':value['directional_derivative_bits'],'truncated':value['truncated']})
    assert all(e['nll_error']<1e-10 and e['backward_error']<1e-8 and e['finite_difference_error']<1e-6 and not e['truncated'] for e in errors)
    assert any(abs(e['directional_derivative'])>1e-6 for e in errors if e['direction'][0][2]==15), 'INACTIVE_BIT_PROBES'
    assert frozen.read_bytes()==original
    (HERE/'RESULT.json').write_text(json.dumps({'verdict':'PASS_DIRECTIONAL_CREDIT_FIXED_SCOPE',
        'checks':errors,'frozen_input_sha256':hashlib.sha256(original).hexdigest(),
        'fit_runs':0,'natural_quality':False,'full_gradient_validated':False,
        'speed_advantage':False,'glim_exclusive_gain':False},indent=2),encoding='utf-8')

if __name__=='__main__': main()
