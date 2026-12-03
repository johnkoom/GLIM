"""Prepared learning diagnostic. No execution or optimization on import."""
import json
import hashlib
import math
from pathlib import Path
from learner import Learner, features, softmax
from forward_reference import forward_backward

HERE=Path(__file__).resolve().parent
A,B,C,D=42221288919400448,42221288920629248,42221288921689088,42221288921693184
HAN=frozenset((A,B,C,D)); SPACE=('U',32); EOS=('EOS',)
PARENT={A:.2,B:.2,C:.2,D:.2,SPACE:.15,EOS:.05}
# Exposed synthetic development fixtures, never natural or independent LM evidence.
TRAIN=((A,B,SPACE,A,EOS),(B,A,SPACE,B,EOS),(A,A,B,A,EOS),(B,B,A,B,EOS))
CHECK=((C,D,SPACE,C,EOS),(D,C,SPACE,D,EOS),(C,C,D,C,EOS),(D,D,C,D,EOS))

class ReadOnly(Learner):
    def loss_gradient(self,episodes,gradient=True):
        result=super().loss_gradient(episodes,gradient)
        if gradient:
            result['write_gradient']=[[0.0]*190 for _ in range(4)]
        return result

def score(model,sequences):
    return -sum(forward_backward(s,HAN,lambda t,p:PARENT,
        lambda t,p:softmax(model.read,features(p,HAN)),
        lambda t,p,y:softmax(model.write,features(p,HAN,y,True)))['log_likelihood']
        for s in sequences)/math.log(2)

def recency_score(sequences,weights):
    loss=0.0
    for sequence in sequences:
        history=[]
        for y in sequence:
            q=PARENT[y]
            if y in HAN:
                routes=[q/.8]+[(q/.8 if len(history)<k else float(history[-k]==y)) for k in (1,2)]
                q=.8*sum(w*r for w,r in zip(weights,routes))
            loss-=math.log2(q)
            if y in HAN: history.append(y)
    return loss

def frozen_bytes(full,read_only,best):
    return json.dumps({'FULL':{'read':full.read,'write':full.write},
                      'READ_ONLY_UNIFORM_WRITE':{'read':read_only.read,'write':read_only.write},
                      'recency_weights':best},sort_keys=True,allow_nan=False).encode('utf-8')

def main():
    if not (HERE/'START.json').exists(): raise RuntimeError('SUPERVISOR_REQUIRED')
    episodes=[(s,lambda t,p:PARENT) for s in TRAIN]
    full=Learner(HAN); read_only=ReadOnly(HAN)
    full_fit=full.fit(episodes,16)
    read_fit=read_only.fit(episodes,16)
    grid=[(i/16,j/16,(16-i-j)/16) for i in range(1,17) for j in range(17-i)]
    best=min(grid,key=lambda w:(recency_score(TRAIN,w),w))
    snapshot=frozen_bytes(full,read_only,best)
    (HERE/'FROZEN_MODELS.json').write_bytes(snapshot)
    frozen_hash=hashlib.sha256(snapshot).hexdigest()
    models={'FULL':{'train':score(full,TRAIN),'check':score(full,CHECK)},
            'READ_ONLY_UNIFORM_WRITE':{'train':score(read_only,TRAIN),'check':score(read_only,CHECK)},
            'TRAIN_SELECTED_RECENCY':{'train':recency_score(TRAIN,best),'check':recency_score(CHECK,best)},
            'PARENT':{'train':recency_score(TRAIN,(1,0,0)),'check':recency_score(CHECK,(1,0,0))}}
    # No selection, tuning, or fitting on CHECK.
    gain=models['READ_ONLY_UNIFORM_WRITE']['check']-models['FULL']['check']
    beats_recency=models['TRAIN_SELECTED_RECENCY']['check']-models['FULL']['check']
    finite=all(math.isfinite(v) for row in models.values() for v in row.values())
    if not finite: raise RuntimeError('NONFINITE_SCORE_IMPLEMENTATION_ERROR')
    if frozen_bytes(full,read_only,best)!=snapshot:
        raise RuntimeError('MODEL_MUTATED_DURING_SCORING')
    if hashlib.sha256((HERE/'FROZEN_MODELS.json').read_bytes()).hexdigest()!=frozen_hash:
        raise RuntimeError('FROZEN_MODEL_FILE_CHANGED')
    trained=full.loss_gradient(episodes,False)['loss_bits_plus_penalty']<full_fit['history'][0]['loss']-1e-6
    verdict=('LIMITED_SYNTHETIC_WRITE_SIGNAL' if trained and gain>.01 and beats_recency>.01
             else 'NO_WRITE_ADVANTAGE_IN_REGISTERED_FIXTURES')
    result={'verdict':verdict,'whole_sequence_bits':models,'events_per_split':20,
            'model_frozen_before_check':True,'frozen_models_sha256':frozen_hash,
            'full_fit':full_fit,'read_only_fit':read_fit,'recency_weights':best,'recency_candidates':len(grid),
            'write_gain_over_read_only_bits':gain,'gain_over_recency_bits':beats_recency,
            'nonzero_write_parameters':sum(v!=0 for row in full.write for v in row),
            'natural_quality':False,'glim_exclusive_gain':False,'independent_lm_test':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__': main()
