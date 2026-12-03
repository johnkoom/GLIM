"""Exact-scope content-sensitive transition, path and derivative diagnostic."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import json,math
from pathlib import Path
import numpy as np
from routes import FieldCodec,LegalRoutes
from relation_write import RelationWriteObjective,write_distribution

HERE=Path(__file__).resolve().parent

def main():
    codec=FieldCodec(json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8')))
    patterns=sorted({value&((1<<23)-1) for value in codec.codes})
    i,j,k=next((i,j,k) for k in range(28) for i in range(28) for j in range(i+1,28)
               if i!=k and j!=k and (patterns[i]^patterns[k]).bit_count()!=(patterns[j]^patterns[k]).bit_count())
    representatives={}
    for scalar in range(0xAC00,0xD7A4):representatives.setdefault(codec.source(scalar),scalar)
    counts=[{} for _ in range(28)]
    counts[i]={representatives[i]:11};counts[j]={representatives[j]:9}
    legal=LegalRoutes(codec,counts);M=1112065;prior=(1/M,11172/M,588/M,28/M)
    model=RelationWriteObjective(patterns)
    posterior=np.zeros(29);posterior[0]=.1;posterior[i+1]=.4;posterior[j+1]=.3;posterior[k+1]=.2
    eta=np.full(29,.5);equal_only=eta.copy();equal_only[k+1]=.93
    equality_error=float(np.max(np.abs(write_distribution(posterior,k+1,eta)-write_distribution(posterior,k+1,equal_only))))
    features=model.features(k);eta_relation=1/(1+np.exp(-features@np.asarray([0.,.9])))
    global_next=write_distribution(posterior,k+1,eta);relation_next=write_distribution(posterior,k+1,eta_relation)
    transition_difference=float(np.max(np.abs(global_next-relation_next)))
    old_ratio=global_next[i+1]/global_next[j+1];new_ratio=relation_next[i+1]/relation_next[j+1]
    next_routes=np.asarray(legal.evaluate(representatives[i],prior));next_emission=.35*prior[0]+.65*next_routes
    next_probability_difference=abs(float(global_next@next_emission-relation_next@next_emission))
    def make(sequence):
        return [{'symbol':y,'jong':codec.source(y),'parent':prior[0],'routes':legal.evaluate(y,prior),
                 'rho':.35,'write_logit':.2} for y in sequence]
    episodes=[make([representatives[i],representatives[j],32,representatives[k],representatives[i],0x110000]),
              make([representatives[j],representatives[i],representatives[k],32,representatives[j],0x110000])]
    def enumerate_paths(points,theta):
        paths=[(0,1.)]
        for point in points:
            expanded=[];target=point['jong']
            for state,weight in paths:
                e=point['rho']*point['parent']+(1-point['rho'])*point['routes'][state]
                weight*=e
                if target is None:expanded.append((state,weight));continue
                # Independent bit-string comparison for the relation feature.
                distance=0. if state==0 else sum(a!=b for a,b in zip(format(patterns[state-1],'023b'),format(patterns[target],'023b')))/23
                value=point['write_logit']+theta[0]*(state==0)+theta[1]*distance
                eta=1/(1+math.exp(-value))
                expanded.extend(((state,weight*(1-eta)),(target+1,weight*eta)))
            paths=expanded
        return -math.log2(math.fsum(weight for _,weight in paths))
    model.theta[:]=[.25,.9]
    actual=model.loss_gradient(episodes)
    independent=sum(enumerate_paths(points,model.theta) for points in episodes)+.5*model.ridge*float(model.theta@model.theta)
    independent_error=abs(actual['loss_bits_plus_penalty']-independent)
    central=[];h=1e-5
    for n in range(2):
        old=model.theta[n];model.theta[n]=old+h;plus=model.loss_gradient(episodes)['loss_bits_plus_penalty']
        model.theta[n]=old-h;minus=model.loss_gradient(episodes)['loss_bits_plus_penalty'];model.theta[n]=old
        central.append(abs((plus-minus)/(2*h)-actual['gradient'][n]))
    model.theta[:]=0.;zero=model.loss_gradient(episodes)['loss_bits_plus_penalty']
    zero_independent=sum(enumerate_paths(points,[0.,0.]) for points in episodes)
    assert equality_error<1e-12 and transition_difference>1e-6 and abs(old_ratio-new_ratio)>1e-6
    assert next_probability_difference>1e-12 and independent_error<1e-10
    assert max(central)<1e-6 and abs(zero-zero_independent)<1e-10
    assert abs(float(relation_next.sum())-1)<1e-12 and np.min(relation_next)>=0
    result={'verdict':'PASS_STATE_DEPENDENT_WRITE_COMPONENT_FIXED_SCOPE',
            'stored_jong_categories':[i,j],'observed_jong_category':k,
            'relation_distances':features[[i+1,j+1],1].tolist(),'equality_only_transition_difference':equality_error,
            'maximum_relation_transition_difference':transition_difference,
            'global_survivor_ratio':float(old_ratio),'relation_survivor_ratio':float(new_ratio),
            'following_point_probability_difference':next_probability_difference,
            'independent_full_path_loss_difference':independent_error,
            'gradient_coordinates':2,'max_central_difference':max(central),
            'zero_extension_loss_difference':abs(zero-zero_independent),
            'observations':12,'fit_runs':0,'natural_reads':0,'quality_advantage':False,'native_exclusive_advantage':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
