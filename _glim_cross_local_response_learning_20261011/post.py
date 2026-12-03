from pathlib import Path
from fractions import Fraction
from copy import deepcopy
import hashlib,json,math,time
import response
from core import walk
H=Path(__file__).resolve().parent;t0=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
bundle=read(H/'MODELS.json');models=bundle['models'];local=bundle['local_descriptor'];counts=bundle['local_counts']
assert sha(H/'MODELS.json')==read(H/'FREEZE.json')['model_sha256']
assert models['REC']['descriptor']['table']==10
data=read(H/'POSITIVE_ROWS.json');scores=read(H/'SCORES.json')
docs=data['documents'];offsets=data['target_offsets'];target_matches=0
for document,at in zip(docs,offsets):
    states=walk([document],models['REC']['descriptor'])[0]
    for index in at:
        parity=0
        for row in reversed(document[:index]):
            if row['y']==ord('x'):break
            if 44032<=row['y']<=55203:parity^=(row['observed_code']>>1)&1
        assert states[index]==parity and document[index]['c']==1+parity
        target_matches+=1
assert target_matches==240
counterfactual=[]
for length,doc,at in zip(data['lengths'],docs,offsets):
    index=at[0];changed=deepcopy(doc)
    assert changed[2]['y']==44032 and ((changed[2]['observed_code']>>1)&1)==0
    changed[2]['y']=44042;changed[2]['observed_code']^=2
    original=walk([doc],models['REC']['descriptor'])[0][index]
    swapped=walk([changed],models['REC']['descriptor'])[0][index]
    assert original!=swapped
    two=walk([doc],models['TWO']['descriptor'])[0][index]
    two_swapped=walk([changed],models['TWO']['descriptor'])[0][index]
    assert two==two_swapped
    pp=response.probabilities(models['REC'],[doc],local,counts)[0][index]
    pq=response.probabilities(models['REC'],[changed],local,counts)[0][index]
    assert pp!=pq
    counterfactual.append({'length':length,'REC_target_state_before':original,'REC_target_state_after':swapped,
        'TWO_target_state_unchanged':two,'REC_raw_target_probability_before':pp,
        'REC_raw_target_probability_after':pq,'target_label_held_fixed':True})
parents=[[(v+64/19)/(sum(a)+64) for v in a] for a in counts]
expected=float(Fraction(1540,39));maximum_error=0.;odds=[]
for m in (0,1):
    pc=[response.distribution(models['REC'],p,m) for p in parents]
    for c in (1,2):
        ratio=(pc[1][c]/pc[1][0])/(pc[0][c]/pc[0][0])
        maximum_error=max(maximum_error,abs(float(ratio)-expected))
        assert abs(float(ratio)-expected)<=1e-12
        odds.append({'memory':m,'c':c,'local_odds_ratio':float(ratio)})
decomposition=[]
for index,n in enumerate(data['lengths']):
    rec=scores['POSITIVE']['REC'][index];two=scores['POSITIVE']['TWO'][index]
    total=rec['loss_bits']-two['loss_bits'];target=rec['target_bits']-two['target_bits']
    decomposition.append({'length':n,'REC_minus_TWO_full_bits':total,
        'REC_minus_TWO_target_bits':target,'REC_minus_TWO_non_target_bits':total-target,
        'reversed_target_loss_increase_bits_per_target':scores['REVERSED']['REC'][index]['bits_per_target']-rec['bits_per_target']})
value={'status':'PASS_FROZEN_DEPENDENCE_AND_ODDS_INVARIANT_SCOPE','target_state_matches':target_matches,
       'far_input_counterfactual':counterfactual,'local_odds_ratio_exact':'1540/39',
       'local_odds_log2_gap_bits':math.log2(expected),'max_odds_ratio_error':maximum_error,
       'odds_values':odds,'fixed_score_decomposition':decomposition,'fit_calls':0,
       'not_a_proof_of_unique_loss_cause':True,'not_independent_generalization':True,
       'seconds_child_internal':time.perf_counter()-t0}
with (H/'POST_RESULT.json').open('x',encoding='utf-8') as file:json.dump(value,file,indent=2)
print(json.dumps(value))
