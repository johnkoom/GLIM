"""Summarize frozen JSON evidence only; no predictor imports, fits or scoring."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
import hashlib
import json
import time

H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda name:json.loads((H/name).read_text(encoding='utf-8-sig'))
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    start=time.perf_counter()
    for name in ('LOCK.json','PREPARATION_CLOSURE.json'):
        for entry in load(name)['files']:
            assert sha(entry['path'])==entry['sha256'],entry['path']
    for name in ('PROPOSAL_FREEZE.json','CONFIRMATION_FREEZE.json','MODEL_FREEZE.json'):
        for artifact,digest in load(name)['files'].items():assert sha(H/artifact)==digest,artifact
    watch=load('WATCH.json');final=load('FINAL_STATUS.json');result=load('RESULT_PENDING_AUDIT.json')
    assert watch['status']=='COMPLETED' and watch['reason'] is None
    assert final['verdict']=='INCONCLUSIVE_INCOMPLETE_ADDITIVE_CONTROL'
    assert watch['seconds_total']<780 and watch['sampled_combined_peak_bytes']<=536870912
    proposals=load('PROPOSALS.json');models=load('MODELS.json')
    primary={}
    for kind in ('TRUE','JAMO','SHUFFLE'):
        model=proposals[kind+'_ORDERED_COMPOSE'];trace=model['search_trace']
        supported=[entry for entry in trace if entry['supported']]
        best=max(trace,key=lambda entry:entry['gain_vs_VALID_CONST'])
        primary[kind]={'candidate_count':len(trace),'adopted':model['adopted'],
            'positive_raw_candidates':sum(entry['gain_vs_VALID_CONST']>0 for entry in trace),
            'supported_candidates':len(supported),'best_raw':best,
            'best_supported':max(supported,key=lambda entry:entry['gain_vs_VALID_CONST']) if supported else None,
            'all_candidates_miss_penalty':all(entry['gain_vs_VALID_CONST']<=entry['penalty'] for entry in trace),
            'final_model_type':models[kind+'_ORDERED_COMPOSE']['type']}
    fits=[]
    keys=('optimizer_complete','optimizer_success','optimizer_message','iterations','function_calls',
          'objective_initial_nats','objective_attempted_nats','objective_retained_nats',
          'max_projected_gradient','stationarity_tolerance_nats','excluded_document_index')
    for name,model in proposals.items():
        if model['type']!='ADDITIVE':continue
        credit=load('CREDIT_'+name+'.json')['credit']
        for fold,head in enumerate(credit['fold_models']):
            fits.append({'name':name,'phase':'PROP_EXCLUDE','fold':fold,**{key:head.get(key) for key in keys}})
        fits.append({'name':name,'phase':'PROP_FULL',**{key:model.get(key) for key in keys}})
        fits.append({'name':name,'phase':'A_REFIT',**{key:models[name].get(key) for key in keys}})
    assert len(fits)==result['head_fits']==72
    phases={}
    for phase in ('PROP_EXCLUDE','PROP_FULL','A_REFIT'):
        subset=[fit for fit in fits if fit['phase']==phase]
        phases[phase]={'total':len(subset),'complete':sum(fit['optimizer_complete'] is True for fit in subset),
            'messages':dict(Counter(fit['optimizer_message'] for fit in subset)),
            'projected_gradient_min':min(fit['max_projected_gradient'] for fit in subset),
            'projected_gradient_max':max(fit['max_projected_gradient'] for fit in subset)}
    names=result['names'];bpc=dict(zip(names,result['bpc']))
    best_native=max(primary['TRUE']['best_raw']['supports'])
    support=primary['TRUE']['best_raw']['supports']
    diagnostic={'scope':'Stored candidate traces and optimizer metadata; no new fits, predictions or parameter selection',
        'primary_selection':primary,'optimizer_fit_summary':phases,'optimizer_fits':fits,
        'registered_control_complete':load('ADDITIVE_FINAL_COMPLETENESS.json'),
        'best_native_raw_composed_nonconstant_count':support[1]+support[2],
        'best_native_raw_valid_event_count':sum(support),
        'best_native_raw_composed_nonconstant_fraction':(support[1]+support[2])/sum(support),
        'fraction_scope':'PROP event counts of best raw COMPOSE candidate; not source nonconstant mass or a learned deployed state',
        'TRUE_PRIMARY_BPC':bpc['TRUE_ORDERED_COMPOSE'],'TRUE_VALID_CONST_BPC':bpc['TRUE_VALID_CONST'],
        'best_existing_BPC':result['best_old_bpc'],
        'new_training_or_scoring':False,'thresholds_changed':False,'retry':False,
        'causal_limits':['No unpenalized primary CONF/B counterfactual was scored',
            'Optimizer stationarity failure is not evidence against the additive algorithm',
            'Fallback VALID_CONST partition collapse is not a diagnosis of an adopted relation program'],
        'seconds_summary_internal':time.perf_counter()-start}
    with (H/'DIAGNOSTIC.json').open('x',encoding='utf-8') as file:json.dump(diagnostic,file,ensure_ascii=False,indent=2)
    with (H/'RUN_CLOSURE.json').open('x',encoding='utf-8') as file:
        json.dump({'execution':'ONE_AUTHORIZED_RUN_AND_AUDIT_COMPLETED_NO_RETRY',
            'scientific_verdict':final['verdict'],'primary_selection':'NO_ADOPTION_IN_REGISTERED_COUNT_CAPSULE_SCOPE',
            'whole_goal_achieved':False,'natural_followup_authorized':False,
            'runtime_goal_status_at_start':'blocked','execution_permission_barrier_resolved_by_direct_user_authorization':True,
            'runtime_goal_status_changed_by_this_closure':False,
            'closed_at_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),
            'files':{name:sha(H/name) for name in ('AUTHORIZATION.json','LOCK.json','WATCH.json',
                'AUDIT.json','DECISION_RESULT.json','FINAL_STATUS.json','DIAGNOSTIC.json')}},file,ensure_ascii=False,indent=2)
    print(json.dumps({'primary':primary,'optimizer_fit_summary':phases,
        'watch_seconds':watch['seconds_total'],'sampled_memory_bytes':watch['sampled_combined_peak_bytes'],
        'scientific_verdict':final['verdict']},ensure_ascii=False))

if __name__=='__main__':main()
