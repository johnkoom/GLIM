"""Read completed traces/rows only. No imports of learner, fits or new loss scoring."""
import json,time
from pathlib import Path
H=Path(__file__).resolve().parent;start=time.perf_counter()
load=lambda n:json.loads((H/n).read_text(encoding='utf-8-sig'))
proposals=load('PROPOSALS.json');summary={}
for name,p in proposals.items():
    trace=p['search_trace'];best=max(trace,key=lambda t:t['gain']-t['penalty'])
    modes={}
    for mode in sorted({t['edit']['mode'] for t in trace}):
        group=[t for t in trace if t['edit']['mode']==mode]
        b=max(group,key=lambda t:t['gain']-t['penalty'])
        modes[mode]={'proposals':len(group),'best_gain_bits':b['gain'],'best_penalty':b['penalty']}
    summary[name]={'states':len(p['program']['trees']),'accepted_edits':len(p['program']['accepted_edits']),
      'evaluations':len(trace),'rounds':sorted({t['round'] for t in trace}),
      'best_gain_bits':best['gain'],'best_penalty_bits':best['penalty'],
      'best_edit':best['edit'],'positive_raw_candidates':sum(t['gain']>1e-8 for t in trace),
      'all_raw_gains_zero_within_1e8':all(abs(t['gain'])<1e-8 for t in trace),'modes':modes}
boundary={}
for phase in ('PROP','CONF','A','B'):
    n=0;whitespace=0;symbols=set()
    for document in load(phase+'_ROWS.json'):
        for pos,row in enumerate(document):
            if row['c']<0:continue
            n+=1;assert pos>0
            previous=document[pos-1]['y'];symbols.add(previous)
            whitespace+=previous!=0x110000 and chr(previous).isspace()
    assert n==whitespace
    boundary[phase]={'eligible_rows':n,'preceded_by_whitespace':whitespace,
       'preceding_codepoints':sorted(symbols),'preceding_feature_codes_per_representation':1}
result=load('RESULT.json');old=result['old_reference_bits'];best_old=min(range(len(old)),key=old.__getitem__)
out={'verdict':'FIRST_EDIT_SEARCH_DID_NOT_ADOPT_A_TRANSITION','summary':summary,
 'proposal_evaluations':sum(s['evaluations'] for s in summary.values()),'boundaries':boundary,
 'ONE_STEP_limit':'All eligible word starts see one identical whitespace code. Thus q=delta(0,space) is constant at every modified prediction, for any program in this ONE_STEP family.',
 'multiedit_barrier_scope':'Only initial edits were tested. Neutral first edits with a later predictive edit were not explored.',
 'CONF_gain_noise_bits':max(abs(v['gain_bits']) for v in load('CONFIRMATION.json').values()),
 'BPC_ROOT':result['bpc'][0],'best_old_reference_index':best_old,'best_old_reference_bpc':old[best_old]/24040,
 'native_learning_gain_proved':False,'nontrivial_learned_transition_replay_proved':False,
 'new_fits':0,'new_probability_scores':0,'seconds':time.perf_counter()-start}
target=H/'DIAGNOSTIC.json';assert not target.exists();target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
