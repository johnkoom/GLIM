"""Separate raw Unicode reconstruction of both cross-document candidate banks."""
import core as c
import inspect,json
from collections import defaultdict,Counter
import numpy as np

c.verify()
freeze=c.load(c.H/'MODEL_FREEZE.json');cf=c.load(c.H/'CANDIDATE_FREEZE.json')
for name in ['MODEL','RAW_LEDGERS']:assert c.sha(c.H/(name+'.json'))==freeze[name]
assert c.sha(c.H/'CANDIDATE_ROWS.json')==cf['CANDIDATE_ROWS']
assert freeze['freeze_before_probe'] and cf['saved_before_target_matching']
assert list(inspect.signature(c.candidates).parameters)==['rules','history']
models=c.load(c.H/'MODEL.json')['parts'];ledgers=c.load(c.H/'RAW_LEDGERS.json')
prediction=c.load(c.H/'CANDIDATE_ROWS.json');saved_rows=c.load(c.H/'PROBE_ROWS.json')
result=c.load(c.H/'RESULT.json')

with np.load(c.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    raw={d:list(map(int,z['y'][z['doc']==d])) for d in sorted(c.A)}
records=[]
for d,ys in raw.items():
    assert ys[-1]==c.EOS and ys.count(c.EOS)==1
    start=0;past=[]
    for pos,v in enumerate(ys):
        if v==c.EOS or chr(v).isspace():
            text=''.join(chr(x) for x in ys[start:pos])
            records.append({'doc':d,'pos':start,'word':text,'boundary':v,'history':past[-8:]})
            if v!=c.EOS:past=past+[(start,text)]
            start=pos+1
    assert start==len(ys)
known={(r['doc'],r['pos']):(r['w'],r['d']) for r in c.load(c.ROOT/'_glim_binding_partition_b77_20261004'/'TRAIN_RECORDS.json') if r['doc'] in c.A}
assert len(records)==len(known)==4718 and sum(len(r['word'])+1 for r in records)==20694
assert all(known[r['doc'],r['pos']]==(r['word'],r['boundary']) for r in records)

def is_han(s):return len(s)>0 and all(0xac00<=ord(ch)<=0xd7a3 for ch in s)
def order(w):return (w['doc'],w['pos'],w['source_pos'],w['distance'],w['keep'])
parts=[set(sorted(c.A)[::2]),set(sorted(c.A)[1::2])]
expected_rows=[];expected_candidates=[];total_witnesses=0
for direction,fit_ids in enumerate(parts):
    m=models[direction];saved_bank=ledgers[direction]
    assert m['direction']==direction and m['training_docs']==sorted(fit_ids) and m['probe_docs']==sorted(c.A-fit_ids)
    assert saved_bank['direction']==direction and saved_bank['training_docs']==sorted(fit_ids)
    fit=[r for r in records if r['doc'] in fit_ids]
    bank=defaultdict(list);eligible=pair_checks=0
    for r in fit:
        target=r['word']
        if not is_han(target) or len(target)>32:continue
        eligible+=1
        for distance,(pos,source) in enumerate(reversed(r['history']),1):
            if not is_han(source) or len(source)>32 or source==target:continue
            pair_checks+=1
            for keep in range(1,min(len(source),len(target))+1):
                if source[:keep]!=target[:keep] or max(len(source)-keep,len(target)-keep)>4:continue
                old,new=source[keep:],target[keep:]
                if old==new:continue
                bank[old,new].append({'doc':r['doc'],'pos':r['pos'],'source_pos':pos,'distance':distance,
                                    'source':source,'target':target,'boundary':r['boundary'],'keep':keep,'stem':source[:keep]})
    decoded={}
    for rule in saved_bank['ledger']:
        old,new=rule['old_text'],rule['new_text']
        assert c.literal(tuple(rule['old']))==old and c.literal(tuple(rule['new']))==new
        assert (old,new) in bank and (old,new) not in decoded
        ws=bank[old,new]
        assert sorted(ws,key=order)==sorted(rule['witnesses'],key=order)
        stats={'events':len({(x['doc'],x['pos']) for x in ws}),'docs':len({x['doc'] for x in ws}),
               'stems':len({x['stem'] for x in ws}),'sources':len({x['source'] for x in ws}),'targets':len({x['target'] for x in ws})}
        basic=min(stats['events'],stats['docs'],stats['stems'])>=2
        expanded=len(old)!=len(new) or max(len(old),len(new))>=2
        assert all(rule[k]==v for k,v in stats.items())
        assert rule['basic_supported']==basic and rule['expanded_tail_program']==expanded and rule['supported']==(basic and expanded)
        assert {x['doc'] for x in ws}<=fit_ids
        decoded[old,new]=rule
    assert set(decoded)==set(bank)
    ranked=sorted(decoded.values(),key=lambda x:(-x['events'],x['old_text'],x['new_text']))
    chosen=[x for x in ranked if x['supported']][:64]
    assert m['rules']==[{k:v for k,v in x.items() if k!='witnesses'} for x in chosen]
    stems=[set(x['stem'] for x in rule['witnesses']) for rule in chosen]
    assert m['rule_training_stems']==[sorted(s) for s in stems]
    fit_words={r['word'] for r in fit};fit_atoms={(r['word'],r['boundary']) for r in fit}
    assert m['training_words']==sorted(fit_words) and m['training_joint_atoms']==[list(x) for x in sorted(fit_atoms)]
    support=len({(x['doc'],x['pos']) for rule in chosen for x in rule['witnesses']})
    assert m['selected_support_unique_events']==support
    counts={'input_rows':len(fit),'input_symbols':sum(len(r['word'])+1 for r in fit),
            'eligible_target_rows':eligible,'eligible_pair_checks':pair_checks,'raw_programs':len(bank),
            'program_witnesses':sum(len(v) for v in bank.values()),'basic_supported_programs':sum(r['basic_supported'] for r in ranked),
            'supported_single_codeword_substitutions':sum(r['basic_supported'] and not r['expanded_tail_program'] for r in ranked),
            'supported_programs':sum(r['supported'] for r in ranked),'selected_programs':len(chosen)}
    assert counts==saved_bank['counts'];total_witnesses+=counts['program_witnesses']
    for r in (r for r in records if r['doc'] not in fit_ids):
        calls=[]
        # Unicode execution does not use native candidate/apply functions.
        for distance,(pos,source) in enumerate(reversed(r['history']),1):
            if not is_han(source) or len(source)>32:continue
            for ri,rule in enumerate(chosen):
                old,new=rule['old_text'],rule['new_text']
                if old and (not source.endswith(old) or len(source)<=len(old)):continue
                prefix=source[:-len(old)] if old else source
                word=prefix+new
                if not prefix or len(word)>32:continue
                calls.append([ri,distance,pos,source,word,prefix not in stems[ri],source not in fit_words])
        assert len(calls)<=512
        key={'direction':direction,'doc':r['doc'],'pos':r['pos']}
        expected_candidates.append({**key,'calls':calls})
        matches=[i for i,call in enumerate(calls) if call[4]==r['word']]
        expected_rows.append({**key,'word':r['word'],'boundary':r['boundary'],
                              'copy_hit':r['word'] in {x[1] for x in r['history']},'calls':calls,
                              'distinct_outputs':len({x[4] for x in calls}),'matched_action_indices':matches,
                              'new_target_word':r['word'] not in fit_words,'new_target_joint':(r['word'],r['boundary']) not in fit_atoms})
assert expected_candidates==prediction and expected_rows==saved_rows
assert len({(r['doc'],r['pos']) for r in saved_rows})==4718

def independent_metrics(rs):
    q=Counter();docs=set();newstemdocs=set()
    names=['rows','symbols','copy_hit_rows','program_candidate_rows','program_calls','distinct_output_sum',
           'duplicate_call_sum','non_target_distinct_output_sum','program_hit_rows','candidate_no_hit_rows',
           'program_no_copy_hit_rows','program_no_copy_hit_new_target_rows','program_no_copy_hit_new_joint_rows',
           'program_no_copy_hit_unseen_stem_rows','program_no_copy_hit_unseen_source_rows','program_no_copy_hit_new_target_unseen_stem_rows']
    for r in rs:
        q['rows']+=1;q['symbols']+=len(r['word'])+1
        distinct={x[4] for x in r['calls']};hit=r['word'] in distinct
        q['copy_hit_rows']+=r['copy_hit'];q['program_candidate_rows']+=bool(distinct)
        q['program_calls']+=len(r['calls']);q['distinct_output_sum']+=len(distinct)
        q['duplicate_call_sum']+=len(r['calls'])-len(distinct)
        q['non_target_distinct_output_sum']+=len(distinct-{r['word']})
        q['program_hit_rows']+=hit;q['candidate_no_hit_rows']+=bool(distinct) and not hit
        if hit and not r['copy_hit']:
            docs.add(r['doc']);q['program_no_copy_hit_rows']+=1
            q['program_no_copy_hit_new_target_rows']+=r['new_target_word']
            q['program_no_copy_hit_new_joint_rows']+=r['new_target_joint']
            matches=[call for call in r['calls'] if call[4]==r['word']]
            stem=any(call[5] for call in matches);source=any(call[6] for call in matches)
            q['program_no_copy_hit_unseen_stem_rows']+=stem;q['program_no_copy_hit_unseen_source_rows']+=source
            q['program_no_copy_hit_new_target_unseen_stem_rows']+=r['new_target_word'] and stem
            if stem:newstemdocs.add(r['doc'])
    return {k:q[k] for k in names} | {'program_no_copy_hit_doc_ids':sorted(docs),'program_no_copy_hit_unseen_stem_doc_ids':sorted(newstemdocs)}
for m,observed in zip(models,result['directions']):
    rs=[r for r in expected_rows if r['direction']==m['direction']]
    expected={'direction':m['direction'],'training_docs':m['training_docs'],'probe_docs':m['probe_docs'],
              'selected_programs':len(m['rules']),'fit_unique_support_events':m['selected_support_unique_events'],
              **independent_metrics(rs),'documents':[{'doc':d,**independent_metrics([r for r in rs if r['doc']==d])} for d in m['probe_docs']]}
    assert expected==observed
total=independent_metrics(expected_rows)
assert total==result['totals']
assert result['status']==('LIMITED_SIGNAL_CROSSDOC_WORD_OPPORTUNITY' if total['program_no_copy_hit_rows'] else 'NO_NONCOPY_WORD_OPPORTUNITY_IN_SCOPE')
ready=total['program_no_copy_hit_rows']>=20 and len(total['program_no_copy_hit_doc_ids'])>=5 and total['program_no_copy_hit_unseen_stem_rows']>=5 and len(total['program_no_copy_hit_unseen_stem_doc_ids'])>=3
assert ready==result['calling_pilot_readiness']
assert result['calling_readiness_minima']=={'noncopy_rows':20,'noncopy_docs':5,'unseen_stem_rows':5,'unseen_stem_docs':3}
cases=[]
for r in expected_rows:
    if r['matched_action_indices'] and not r['copy_hit']:
        cases.append({k:v for k,v in r.items() if k not in ['calls','matched_action_indices']} | {'matching_calls':[call for call in r['calls'] if call[4]==r['word']]})
assert cases==result['noncopy_cases']
assert not result['natural_quality_scored'] and not result['context_calling_learner_implemented'] and not result['boundary_probability_scored'] and not result['independent_final_test']
for cp in range(0xac00,0xd7a4):assert c.enc.decode_syllable(c.enc.encode_syllable(chr(cp)))==chr(cp)
for p in c.H.glob('*.json'):assert p.stat().st_size<=32*1024**2
c.verify()
for name in ['MODEL','RAW_LEDGERS']:assert c.sha(c.H/(name+'.json'))==freeze[name]
assert c.sha(c.H/'CANDIDATE_ROWS.json')==cf['CANDIDATE_ROWS']
c.save('AUDIT.json',{'status':'PASS_CROSSDOC_UNICODE_DISCOVERY_AND_WORD_CANDIDATES','rows_checked':len(expected_rows),
                     'symbols_checked':total['symbols'],'witnesses_checked':total_witnesses,
                     'calls_checked':total['program_calls'],'distinct_outputs_checked':total['distinct_output_sum'],
                     'all_discovery_boundary_alternatives_and_support_checked':True,'fold_fit_and_probe_disjoint':True,
                     'candidate_api_has_no_target':True,'all_actual_history_and_copy_checked':True,
                     'all_novelty_doc_totals_and_readiness_checked':True,'models_and_candidates_frozen':True,
                     'canonical11172_roundtrip_checked':True,'natural_quality_or_calling_checked':False,
                     'boundary_probability_checked':False,'GLIM_ownership_checked':False,'independent_final_test':False})
print(json.dumps({'audit':'PASS','rows':len(expected_rows),'calls':total['program_calls']}))
