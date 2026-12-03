"""Independent Unicode discovery and execution reconstruction, no native fit call."""
import core as c
import math,json
from collections import defaultdict
import numpy as np
c.verify();frozen=c.load(c.H/'MODEL_FREEZE.json')
assert c.sha(c.H/'MODEL.json')==frozen['MODEL'] and c.sha(c.H/'RAW_LEDGER.json')==frozen['RAW_LEDGER']
saved=c.load(c.H/'RAW_LEDGER.json');model=c.load(c.H/'MODEL.json');result=c.load(c.H/'RESULT.json')
with np.load(c.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    D,Y=z['doc'],z['y'];raw={d:list(map(int,Y[D==d])) for d in c.A}
records=[]
for d,text in sorted(raw.items()):
    assert text[-1]==c.EOS and text.count(c.EOS)==1
    start=0;previous=[]
    for pos,y in enumerate(text):
        if y==c.EOS or chr(y).isspace():
            w=''.join(map(chr,text[start:pos]));records.append({'doc':d,'pos':start,'w':w,'d':y,'history':previous[-8:]})
            if y!=c.EOS:previous=previous+[(start,w)]
            start=pos+1
    assert start==len(text)
original={(x['doc'],x['pos']):(x['w'],x['d']) for x in c.load(c.ROOT/'_glim_binding_partition_b77_20261004'/'TRAIN_RECORDS.json') if x['doc'] in c.A}
assert len(records)==len(original)==4718 and sum(len(r['w'])+1 for r in records)==20694
assert all(original[r['doc'],r['pos']]==(r['w'],r['d']) for r in records)
def raw_han(s):return len(s)>0 and all(0xac00<=ord(ch)<=0xd7a3 for ch in s)
bank=defaultdict(list);checks=0;eligible=0
for r in records:
    t=r['w']
    if not raw_han(t) or len(t)>32:continue
    eligible+=1
    for distance,(pos,s) in enumerate(reversed(r['history']),1):
        if not raw_han(s) or len(s)>32 or s==t:continue
        checks+=1
        # Enumerate possible variables independently, without native LCP.
        for keep in range(1,min(len(s),len(t))+1):
            if s[:keep]!=t[:keep] or max(len(s)-keep,len(t)-keep)>4:continue
            old,new=s[keep:],t[keep:]
            if old==new:continue
            assert s[:keep]+new==t
            bank[old,new].append({'doc':r['doc'],'pos':r['pos'],'source_pos':pos,'distance':distance,
                                 'source':s,'target':t,'boundary':r['d'],'keep':keep,'stem':s[:keep]})
decoded={}
for rule in saved:
    old,new=c.literal(rule['old']),c.literal(rule['new'])
    assert (old,new) not in decoded and (old,new) in bank
    assert rule['old_text']==old and rule['new_text']==new
    def order(w):return (w['doc'],w['pos'],w['source_pos'],w['distance'],w['keep'])
    assert sorted(rule['witnesses'],key=order)==sorted(bank[old,new],key=order)
    ws=bank[old,new];stats={'events':len({(w['doc'],w['pos']) for w in ws}),'docs':len({w['doc'] for w in ws}),
                          'stems':len({w['stem'] for w in ws}),'sources':len({w['source'] for w in ws}),
                          'targets':len({w['target'] for w in ws})}
    assert all(rule[k]==v for k,v in stats.items())
    basic=stats['events']>=2 and stats['docs']>=2 and stats['stems']>=2
    expanded=len(old)!=len(new) or max(len(old),len(new))>=2
    assert rule['basic_supported']==basic and rule['expanded_tail_program']==expanded
    assert rule['supported']==(basic and expanded)
    for w in ws:
        assert c.apply(rule,c.addr(w['source']))==c.addr(w['target'])
    decoded[old,new]=rule
assert set(decoded)==set(bank)
ranked=sorted(decoded.values(),key=lambda r:(-r['events'],r['old_text'],r['new_text']))
chosen=[r for r in ranked if r['supported']][:64]
assert model['rules']==[{k:v for k,v in r.items() if k!='witnesses'} for r in chosen]
counts={'input_rows':4718,'input_symbols':20694,'eligible_target_rows':eligible,'eligible_pair_checks':checks,
        'raw_programs':len(bank),'program_witnesses':sum(map(len,bank.values())),
        'basic_supported_programs':sum(r['basic_supported'] for r in ranked),
        'supported_single_codeword_substitutions':sum(r['basic_supported'] and not r['expanded_tail_program'] for r in ranked),
        'supported_programs':sum(r['supported'] for r in ranked),'selected_programs':len(chosen)}
assert counts==result['counts']
assert result['selected_support_unique_events']==len({(w['doc'],w['pos']) for r in chosen for w in r['witnesses']})
assert result['status']==('SUPPORTED_LITERAL_TAIL_PROGRAMS_FOUND' if chosen else 'NO_SUPPORTED_LITERAL_TAIL_PROGRAM_IN_SCOPE')
assert set(model['training_docs'])==c.A
assert not result['natural_quality_scored'] and not result['context_calling_learner_implemented']
for cp in range(0xac00,0xd7a4):assert c.literal(c.addr(chr(cp)))==chr(cp)
fixtures=[];known={r['w'] for r in records}
for j,rule in enumerate(chosen):
    old,new=rule['old_text'],rule['new_text']
    stem='검수'+chr(0xac00+j);source=stem+old;target=stem+new
    assert source not in known and target not in known
    assert c.literal(c.apply(rule,c.addr(source)))==target
    assert c.apply(rule,()) is None
    if old:
        wrong=source[:-1]+chr(0xac00+(ord(source[-1])-0xac00+1)%11172)
        assert not wrong.endswith(old) and c.apply(rule,c.addr(wrong)) is None
    fixtures.append({'rule':j,'source':source,'target':target,'natural_evaluation':False})
assert c.sha(c.H/'MODEL.json')==frozen['MODEL']
c.save('AUDIT.json',{'status':'PASS_RAW_UNICODE_PROGRAM_BIRTH_AND_EXECUTION_SCOPE','rows_checked':4718,'symbols_checked':20694,
                     'all_raw_programs_and_boundary_alternatives_checked':True,'witnesses_checked':counts['program_witnesses'],
                     'shared_stem_document_support_and_ranking_checked':True,'canonical11172_roundtrip_checked':True,
                     'synthetic_unseen_stem_fixture_checks':fixtures,'missing_and_wrong_tail_checked':True,
                     'model_and_ledger_frozen':True,'natural_quality_or_transfer_checked':False,'context_calling_learner_checked':False,
                     'GLIM_ownership_checked':False,'independent_agent_review_completed':False})
print(json.dumps({'audit':'PASS','raw_programs':len(bank),'selected':len(chosen),'witnesses':counts['program_witnesses']}))
