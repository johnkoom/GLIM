"""Read-only closure audit after a search-cap stop; no training or scoring."""
import hashlib,json,math
from pathlib import Path
import numpy as np
import core as c

c.verify()
lock=c.load(c.H/'STOP_AUDIT_LOCK.json')
for item in lock['files']:
    assert c.sha(item['path'])==item['sha256']
watch=c.load(c.H/'WATCH_01_run.json')
error=(c.H/'WATCH_01_run.stderr.txt').read_text(encoding='utf-8')
assert watch['exit_code']==1 and watch['stopped_for'] is None
assert watch['seconds']<=90 and max(watch['peak_working_set_bytes'],watch['max_sampled_private_bytes'],watch['peak_pagefile_bytes'])<=512*1024**2
assert 'Fixed search cap; no retry' in error and 'evaluations<=MAX_SPLIT_EVALS' in error
assert c.MAX_SPLIT_EVALS==500000
absent=['INNER_FIT_STATE.json','INNER_FREEZE.json','MODEL.json','PARENT.json','MODEL_FREEZE.json','PREDICTIONS.npz','RESULT.json','AUDIT.json']
assert all(not (c.H/name).exists() for name in absent)
with np.load(c.B71/'TRAIN_ROWS.npz') as z:
    dd,yy=z['doc'],z['y']
    docs={int(d):list(map(int,yy[dd==d])) for d in set(dd)}
assert set(docs)==c.A|c.B and c.INNER_FIT.isdisjoint(c.INNER_VALID) and c.INNER_FIT|c.INNER_VALID==c.A
reference={}
for d,text in docs.items():
    assert text[-1]==c.EOS and text.count(c.EOS)==1
    assert all(0<=v<=c.EOS and not 0xd800<=v<=0xdfff for v in text)
    hist=[];start=0
    for i,y in enumerate(text):
        if y==c.EOS or chr(y).isspace():
            w=''.join(map(chr,text[start:i]))
            h=(hist[-2] if len(hist)>1 else None,hist[-1] if hist else None)
            reference[d,start]=(w,y,h)
            if y!=c.EOS:hist=hist[-1:]+[w]
            start=i+1
    assert start==len(text)
original=c.load(c.B77/'TRAIN_RECORDS.json')
assert len(original)==len(reference)==10382
assert all(reference[r['doc'],r['pos']][:2]==(r['w'],r['d']) for r in original)
counts={}
for name,ids in [('A',c.A),('B',c.B),('INNER_FIT',c.INNER_FIT),('INNER_VALID',c.INNER_VALID)]:
    rows=c.parse_docs(docs,ids)
    assert all(reference[r['doc'],r['pos']]==(r['w'],r['d'],r['h']) for r in rows)
    assert sum(len(r['w'])+1 for r in rows)==sum(len(docs[d]) for d in ids)
    counts[name]={'docs':sorted(ids),'rows':len(rows),'symbols':sum(len(docs[d]) for d in ids),'distinct_atoms':len({(r['w'],r['d']) for r in rows})}
for cp in range(0xac00,0xd7a4):
    char=chr(cp);address=c.word(char)
    assert c.literal(address)==char
    offset=cp-0xac00
    for field,(shift,width) in c.FIELDS.items():
        index={'CHO':offset//588,'JUNG':offset//28%21,'JONG':offset%28}[field]
        scale={'CHO':588,'JUNG':28,'JONG':1}[field]
        mask=((1<<width)-1)<<shift
        expected=int(c.enc.encode_syllable(chr(0xac00+index*scale)),2)&mask
        assert c.field(address,'FIRST',field)==expected
for word in ['', '한글3','x한🙂','한글.','ABC','한\u0301']:
    encoded=c.word(word);assert c.literal(encoded)==word
    assert all((tag=='G')==('가'<=ch<='힣') for ch,(tag,value) in zip(word,encoded))
# Input-only pool census. This is not a learner restart or an objective evaluation.
hist=[r['native_h'] for r in c.parse_docs(docs,c.INNER_FIT)]
pool={}
for kind in ['LEXICAL','ABSOLUTE','RELATIVE']:
    predicates,raw_n=c.conditions(hist,kind)
    masks=[sum(1<<i for i,h in enumerate(hist) if c.pred(p,h)) for p in predicates]
    full=(1<<len(hist))-1
    unique={min(m,full^m) for m in masks}
    pool[kind]={'predicates':len(predicates),'unique_root_partitions_ignoring_orientation':len(unique),'unique_nontrivial_root_partitions':len(unique-{0})}
    assert len(predicates)<=256
relative=c.conditions(hist,'RELATIVE')[0]
assert [p for p in relative if p[0]!='RELATION']==c.conditions(hist,'ABSOLUTE')[0]
c.save('STOP_AUDIT_RESULT.json',{'status':'PASS_INPUT_CODEC_LOCK_AND_SEARCH_STOP_SCOPE','scientific_verdict':'INCONCLUSIVE_SEARCH_RESOURCE_CAP','watch_main_seconds':watch['seconds'],'main_failed_attempts':1,'search_cap_per_model':500000,'quality_scored':False,'frozen_model_exists':False,'stopped_arm_identified':False,'learner_restart':False,'source_locked_unchanged':True,'raw_rows_checked':len(reference),'11172_syllable_codec_and_fields_checked':True,'mixed_word_codec_checked':True,'actual_raw_two_chunk_history_checked':True,'data':counts,'input_only_pool_census':pool,'missing_artifacts':absent,'scope':'No model, likelihood, learned pruning, transfer, ownership, speed or Transformer certification'})
print(json.dumps({'stop_audit':'PASS','verdict':'INCONCLUSIVE_SEARCH_RESOURCE_CAP','data':counts,'pool':pool}))
