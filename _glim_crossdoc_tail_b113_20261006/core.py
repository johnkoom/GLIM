"""Canonical prefix-variable/literal-tail program birth on TRAIN_A only."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import hashlib,importlib.util,json
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import numpy as np

H=Path(__file__).resolve().parent;ROOT=H.parent
A={0,9,13,24,28,32,38,49,53,69,80,84,88}
EOS=0x110000;LOOKBACK=8;WORD_CAP=32;TAIL_CAP=4
RULE_CAP=64;RAW_RULE_CAP=20000;WITNESS_CAP=200000
spec=importlib.util.spec_from_file_location('b112_encoder',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,value):
    p=H/name;assert not p.exists()
    b=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    assert len(b)<=32*1024**2,'Actual artifact size cap';p.write_bytes(b)
def verify():
    for item in load(H/'LOCK.json')['files']:assert sha(item['path'])==item['sha256']
def han(s):return bool(s) and all('가'<=ch<='힣' for ch in s)
@lru_cache(maxsize=8000)
def addr(w):return tuple(int(enc.encode_syllable(ch),2) for ch in w)
@lru_cache(maxsize=16000)
def literal(a):return ''.join(enc.decode_syllable(format(v,'058b')) for v in a)
def apply(rule,source):
    old,new=map(tuple,(rule['old'],rule['new']))
    if not source or len(source)>WORD_CAP:return None
    if old and (len(source)<=len(old) or source[-len(old):]!=old):return None
    prefix=source[:-len(old)] if old else source
    result=prefix+new
    return result if prefix and len(result)<=WORD_CAP else None
def rows():
    with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
        D,Y=z['doc'],z['y']
        docs={int(d):list(map(int,Y[D==d])) for d in sorted(A)}
    out=[]
    for d,text in docs.items():
        assert text[-1]==EOS and text.count(EOS)==1
        assert all(0<=v<=EOS and not 0xd800<=v<=0xdfff for v in text)
        begin=0;history=[]
        for i,y in enumerate(text):
            if y==EOS or chr(y).isspace():
                word=''.join(chr(v) for v in text[begin:i])
                out.append({'doc':d,'pos':begin,'w':word,'d':y,'history':list(history)})
                if y!=EOS:history=(history+[(begin,word)])[-LOOKBACK:]
                begin=i+1
        assert begin==len(text)
    original={(x['doc'],x['pos']):(x['w'],x['d']) for x in load(ROOT/'_glim_binding_partition_b77_20261004'/'TRAIN_RECORDS.json') if x['doc'] in A}
    assert len(original)==len(out)==4718
    assert all(original[r['doc'],r['pos']]==(r['w'],r['d']) for r in out)
    assert sum(len(r['w'])+1 for r in out)==20694
    return out
def discover(rs):
    bank=defaultdict(list);pair_checks=0;witnesses=0;eligible_targets=0
    for r in rs:
        target=r['w']
        if not han(target) or len(target)>WORD_CAP:continue
        eligible_targets+=1;t=addr(target)
        for distance,(pos,word) in enumerate(reversed(r['history']),1):
            if not han(word) or len(word)>WORD_CAP or word==target:continue
            pair_checks+=1;s=addr(word);common=0
            while common<min(len(s),len(t)) and s[common]==t[common]:common+=1
            # Preserve all boundary alternatives within the fixed tail limits.
            for keep in range(max(1,len(s)-TAIL_CAP,len(t)-TAIL_CAP),common+1):
                old,new=s[keep:],t[keep:]
                if old==new:continue
                key=(old,new);stem=s[:keep]
                assert apply({'old':old,'new':new},s)==t
                bank[key].append({'doc':r['doc'],'pos':r['pos'],'source_pos':pos,'distance':distance,
                                  'source':word,'target':target,'boundary':r['d'],'keep':keep,'stem':literal(stem)})
                witnesses+=1
                assert len(bank)<=RAW_RULE_CAP and witnesses<=WITNESS_CAP,'Discovery cap; no retry'
    ledger=[]
    for (old,new),ws in bank.items():
        events={(w['doc'],w['pos']) for w in ws};docs={w['doc'] for w in ws};stems={w['stem'] for w in ws}
        sources={w['source'] for w in ws};targets={w['target'] for w in ws}
        basic=len(events)>=2 and len(docs)>=2 and len(stems)>=2
        expanded=len(old)!=len(new) or max(len(old),len(new))>=2
        ledger.append({'old':old,'new':new,'old_text':literal(old),'new_text':literal(new),'events':len(events),
                       'docs':len(docs),'stems':len(stems),'sources':len(sources),'targets':len(targets),
                       'basic_supported':basic,'expanded_tail_program':expanded,
                       'supported':basic and expanded,'witnesses':ws})
    ledger.sort(key=lambda r:(-r['events'],r['old_text'],r['new_text']))
    selected=[r for r in ledger if r['supported']][:RULE_CAP]
    return ledger,selected,{'input_rows':len(rs),'input_symbols':sum(len(r['w'])+1 for r in rs),
                            'eligible_target_rows':eligible_targets,'eligible_pair_checks':pair_checks,
                            'raw_programs':len(ledger),'program_witnesses':witnesses,
                            'basic_supported_programs':sum(r['basic_supported'] for r in ledger),
                            'supported_single_codeword_substitutions':sum(r['basic_supported'] and not r['expanded_tail_program'] for r in ledger),
                            'supported_programs':sum(r['supported'] for r in ledger),'selected_programs':len(selected)}

def candidates(rules,history):
    out=[]
    for distance,(pos,source) in enumerate(reversed(history),1):
        if not han(source) or len(source)>WORD_CAP:continue
        code=addr(source)
        for ri,rule in enumerate(rules):
            result=apply(rule,code)
            if result is not None:
                n=len(rule['old']);stem=source[:-n] if n else source
                out.append([ri,distance,pos,source,literal(result),stem])
    assert len(out)<=LOOKBACK*RULE_CAP
    return out

def metrics(rows):
    nc=[r for r in rows if r['matched_action_indices'] and not r['copy_hit']]
    return {'rows':len(rows),'symbols':sum(len(r['word'])+1 for r in rows),
            'copy_hit_rows':sum(r['copy_hit'] for r in rows),
            'program_candidate_rows':sum(bool(r['calls']) for r in rows),
            'program_calls':sum(len(r['calls']) for r in rows),
            'distinct_output_sum':sum(r['distinct_outputs'] for r in rows),
            'duplicate_call_sum':sum(len(r['calls'])-r['distinct_outputs'] for r in rows),
            'non_target_distinct_output_sum':sum(r['distinct_outputs']-bool(r['matched_action_indices']) for r in rows),
            'program_hit_rows':sum(bool(r['matched_action_indices']) for r in rows),
            'candidate_no_hit_rows':sum(bool(r['calls']) and not r['matched_action_indices'] for r in rows),
            'program_no_copy_hit_rows':len(nc),
            'program_no_copy_hit_new_target_rows':sum(r['new_target_word'] for r in nc),
            'program_no_copy_hit_new_joint_rows':sum(r['new_target_joint'] for r in nc),
            'program_no_copy_hit_unseen_stem_rows':sum(any(r['calls'][i][5] for i in r['matched_action_indices']) for r in nc),
            'program_no_copy_hit_unseen_source_rows':sum(any(r['calls'][i][6] for i in r['matched_action_indices']) for r in nc),
            'program_no_copy_hit_new_target_unseen_stem_rows':sum(r['new_target_word'] and any(r['calls'][i][5] for i in r['matched_action_indices']) for r in nc),
            'program_no_copy_hit_doc_ids':sorted({r['doc'] for r in nc}),
            'program_no_copy_hit_unseen_stem_doc_ids':sorted({r['doc'] for r in nc if any(r['calls'][i][5] for i in r['matched_action_indices'])})}

def summary(rows,model):
    return {'direction':model['direction'],'training_docs':model['training_docs'],'probe_docs':model['probe_docs'],
            'selected_programs':len(model['rules']),'fit_unique_support_events':model['selected_support_unique_events'],
            **metrics(rows),'documents':[{'doc':d,**metrics([r for r in rows if r['doc']==d])} for d in model['probe_docs']]}

def aggregate(summaries):
    result={key:sum(s[key] for s in summaries) for key in summaries[0] if isinstance(summaries[0][key],int)
            and key not in ('direction','selected_programs','fit_unique_support_events')}
    for key in ['program_no_copy_hit_doc_ids','program_no_copy_hit_unseen_stem_doc_ids']:
        result[key]=sorted({d for s in summaries for d in s[key]})
    return result

def case(row):
    return {k:v for k,v in row.items() if k not in ['calls','matched_action_indices']} | {
        'matching_calls':[row['calls'][i] for i in row['matched_action_indices']]}
