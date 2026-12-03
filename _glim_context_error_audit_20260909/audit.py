import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
import json,math,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent;SRC=HERE.parent/'_glim_residual_condition_20260909'
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=load(HERE/'RESULT.json');orig=load(SRC/'RESULT.json');lock=load(SRC/'MODEL_LOCK.json')
docs=defaultdict(lambda:defaultdict(list));pp=np.load(SRC/'TEST_PROBABILITIES.npz')['65536']
si=orig['names'].index('STRONG');ti=orig['names'].index('TRUE58_RESIDUAL_PAIR')
cnt=Counter();tri=Counter();globalc=Counter()
def events(text):
    s=[-1,-1]+list(map(ord,text))+[0x110000]
    return zip(s,s[1:],s[2:])
for line in (SRC/'TRAIN.jsonl').read_text(encoding='utf8').splitlines():
    for a,b,y in events(json.loads(line)['text']):cnt[a,b]+=1;tri[a,b,y]+=1;globalc[y]+=1
group=defaultdict(lambda:defaultdict(list));cursor=0;allrows=[]
codes=np.load(SRC/'CODEBOOKS.npz')['TRUE58'];m=lock['scales']['65536']['models']['TRUE58_RESIDUAL_PAIR'];bb=[m['bits'][i] for i in m['indices']]
for line in (SRC/'TEST.jsonl').read_text(encoding='utf8').splitlines():
    row=json.loads(line);text=row['text'];intag=False
    for pos,(a,b,y) in enumerate(events(text)):
        idx=cursor;cursor+=1
        if y==0x110000:continue
        char=chr(y);hh=0xac00<=a<=0xd7a3 and 0xac00<=b<=0xd7a3
        run=0
        for c in reversed(text[:pos]):
            if not ('가'<=c<='힣'):break
            run+=1
        if char=='<':intag=True
        tag=intag
        if char=='>':intag=False
        n=cnt[a,b];branch=str(2*((int(codes[a-0xac00])>>bb[0])&1)+((int(codes[b-0xac00])>>bb[1])&1)) if hh else 'INACTIVE'
        labels={'input_gate':'HH_ACTIVE' if hh else 'OTHER_INACTIVE',
                'context_frequency':'0' if n==0 else '1-3' if n<=3 else '4-15' if n<=15 else '16+',
                'past_hangul_run':str(min(run,4)),'branch':branch,
                'target_kind':'SPACE' if char.isspace() else 'HANGUL' if '가'<=char<='힣' else 'OTHER',
                'target_seen':'GLOBAL_UNSEEN' if not globalc[y] else 'CONTEXT_UNSEEN' if not n else 'PAIR_TARGET_UNSEEN' if not tri[a,b,y] else 'PAIR_TARGET_SEEN',
                'tag_region':'TAG_HEURISTIC' if tag else 'OUTSIDE_TAG'}
        base=-math.log2(float(pp[si,idx]));pair=-math.log2(float(pp[ti,idx]));d=base-pair
        values=(base,pair,d,max(d,0),min(d,0));allrows.append(values)
        for g,key in labels.items():group[g][key].append(values)
        docs[row['document_id']][str(min(run,4))].append(d)
assert cursor==pp.shape[1]
maxerr=0.;cells=0
keys=['strong_bits','pair_bits','gain_bits','positive_bits','negative_bits']
for g,parts in group.items():
    for key,values in parts.items():
        old=r['groups'][g][key];assert len(values)==old['chars']
        for j,metric in enumerate(keys):
            diff=abs(math.fsum(v[j] for v in values)-old[metric]);maxerr=max(maxerr,diff);cells+=1
assert maxerr<1e-7
perdoc={doc:{run:dict(chars=len(ds),gain_bits=math.fsum(ds)) for run,ds in parts.items()} for doc,parts in docs.items()}
signs={run:dict(positive=sum(parts.get(run,{}).get('gain_bits',0)>1e-10 for parts in perdoc.values()),
               negative=sum(parts.get(run,{}).get('gain_bits',0)<-1e-10 for parts in perdoc.values()),
               zero=sum(abs(parts.get(run,{}).get('gain_bits',0))<=1e-10 for parts in perdoc.values())) for run in ('2','3','4')}
assert all(sha(SRC/name)==value for name,value in r['source'].items())
out=dict(status='PASS',independent_implementation=True,partition_metric_checks=cells,max_bits_error=maxerr,
         per_document_run_gain=perdoc,run_sign_counts=signs,source_unchanged=True,
         interpretation='Exploratory breakdown of the same exposed test; document signs are not independent reruns.')
with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(dict(status='PASS',cells=cells,max_bits_error=maxerr,run_sign_counts=signs)))
