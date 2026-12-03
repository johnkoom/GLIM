import json,hashlib,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
H=Path(__file__).resolve().parent
read=lambda n:json.loads((H/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=read('POST_LOCK.json')
for n,v in lock['files'].items():assert sha(H/n)==v
tr=read('TRAIN_RECORDS.json');ev=read('EVAL_RECORDS.json');models=read('MODEL.json');groups=defaultdict(lambda:defaultdict(list))
for r in tr:groups[tuple(r['countkey'])][tuple(r['key'])].append(r)
split=[]
for count,classes in sorted(groups.items()):
    if len(classes)>1:
        split.append(dict(countkey=count,RGS=[dict(key=k,chunks=len(rows),docs=sorted({r['doc'] for r in rows}),positive_copies=sum(any(r['hit']) for r in rows)) for k,rows in sorted(classes.items())]))
rg=next(m for m in models if m['kind']=='RGS');co=next(m for m in models if m['kind']=='COUNT_ROUTE');rmap={tuple(k):np.array(w) for k,w in zip(rg['keys'],rg['weights'])};cmap={tuple(k):np.array(w) for k,w in zip(co['keys'],co['weights'])};default=np.array(rg['global'])
changed_weights=sum(np.max(np.abs(rmap.get(tuple(r['key']),default)-cmap.get(tuple(r['countkey']),default)))>1e-12 for r in ev)
with np.load(H/'PREDICTIONS.npz') as z:
    delta=(z['RGS']-z['COUNT_ROUTE'])/math.log(2);base_delta=(z['RGS']-z['BASE'])/math.log(2)
    masks={
        'actual_unseen_copied_target':np.array([r['unseen_hit'] for r in ev]),
        'all_unique_history':np.array([len(set(r['key']))==len(r['key']) for r in ev]),
        'repeated_history':np.array([len(set(r['key']))<len(r['key']) for r in ev])}
    slices={n:dict(chunks=int(m.sum()),RGS_minus_COUNT_gain_bits=float(delta[m].sum()),RGS_minus_BASE_gain_bits=float(base_delta[m].sum())) for n,m in masks.items()}
report=dict(status='READ_ONLY_SHAPE_DIAGNOSTIC',TRAIN_RGS_keys=len(rmap),TRAIN_count_keys=len(cmap),count_keys_with_multiple_RGS=len(split),split_details=split,EVAL_different_router_weights_chunks=int(changed_weights),EVAL_different_probability_chunks=int(np.sum(np.abs(delta)>1e-12)),slices=slices,result_sha256=sha(H/'RESULT.json'),models_unchanged=True,no_refit=True)
(H/'POST_SHAPE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report,ensure_ascii=False))
