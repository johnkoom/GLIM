"""Descriptive postreview only: reuse stored probabilities, no new predictions."""
import gzip,pickle,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parent;HERE=ROOT/'_glim_research_reset_20261022';OUT=HERE/'campaign_output'
def load(path):
    with gzip.open(path,'rb') as file:return pickle.load(file)
assert json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'))['status']=='COMPLETE'
assert json.loads((OUT/'AUDIT.json').read_text(encoding='utf-8'))['status']=='PASS'
docs=load(OUT/'EVAL.pkl.gz');arms=('NATIVE_FBF','NO_BIT_FBF','CACHE','NATIVE_DIRECT')
pred={name:load(OUT/f'{name}.PRED.pkl.gz') for name in arms}
groups=defaultdict(lambda:{'events':0,'bits':defaultdict(float)});total=0
for doc in docs:
    seen=set();contexts=set();edges=set();older=last=-1;values=[*map(ord,doc['text']),0x110000]
    assert len(values)==len(doc['p0'])
    for t,y in enumerate(values):
        context=(older,last);is_seen=y in seen;known_context=context in contexts
        labels=['all','target_seen' if is_seen else 'target_unseen',
                'context_seen' if known_context else 'context_unseen',
                'edge_seen' if (context,y) in edges else 'edge_unseen',
                'han' if 0xac00<=y<=0xd7a3 else 'eos' if y==0x110000 else 'other']
        probabilities={'BASE':float(doc['p0'][t]),**{name:float(pred[name][doc['id']][t]) for name in arms}}
        for label in labels:
            row=groups[label];row['events']+=1
            for name,p in probabilities.items():row['bits'][name]-=math.log2(p)
        seen.add(y);contexts.add(context);edges.add((context,y));older,last=last,y;total+=1
rows={}
for label,row in groups.items():
    n=row['events'];bits=row['bits']
    rows[label]={'events':n,'fraction':n/total,'group_bpc':{name:value/n for name,value in bits.items()},
                 'whole_bpc_contribution_native_over_base':(bits['BASE']-bits['NATIVE_FBF'])/total,
                 'whole_bpc_contribution_native_over_cache':(bits['CACHE']-bits['NATIVE_FBF'])/total,
                 'whole_bpc_contribution_native_over_no_bit':(bits['NO_BIT_FBF']-bits['NATIVE_FBF'])/total}
result={'status':'POSTHOC_DESCRIPTIVE_ONLY','events':total,'documents':len(docs),'rows':rows,
        'fits':0,'new_predictions':0,'gates_changed':False,
        'limits':'Overlapping partitions; not causal effect attribution or candidate selection, not independent confirmation.'}
path=OUT/'POSTHOC_ERROR_MAP.json'
with path.open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
