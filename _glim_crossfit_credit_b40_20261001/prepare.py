"""Fixed metadata/document split and prerequisite checks, before natural fitting."""
import json
from pathlib import Path
import core,preflight
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
run=core.module('b40_preparation',HERE/'run.py')
def main():
    source=preflight.check(core); primitive=run.previous_run.prerequisites(); routing=run.routing_prerequisites(core.codec_load())
    prev=json.loads((ROOT/'_glim_internal_read_b38_20261001/RESULT.json').read_text(encoding='utf8')); data,words,meta=core.old.dataset(); assert meta==prev['metadata']
    tr=np.flatnonzero(np.isin(data['doc'],prev['inner_fit_doc_indices'])); g=np.flatnonzero(data['part']==0); folds={}
    for name,rows,ids in (('inner',tr,prev['inner_fit_doc_indices']),('grow',g,sorted(set(map(int,data['doc'][g]))))):
        ds=core.folds(meta,ids); folds[name]=ds; folds[name+'_counts']=[dict(documents=len(sub),symbols=int(np.isin(data['doc'][rows],sub).sum()),active_symbols=int((np.isin(data['doc'][rows],sub)&(data['q'][rows]>=0)).sum())) for sub in ds]
    (HERE/'FOLDS.json').write_text(json.dumps(folds,indent=2),encoding='utf8'); (HERE/'PREPARE.json').write_text(json.dumps(dict(status='PASS',source=source,primitive=primitive,teacher=routing),indent=2),encoding='utf8'); print(json.dumps({'status':'PASS','fold_counts':{k:v for k,v in folds.items() if k.endswith('_counts')}}))
if __name__=='__main__': main()
