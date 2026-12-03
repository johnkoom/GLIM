"""No fitting: audit actual feature compiler with changed future suffix."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from typed_edges import Features,compile_document,objective,EPS
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
prefix='가나 다나 가라 다마! '
errors={}
for kind in ('NATIVE','SHUFFLE','FREE','NO_BIT'):
    feat=Features(book,kind)
    model=np.load(HERE/'rehearsal_output_v2'/f'{kind}_FBF.npz',allow_pickle=False)['parameters']
    ds=[compile_document(prefix+tail,feat) for tail in ('가나 다나','힣A 中?')]
    for variant in ('FBF','DIRECT','CACHE','RANDOM'):
        predictions=[]
        for d in ds:
            fixed=EPS+(1-2*EPS)*expit(d['F']@np.random.default_rng(1701).normal(0,.1,feat.width)) if variant=='RANDOM' else None
            mechanism=variant if variant in ('DIRECT','CACHE') else 'FBF'
            predictions.append(objective(model,d,np.full(len(d['values']),1/1112065),mechanism,fixed,True)[2][:len(prefix)])
        err=float(np.max(np.abs(np.asarray(predictions[0])-predictions[1])))
        assert err<1e-12,(kind,variant,err)
        errors[f'{kind}_{variant}']=err
path=HERE/'PREFIX_AUDIT.json'
with path.open('x',encoding='utf-8') as f:json.dump({'status':'PASS','max_errors':errors,'fits':0},f,indent=2)
print(json.dumps(errors))
