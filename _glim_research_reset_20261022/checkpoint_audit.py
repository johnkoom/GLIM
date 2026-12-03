"""Nonzero checkpoint/new-document equivalence. No fitting or natural input."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from typed_edges import Features,compile_document,objective,EPS
from checkpoint import save,load,fixed_for
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
out=HERE/'checkpoint_audit_output';out.mkdir(exist_ok=False);errors={}
for kind in ('NATIVE','SHUFFLE','FREE','NO_BIT'):
    f=Features(book,kind);theta=np.random.default_rng(222).normal(0,.07,f.width+1)
    for variant in ('FBF','UNTYPED','RANDOM'):
        path=out/f'{kind}_{variant}.npz';save(path,theta,book,kind,variant)
        restored,meta,random_theta=load(path,book)
        maxima=[0.,0.,0.]
        for text in ('가나 다나 가라! 가나','힣A 나! 힣A 나?'):
            d=compile_document(text,f);p0=np.full(len(d['values']),1/1112065.)
            random_original=np.random.default_rng(1701).normal(0,.1,f.width)
            before_fixed=.5 if variant=='UNTYPED' else EPS+(1-2*EPS)*expit(d['F']@random_original) if variant=='RANDOM' else None
            value,g,p=objective(theta,d,p0,fixed=before_fixed,trace=True)
            for codec in ('GLIM','PACKED','INTEGER'):
                alt=compile_document(text,Features(book,kind,codec))
                av,ag,ap=objective(restored,alt,p0,fixed=fixed_for(meta,random_theta,alt),trace=True)
                maxima=[max(maxima[0],abs(value-av)),max(maxima[1],float(np.max(np.abs(g-ag)))),
                        max(maxima[2],float(np.max(np.abs(np.asarray(p)-ap))))]
        assert max(maxima)<1e-12,(kind,variant,maxima)
        errors[f'{kind}_{variant}']=maxima
with (out/'RESULT.json').open('x',encoding='utf-8') as file:json.dump({'status':'PASS','loss_gradient_probability_errors':errors,'natural_inputs':0,'fits':0},file,indent=2)
print(json.dumps(errors))
