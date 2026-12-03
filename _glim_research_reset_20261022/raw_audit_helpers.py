"""Independent whole-loss checks; no files are loaded on import."""
import sys,math,importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import expit
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
_reference=None

def reference_probabilities(book,saved,identity,text):
    global _reference
    if _reference is None:
        path=ROOT/'_glim_field_credit_campaign_20261014/case.py';sys.path.insert(0,str(path.parent))
        spec=importlib.util.spec_from_file_location('campaign_original_case',path)
        _reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(_reference)
    old=_reference
    sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
    from check_v2 import dense_reference
    raw=[(identity,[*map(ord,text),0x110000])]
    prepared=old.records(raw,saved['parent'],saved['relations'],old.DirectCodec(book,'JAMO'),old.namespace(book,'JAMO'))
    compiled=old.compile_set(prepared,'JAMO','SPARSE',book,old.FieldPlan(book))
    return np.asarray(dense_reference(compiled,np.asarray(saved['theta']),0)[0])

def dict_probability(d,rho,mix_logit,p0,variant):
    rhos={(int(u),int(v)):float(r) for u,v,r in zip(d['u'],d['v'],rho)}
    counts=Counter();result=[];lam=float(expit(mix_logit))
    for t,(query,target) in enumerate(zip(d['query'],d['targets'])):
        if not counts:q=None
        elif variant in ('CACHE','DIRECT'):
            selected=[(edge,n) for edge,n in counts.items() if edge[0]==query]
            if not selected:selected=list(counts.items())
            weights=[(edge,n if variant=='CACHE' else n*(1-rhos[edge])) for edge,n in selected]
            q=math.fsum(w for edge,w in weights if edge[1]==target)/math.fsum(w for _,w in weights)
        else:
            ra=Counter();ca=Counter();rb=Counter();global_counts=Counter();a={};b={}
            for (u,v),n in counts.items():
                a[u,v]=n*rhos[u,v];b[u,v]=n*(1-rhos[u,v])
                ra[u]+=a[u,v];ca[v]+=a[u,v];rb[u]+=b[u,v];global_counts[v]+=n
            alpha=Counter()
            if ra[query]:
                for (u,v),weight in a.items():
                    if u==query:alpha[v]+=weight/ra[query]
            else:
                total=sum(global_counts.values())
                for v,n in global_counts.items():alpha[v]=n/total
            beta=Counter()
            for (u,v),weight in a.items():beta[u]+=alpha[v]*weight/ca[v]
            q=math.fsum(beta[u]*weight/rb[u] for (u,v),weight in b.items() if v==target)
        result.append(float(p0[t] if q is None else (1-lam)*p0[t]+lam*q))
        counts[query,target]+=1
    return result
