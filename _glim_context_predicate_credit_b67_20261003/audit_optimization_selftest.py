"""No corpus: exact rational check of context aggregation used by pending audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def main():
    direct=module('direct_b67',HERE/'audit.py');aggregate=module('aggregate_b67',HERE/'audit_aggregate.py');glyphs=np.asarray([0,1,2,28,29,588,589,617]);indices=np.repeat(np.arange(8),12);cg=glyphs[indices];B=np.tile(np.asarray([1,2,3,3,2,1,1,3,2,2,1,3]),8);T=(np.arange(len(cg))%3!=0).astype(int);count=0;maxerr=0.
    for variant in range(3):
        order=np.arange(len(cg))[::-1] if variant==1 else np.arange(len(cg));target=1-T if variant==2 else T;case=dict(glyph=cg[order],source=(cg[order]%28>0).astype(int),frame=np.arange(len(cg))[order]%4,b=B[order]/4,z=(4-B[order])/4,t=target[order]);aggregate.CACHE.clear()
        for mask in range(-1,128):
            pattern=np.zeros(8,dtype=int) if mask<0 else np.asarray([0]+[(mask>>(i-1))&1 for i in range(1,8)]);leaf=pattern[indices[order]];f=-1 if mask<0 else 0;reachable=np.ones((1 if f<0 else 2,2),dtype=bool);raw=direct.fit(case,leaf,reachable,f,0);fast=aggregate.fit(case,leaf,reachable,f,0);exactQ=Fraction(0)
            assert raw['leaf_N']==fast['leaf_N']
            for side in range(len(reachable)):
                for src in range(2):
                    rows=np.flatnonzero((leaf==side)&(case['source']==src));g=Fraction(sum(int(target[order[i]])*4-int(B[order[i]]) for i in rows),4);h=Fraction(sum(int(B[order[i]])*(4-int(B[order[i]])) for i in rows),16);w=max(Fraction(-1),min(Fraction(1),g/(h+Fraction(1,2))));exactQ+=g*w-(h+Fraction(1,2))*w*w/2
                    assert fast['leaf_N'][side][src]==len(rows)
                    for key,exact in (('leaf_G',g),('leaf_H',h),('w',w)):
                        err=max(abs(raw[key][side][src]-float(exact)),abs(fast[key][side][src]-float(exact)));maxerr=max(maxerr,err);assert err<1e-12
            err=max(abs(raw['Q']-float(exactQ)),abs(fast['Q']-float(exactQ)));maxerr=max(maxerr,err);assert err<1e-12;count+=1
    assert count==387
    bad={k:v.copy() for k,v in case.items()};bad['source'][0]=1-bad['source'][0];rejected=False
    try:aggregate.context_statistics(bad)
    except AssertionError:rejected=True
    assert rejected
    out=dict(status='EXACT_RATIONAL_AGGREGATION_SELFTEST_PASS',fixtures=3,partitions_including_NONE=387,rows_per_fixture=len(cg),max_error=maxerr,invalid_coda_source_rejected=True,no_corpus_or_natural_learning=True,full_B67_audit_completed=False,aggregate_script_sha256=hashlib.sha256((HERE/'audit_aggregate.py').read_bytes()).hexdigest());(HERE/'AUDIT_OPTIMIZATION_SELFTEST.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))

if __name__=='__main__':main()
