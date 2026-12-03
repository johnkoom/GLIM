import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,math,time
from pathlib import Path
import numpy as np
from programs import discover,propose,Language,matrix,objective,score_programs,character_filter,COPY
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent

def main():
    start=time.perf_counter();cpu=time.process_time()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    encode=lambda text:tuple(book['native58'][ord(ch)-0xac00] for ch in text)
    train=[(i,[encode(name+'는'),encode(name+'를')]) for i,name in enumerate(('가수','다수','마수'))]
    catalogue,discovery=discover(train)
    assert (encode('는'),encode('를')) in catalogue and (encode('수는'),encode('수를')) in catalogue
    ids={COPY:0};ids.update({key:i+1 for i,key in enumerate(sorted(catalogue))})
    bank=[encode('너라는'),encode('가수는')]
    targets=[encode('너라를'),encode('가수를'),encode('하허호')]
    checks=[]
    for kind in ('NATIVE','SHUFFLE','FREE','NO_BIT','CACHE_FREE'):
        language=Language(book,kind,1103,ids);programs=propose(bank,catalogue,kind=='CACHE_FREE')
        alphabet=sorted(set(sum([p['word'] for p in programs]+targets,())))+[-1,-2]
        p0=1/len(alphabet);h=(len(alphabet)-2)/len(alphabet);groups=[];events=0
        for target in targets:
            observed=target+(-1,);events+=len(observed)
            groups.append({'programs':programs,'target':target,'logbase':len(observed)*math.log(p0),'logboundary':math.log(p0/(1-h))})
        data=matrix(groups,language,events,0.)
        theta=np.random.default_rng(712).normal(0,.01,language.parameters+1);theta[-1]=-2.
        loss,g=objective(theta,data,.0001)
        coordinates=range(len(theta)) if kind not in ('FREE','CACHE_FREE') else (0,1,2,3,20,403,900,2000,len(theta)-1)
        error=0.
        for i in coordinates:
            a=theta.copy();b=theta.copy();a[i]+=1e-5;b[i]-=1e-5
            numeric=(objective(a,data,.0001)[0]-objective(b,data,.0001)[0])/2e-5
            error=max(error,abs(numeric-g[i]))
        assert error<1e-7
        weights=score_programs(programs,language,theta[:-1]);lam=1/(1+math.exp(-theta[-1]));bits=0.
        for target in targets:
            observed=target+(-1,);ps=character_filter(programs,weights,[p0]*len(observed),[h]*len(observed),observed,lambda y:y>=0,lam)
            bits+=sum(-math.log2(p) for p in ps)
        expected=(loss-.0001*np.mean((data['X']@theta[:-1])**2))*events
        assert abs(bits-expected)<1e-9
        # Same-output alternatives must contribute together, not pick one boundary.
        duplicates=sum(p['word']==encode('가수를') for p in programs)
        if kind!='CACHE_FREE':assert duplicates>=2
        prefix=targets[1]
        mass=0.
        for y in alphabet:
            observed=prefix+(y,)
            mass+=character_filter(programs,weights,[p0]*len(observed),[h]*len(observed),observed,lambda v:v>=0,lam)[-1]
        assert abs(mass-1)<1e-10
        checks.append({'kind':kind,'gradient_coordinates':len(list(coordinates)),'max_gradient_error':error,'whole_word_vs_character_bits_error':abs(bits-expected),'next_mass_error':abs(mass-1)})
    result={'status':'PASS_SYNTHETIC_AUTOMATIC_TRANSFORMS_AND_WHOLE_CREDIT','checks':checks,'discovery':discovery,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
    with (HERE/'CHECK.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
