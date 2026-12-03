import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import json,sys,time,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'_glim_online_radix_20261018'))
from model import Codec
from episode_core import Sharing,prepare_episode,probability,objective,explicit_probabilities,fixed

def main():
    start=time.perf_counter();cpu=time.process_time()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    text='가각간나낙난 가각간나낙난! 가각간나낙난 가각간나낙난!'
    checks=[]
    for codec_kind in ('GLIM','PACKED','INTEGER'):
        codec=Codec(codec_kind,book);values=codec.encode(text);anchor=np.full(len(values),.05)
        d=prepare_episode(1,values,anchor,codec)
        for kind in ('NATIVE','SHUFFLE','FREE','DIAGONAL'):
            sharing=Sharing(book,kind,1103);theta=sharing.initial
            ks=sharing.kernels(theta);p=probability(d,ks);ref=explicit_probabilities(values,anchor,codec,ks)
            error=float(np.max(np.abs(p-ref)));assert error<1e-12
            loss,gradient=objective(d,sharing,theta)
            indices=list(range(len(theta))) if kind!='FREE' else [0,1,19,360,361,770,1585]
            largest=0.
            for i in indices:
                plus=theta.copy();minus=theta.copy();plus[i]+=1e-5;minus[i]-=1e-5
                numerical=(objective(d,sharing,plus)[0]-objective(d,sharing,minus)[0])/2e-5
                largest=max(largest,abs(numerical-gradient[i]))
            assert largest<1e-7
            checks.append({'codec':codec_kind,'kind':kind,'max_probability_error':error,'max_gradient_error':largest})
        # Reset and future-edit invariance in raw origin counts.
        again=prepare_episode(1,values,anchor,codec)
        assert all(np.array_equal(d[n],again[n]) for n in ('cy','cn','source','base'))
        edited=values.copy();edited[-4:-1]=[codec.encode('힣')[0]]*3
        changed=prepare_episode(2,edited,anchor,codec)
        assert all(np.array_equal(d[n][:-4],changed[n][:-4]) for n in ('cy','cn','source','base'))
        # Small complete-alphabet normalization at one fixed prefix.
        alphabet=codec.encode('가각간나 !')
        prefix=codec.encode('가각간나 가각간나')[:-1]
        for mode in ('IDENTITY','UNIFORM','NATIVE','SHUFFLE','FREE','DIAGONAL'):
            s=Sharing(book,mode,1103) if mode not in ('IDENTITY','UNIFORM') else None
            ks=s.kernels(s.initial) if s else fixed(mode);total=0.
            for candidate in alphabet:
                seq=prefix+[candidate];a=np.full(len(seq),1/len(alphabet))
                total+=explicit_probabilities(seq,a,codec,ks)[-1]
            assert abs(total-1)<1e-12
    result={'status':'PASS_SYNTHETIC_FRACTIONAL_WRITES_GRADIENT_CAUSALITY_RESET','checks':checks,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
    with (HERE/'CHECK_FINAL.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
