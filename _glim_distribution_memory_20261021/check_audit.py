import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import time,json,math
from pathlib import Path
import numpy as np
from audit import independent_prediction,direct_preimage
from snapshots import Donor
from archive import read_document,single,MECHANISMS
from learning import PairFeatures,parameters,predictions
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def main():
    start=time.perf_counter();cpu=time.process_time()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8-sig'));inverse={int(v):i for i,v in enumerate(book['native58'])}
    rng=np.random.default_rng(1103);permutations={1103:[rng.permutation(n) for n in (19,21,28)]};maximum=0.;comparisons=0
    for kind in ('NATIVE','SHUFFLE','FREE','NO_BIT'):
        for mechanism in MECHANISMS:
            record=read_document(HERE/'SYNTHETIC_ARCHIVE.npz',mechanism);data=single(record,PairFeatures(book,kind),mechanism)
            theta=np.random.default_rng(59).normal(0,.1,parameters(data));theta[-1]=-1.
            model={'theta':theta.tolist(),'lambda':1/(1+math.exp(1)),'null':False,'kind':kind,'seed':1103,'mechanism':mechanism}
            q=independent_prediction(record,model,book,inverse,permutations);expected=record['p0'].copy();expected[record['positions']]=predictions(theta,data)
            maximum=max(maximum,float(np.max(abs(q-expected))));comparisons+=len(q)
    p=np.random.default_rng(91).random((19,21,28));p/=p.sum();donor=Donor(p,0,0);preimage_error=0.
    for mask in range(8):
        for target in ((0,0,0),(2,3,4),(18,20,27)):
            for anchor in ((0,0,0),(2,3,4)):
                preimage_error=max(preimage_error,abs(direct_preimage(donor,target,anchor,mask)-donor.probability(target,anchor,mask)))
    assert maximum<1e-12 and preimage_error<1e-12
    result={'status':'PASS_SYNTHETIC_INDEPENDENT_SELECTOR_AND_PREIMAGE_AUDIT_BOUNDARY','selector_probability_checks':comparisons,'selector_max_error':maximum,'preimage_max_error':preimage_error,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
    with (HERE/'CHECK_AUDIT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
