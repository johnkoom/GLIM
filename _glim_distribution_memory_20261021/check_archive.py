import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import time,json,math
from pathlib import Path
import numpy as np
from archive import write_document,read_document,pack,single,MECHANISMS
from learning import PairFeatures,prepare,parameters,objective,predictions
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent

def main():
    started=time.perf_counter();cpu=time.process_time()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    x,a=book['native58'][0],book['native58'][29]
    records=[]
    for i in range(2):
        donors=[]
        for j in range(i+1):
            d={'anchor':x,'age':j+1}
            for m in MECHANISMS:d[m]=np.linspace(.01,.03,8).tolist()
            donors.append(d)
        records.append({'anchor':a,'p0':.02+i*.01,'position':i+1,'donors':donors})
    path=HERE/'SYNTHETIC_ARCHIVE.npz';empty=HERE/'SYNTHETIC_EMPTY.npz'
    diagnostic={'snapshots':3,'point_predictive_fallback_rows_for_han_targets':0}
    write_document(path,records,2.,[.25,.02,.03],diagnostic,1)
    write_document(empty,[],3.,[.125],{'snapshots':0,'point_predictive_fallback_rows_for_han_targets':0},2)
    assert int(read_document(path,'identity')['document_id'])==1 and int(read_document(empty,'full')['document_id'])==2
    checks=[]
    for kind in ('NATIVE','SHUFFLE','FREE','NO_BIT'):
        for mechanism in MECHANISMS:
            features=PairFeatures(book,kind);raw=prepare(records,features,mechanism,3,2.)
            packed=pack([path],features,mechanism);combined=pack([path,empty],features,mechanism)
            restored=single(read_document(path,mechanism),features,mechanism)
            theta=np.random.default_rng(91).normal(0,.01,parameters(raw));theta[-1]=-2.
            expected,g=objective(theta,raw,.00001)
            for actual in (packed,restored):
                loss,gradient=objective(theta,actual,.00001)
                assert abs(loss-expected)<1e-12 and np.max(abs(gradient-g))<1e-12
            empty_data=pack([empty],features,mechanism)
            assert objective(np.zeros(parameters(empty_data)),empty_data)[0]==3.
            assert combined['events']==4 and combined['constant_bits']==5.
            assert np.max(abs(predictions(theta,combined)-predictions(theta,raw)))<1e-15
            checks.append({'kind':kind,'mechanism':mechanism,'loss_error':abs(objective(theta,packed,.00001)[0]-expected)})
    result={'status':'PASS_COMPACT_DOCUMENT_ARCHIVE_PACK_EMPTY_AND_OBJECTIVE_ROUNDTRIP','checks':checks,'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu}
    with (HERE/'CHECK_ARCHIVE.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'status':result['status'],'comparisons':len(checks),'max_loss_error':max(r['loss_error'] for r in checks)}))
if __name__=='__main__':main()
