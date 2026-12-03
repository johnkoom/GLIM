import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import numpy as np
import core as c
H=Path(__file__).resolve().parent;R=H.parent;o=c.o

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);oldpath=R/'_glim_prequential_field_credit_b58_20261002';old=json.loads((oldpath/'RESULT.json').read_text());assert o.sha(oldpath/'RESULT.json')==json.loads((oldpath/'AUDIT.json').read_text())['result_sha256'];source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.dataset();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];codec=c.prev.c.old.Codec(o.codebooks()['TRUE']);parts=c.partitions(codec);arrays={}
    for k,(frame,fold) in parts.items():arrays['frame_'+str(k)]=frame;arrays['fold_'+str(k)]=fold
    np.savez(H/'PARTITIONS.npz',**arrays);archive=np.load(oldpath/'PROBABILITIES.npz',allow_pickle=False);assert o.sha(oldpath/'PROBABILITIES.npz')==old['probabilities_sha256'];q=archive['query'];probs={p:archive['PRE_'+p] for p in c.prev.PARENTS};evs=c.prev.events(data,ta,codec,eligible);original={(e['parent'],e['kind'],e['index']):e for e in old['entries'] if e['protocol']=='PRE'};records=[]
    for e in evs:
        frame,fold=parts[e['program']['field']];a=(e['first']-0xac00).astype(int);bb=(e['second']-0xac00).astype(int);assert np.array_equal(frame[a],frame[bb]) and np.array_equal(fold[a],fold[bb]);group=frame[a];fl=fold[a];sup=c.support(e['t'],e['phi'],group,fl);assert not(set(map(int,group[fl==0]))&set(map(int,group[fl==1])))
        for par in c.prev.PARENTS:
            b,z=c.prev.condition(q,probs,e,par)
            for kind in ('ROOT','TRUE'):
                f=np.ones(len(e['t'])) if kind=='ROOT' else e['phi'];orig=original[par,kind,e['index']];fit=c.crossfit(b,z,e['t'],f,fl);full=c.gain(b,z,e['t'],f,orig['v']);assert abs(full*np.log(2)-orig['fit_objective_nats']-.5*orig['v']**2)<1e-6;records.append(dict(index=e['index'],program=e['program'],parent=par,kind=kind,N=len(e['t']),support=sup,original_full_v=orig['v'],full_IN_gain_bits=full,**fit))
    summ,criteria,status=c.summaries(records);out=dict(status=status,criteria=criteria,summaries=summ,entries=records,synthetic=c.synthetic(),metadata=meta,fit_whole=len(tr),fit_active=len(ta),partition_sha256=o.sha(H/'PARTITIONS.npz'),original_B58_result_sha256=o.sha(oldpath/'RESULT.json'),original_B58_audit_sha256=o.sha(oldpath/'AUDIT.json'),reused_probability_archive_sha256=o.sha(oldpath/'PROBABILITIES.npz'),original_B60_result_sha256=o.sha(R/'_glim_document_predictive_rank_b60_20261003/RESULT.json'),costs=dict(coefficient_payload_bytes=822*2*8,partition_payload_bytes=sum(x.nbytes for x in arrays.values()),partition_archive_bytes=(H/'PARTITIONS.npz').stat().st_size,reused_query_payload_bytes=q.nbytes,reused_PRE_probability_payload_bytes=sum(p.nbytes for p in probs.values()),reused_archive_file_bytes=(oldpath/'PROBABILITIES.npz').stat().st_size),claim='Native field correction transfer across withheld pair combinations only; parent still uses earlier held-pair observations. ExposedFIT component diagnostic, no whole LM adoption/independentquality/costpass/ownership.');(H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','criteria','summaries','synthetic','costs')}))
if __name__=='__main__':main()
