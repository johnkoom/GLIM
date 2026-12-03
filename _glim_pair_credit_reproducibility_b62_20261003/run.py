import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import numpy as np
import core as c
H=Path(__file__).resolve().parent;R=H.parent;o=c.o

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);b58=R/'_glim_prequential_field_credit_b58_20261002';b61=R/'_glim_unseen_pair_transfer_b61_20261003';prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());input=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in input['programs'][0]['entries'] if e['support']['eligible']];data,words,meta=o.dataset();tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];order=np.unique(data['doc'][tr]);assert len(order)==51;docmap={int(d):i%2 for i,d in enumerate(order)};parts=np.load(b61/'PARTITIONS.npz',allow_pickle=False);codec=c.prev.c.old.Codec(o.codebooks()['TRUE']);evs=c.prev.events(data,ta,codec,eligible);supports=[]
    for e in evs:
        frames=parts['frame_'+str(e['program']['field'])];e['group']=frames[(e['first']-0xac00).astype(int)];assert np.array_equal(e['group'],frames[(e['second']-0xac00).astype(int)]);e['fold']=np.asarray([docmap[int(d)] for d in e['doc']],dtype=np.int8);sup=c.support(e['t'],e['phi'],e['group'],e['fold'],e['doc']);supports.append(dict(index=e['index'],program=e['program'],**sup));e['support']=sup
    (H/'SUPPORT.json').write_text(json.dumps(supports,indent=2));arc=np.load(b58/'PROBABILITIES.npz',allow_pickle=False);q=arc['query'];probs={p:arc['PRE_'+p] for p in c.prev.PARENTS};records=[];checks=[];arrays={};seen=set()
    for e in evs:
        frames=[g['frame'] for g in e['support']['groups'] if g['eligible']]
        for par in c.prev.PARENTS:
            b,z=c.prev.condition(q,probs,e,par)
            for kind in ('ROOT','TRUE'):
                f=np.ones(len(e['t'])) if kind=='ROOT' else e['phi'];stats=c.estimate(b,z,e['t'],f,e['group'],e['fold'],frames);record=dict(index=e['index'],program=e['program'],parent=par,kind=kind,support_eligible=e['support']['eligible'],**stats);records.append(record);witness=(kind,e['program']['field'])
                if par=='RECENT' and frames and witness not in seen:
                    seen.add(witness);values=[x['v'] for x in stats['pair_states'][0]];p=np.arange(1,11175,dtype=float);p/=p.sum()
                    for phi in (-1,0,1):
                        key='dense_'+str(len(checks));arrays[key]=c.dense(p,codec,e['program'],frames,values,phi);checks.append(dict(key=key,program=e['program'],frames=frames,values=values,phi=phi,kind=kind,index=e['index']))
    np.savez(H/'READ_CHECKS.npz',**arrays);summ,criteria,status=c.summaries(records);statecount=sum(sum(len(xs) for xs in e['pair_states']) for e in records);out=dict(status=status,criteria=criteria,summaries=summ,entries=records,synthetic=c.synthetic(),metadata=meta,fit_whole=len(tr),fit_active=len(ta),document_folds=docmap,support_sha256=o.sha(H/'SUPPORT.json'),read_checks_sha256=o.sha(H/'READ_CHECKS.npz'),checks=checks,original_B58_result_sha256=o.sha(b58/'RESULT.json'),original_B58_audit_sha256=o.sha(b58/'AUDIT.json'),reused_probability_archive_sha256=o.sha(b58/'PROBABILITIES.npz'),original_B61_result_sha256=o.sha(b61/'RESULT.json'),original_B61_audit_sha256=o.sha(b61/'AUDIT.json'),native_partitions_sha256=o.sha(b61/'PARTITIONS.npz'),costs=dict(private_crossfold_coefficient_count=statecount,private_coefficient_payload_bytes=statecount*8,private_GHN_payload_bytes=statecount*24,shared_coefficient_payload_bytes=len(records)*2*8,native_partitions_payload_bytes=sum(parts[k].nbytes for k in parts.files),support_file_bytes=(H/'SUPPORT.json').stat().st_size,read_diagnostic_archive_bytes=(H/'READ_CHECKS.npz').stat().st_size,reused_query_payload_bytes=q.nbytes,reused_PRE_probability_payload_bytes=sum(x.nbytes for x in probs.values()),reused_archive_file_bytes=(b58/'PROBABILITIES.npz').stat().st_size),claim='Pair identity correction reproducibility diagnostic on exposedFIT documents, not a compact shared learner, independent LM quality, GLIMownership or totalcost advantage.');(H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','criteria','summaries','costs')}))
if __name__=='__main__':main()
