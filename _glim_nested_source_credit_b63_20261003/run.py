import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import numpy as np
import core as c
H=Path(__file__).resolve().parent;R=H.parent;o=c.o

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);b62=R/'_glim_pair_credit_reproducibility_b62_20261003';b58=R/'_glim_prequential_field_credit_b58_20261002';old=json.loads((b62/'RESULT.json').read_text());assert o.sha(b62/'RESULT.json')==json.loads((b62/'AUDIT.json').read_text())['result_sha256'];support=json.loads((b62/'SUPPORT.json').read_text());sup={e['index']:e for e in support};controls={(e['parent'],e['kind'],e['index']):e for e in old['entries']};input=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in input['programs'][0]['entries'] if e['support']['eligible']];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.dataset();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];docmap={int(k):v for k,v in old['document_folds'].items()};parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);arc=np.load(b58/'PROBABILITIES.npz',allow_pickle=False);q=arc['query'];probs={p:arc['PRE_'+p] for p in c.prev.PARENTS};codec=c.prev.c.old.Codec(o.codebooks()['TRUE']);evs=c.prev.events(data,ta,codec,eligible);records=[];checks=[];arrays={};seen=set()
    for e in evs:
        groups=parts['frame_'+str(e['program']['field'])][(e['first']-0xac00).astype(int)];fold=np.asarray([docmap[int(d)] for d in e['doc']]);frames=[g['frame'] for g in sup[e['index']]['groups'] if g['eligible']]
        for par in c.prev.PARENTS:
            b,z=c.prev.condition(q,probs,e,par);estimate=c.estimate(b,z,e['t'],e['phi'],groups,fold,frames);record=dict(index=e['index'],program=e['program'],parent=par,support_eligible=sup[e['index']]['eligible'],**estimate);records.append(record)
            for kind,label in (('ROOT','ROOT'),('TRUE','PURE')):
                oldcase=controls[par,kind,e['index']]
                for prefix in ('SHARED','PRIVATE'):assert abs(oldcase['gains'][prefix]-record['gains'][prefix+'_'+label])<1e-6
            k=e['program']['field']
            if par=='RECENT' and frames and k not in seen:
                seen.add(k);p=np.arange(1,11175,dtype=float);p/=p.sum();first,second=codec.pairs(e['program']);pairframe=parts['frame_'+str(k)][first];st=record['pair_states'][0];beta={s['frame']:s['beta'] for s in st};gamma={s['frame']:s['gamma'] for s in st}
                for mode in ('SHARED','PRIVATE'):
                    for phi in (-1,0,1):
                        theta=record['folds'][0]['beta']+phi*record['folds'][0]['gamma'] if mode=='SHARED' else np.asarray([beta.get(int(g),0.)+phi*gamma.get(int(g),0.) for g in pairframe]);key='dense_'+str(len(checks));arrays[key]=c.prev.c.old.read(p,first,second,theta);checks.append(dict(key=key,mode=mode,index=e['index'],program=e['program'],phi=phi))
    np.savez(H/'READ_CHECKS.npz',**arrays);summ,criteria,gap,status=c.summaries(records);count=sum(2*sum(len(xs) for xs in e['pair_states']) for e in records);out=dict(status=status,criteria=criteria,compact_gap_closed=gap,summaries=summ,entries=records,synthetic=c.synthetic(),checks=checks,metadata=meta,fit_whole=len(tr),fit_active=len(ta),original_B62_result_sha256=o.sha(b62/'RESULT.json'),original_B62_audit_sha256=o.sha(b62/'AUDIT.json'),frozen_support_sha256=o.sha(b62/'SUPPORT.json'),original_B58_result_sha256=o.sha(b58/'RESULT.json'),reused_probability_archive_sha256=o.sha(b58/'PROBABILITIES.npz'),native_partitions_sha256=o.sha(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz'),read_checks_sha256=o.sha(H/'READ_CHECKS.npz'),costs=dict(private_BOTH_band_coefficient_count=count,private_BOTH_coefficient_payload_bytes=count*8,private_BOTH_GHN_payload_bytes=count*24,shared_BOTH_band_coefficient_count=len(records)*4,shared_BOTH_coefficient_payload_bytes=len(records)*4*8,reused_query_payload_bytes=q.nbytes,reused_PRE_probability_payload_bytes=sum(x.nbytes for x in probs.values()),native_partitions_payload_bytes=sum(parts[k].nbytes for k in parts.files),frozen_support_file_bytes=(b62/'SUPPORT.json').stat().st_size,reused_archive_file_bytes=(b58/'PROBABILITIES.npz').stat().st_size,read_diagnostic_archive_bytes=(H/'READ_CHECKS.npz').stat().st_size),claim='Nested source Credit quadratic-surrogate diagnostic with unchanged maximum eventtheta andROOT/PURE submodels; exposedFIT notwholeLM adoption/independentquality/GLIMownership/totalcost claim.');(H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','criteria','compact_gap_closed','summaries','costs')}))
if __name__=='__main__':main()
