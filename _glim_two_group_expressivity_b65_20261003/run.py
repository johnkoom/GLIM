import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math
from pathlib import Path
import numpy as np
import core as c
H=Path(__file__).resolve().parent;R=H.parent;o=c.o

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);b63=R/'_glim_nested_source_credit_b63_20261003';b64=R/'_glim_one_predicate_domains_b64_20261003';old=json.loads((b63/'RESULT.json').read_text());reference=json.loads((b64/'RESULT.json').read_text());refmodels=json.loads((b64/'MODELS.json').read_text());refmap={(e['parent'],e['index']):e for e in refmodels};refresults={(e['parent'],e['index']):e for e in reference['entries']};features=np.load(b64/'FEATURES.npz',allow_pickle=False);parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);rep={}
    for k in range(3):
        fr,ix=np.unique(parts['frame_'+str(k)],return_index=True);rep[k]=dict(zip(map(int,fr),map(int,ix)))
    models=[];totalcandidates=0
    for e in old['entries']:
        folds=[];frames=[x['frame'] for x in e['pair_states'][0]];rmodel=refmap[e['parent'],e['index']];compiled=c.compile_states(e['pair_states'],[x['search_penalty_nats'] for x in rmodel['models']['TRUE']]);values=features[str(e['program']['field'])+'_TRUE'][[rep[e['program']['field']][f] for f in frames]]
        for j in (0,1):
            states=e['pair_states'][j];G=np.asarray([s['G'] for s in states],dtype=float).reshape(-1,2);H_=np.asarray([s['H'] for s in states],dtype=float).reshape(-1,2);N=np.asarray([s['N'] for s in states],dtype=int).reshape(-1,2);pool=c.enumerate_candidates(G,H_,N);bymask={x['mask']:x for x in pool};true=rmodel['models']['TRUE'][j]
            for t in true['candidate_training']:
                assignment=values[:,t['feature']]^t['invert'];mask=sum(int(assignment[i])<<(i-1) for i in range(1,len(frames)));assert mask in bymask and abs(bymask[mask]['Q']-t['Q'])<1e-7
            assert max(x['Q'] for x in pool)>=true['Q']-1e-7;totalcandidates+=len(pool);folds.append(dict(train_fold=j,frames=frames,feasible_partitions=len(pool)-1,candidates=[dict(mask=x['mask'],Q=x['Q']) for x in pool],TRAIN_MATCHED=compiled[j]['TRAIN_MATCHED'],TRAIN_ACCOUNTED=compiled[j]['TRAIN_ACCOUNTED'],TRUE_training_Q=true['Q'],TRUE_training_penalty=true['search_penalty_nats']))
        models.append(dict(index=e['index'],program=e['program'],parent=e['parent'],support_eligible=e['support_eligible'],N=e['N'],folds=folds))
    (H/'MODELS.json').write_text(json.dumps(models,indent=2))
    # Exhaustive TRAIN choices are finalized before any held event is scored.
    data,words,meta=o.dataset();assert meta==old['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];input=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in input['programs'][0]['entries'] if e['support']['eligible']];codec=c.prev.c.old.Codec(np.asarray(o.codebooks()['TRUE'],dtype=np.uint64));evs={e['index']:e for e in c.prev.events(data,ta,codec,eligible)};docmap={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];probs={p:arc['PRE_'+p] for p in c.prev.PARENTS};records=[];checks=[];dense={};seen=set();maxpool=0
    for e,saved in zip(old['entries'],models):
        event=evs[e['index']];k=e['program']['field'];group=parts['frame_'+str(k)][(event['first']-0xac00).astype(int)];frames=np.asarray(saved['folds'][0]['frames'],dtype=np.uint64);allowed=np.isin(group,frames);docfold=np.asarray([docmap[int(d)] for d in event['doc']]);b,z=c.prev.condition(q,probs,event,e['parent']);fs=[];gain_total={m:0. for m in ('TRAIN_MATCHED','TRAIN_ACCOUNTED','ORACLE_SELECTION')};rref=refresults[e['parent'],e['index']]
        for j in (0,1):
            states=e['pair_states'][j];G=np.asarray([s['G'] for s in states],dtype=float).reshape(-1,2);H_=np.asarray([s['H'] for s in states],dtype=float).reshape(-1,2);N=np.asarray([s['N'] for s in states],dtype=int).reshape(-1,2);pool=c.enumerate_candidates(G,H_,N);maxpool=max(maxpool,len(pool));use=allowed&(docfold!=j);gi=np.searchsorted(frames,group[use]);scores=[dict(mask=x['mask'],held_gain_bits=c.actual_gain(b[use],z[use],event['t'][use],event['phi'][use],gi,x)) for x in pool];oracle=max(scores,key=lambda x:(x['held_gain_bits'],-x['mask']));bymask={x['mask']:x for x in pool};oramodel=dict(**bymask[oracle['mask']],held_gain_bits=oracle['held_gain_bits']);assert oracle['held_gain_bits']>=rref['held_folds'][j]['TRUE']-1e-7;foldrecord=dict(**saved['folds'][j],ORACLE_SELECTION=oramodel,candidate_held_scores=scores,TRUE_held_gain_bits=rref['held_folds'][j]['TRUE'],held_N=int(use.sum()))
            for mode in ('TRAIN_MATCHED','TRAIN_ACCOUNTED'):
                model=foldrecord[mode];gain=next(s['held_gain_bits'] for s in scores if s['mask']==model['mask']);foldrecord[mode]=dict(**model,held_gain_bits=gain);gain_total[mode]+=gain
            gain_total['ORACLE_SELECTION']+=oracle['held_gain_bits'];fs.append(foldrecord)
        records.append(dict(index=e['index'],program=e['program'],parent=e['parent'],support_eligible=e['support_eligible'],N=e['N'],folds=fs,gains=gain_total,reference_TRUE_gain_bits=rref['gains']['TRUE'],reference_PRIVATE_gain_bits=e['gains']['PRIVATE_BOTH']))
        if e['parent']=='RECENT' and len(frames)>=4 and k not in seen:
            seen.add(k);first,second=codec.pairs(e['program']);p=np.arange(1,11175,dtype=float);p/=p.sum();index={int(g):i for i,g in enumerate(frames)};gids=parts['frame_'+str(k)][first]
            for mode in ('TRAIN_MATCHED','ORACLE_SELECTION'):
                model=fs[0][mode];w=np.asarray(model['w']);privatebeta=[];privategamma=[]
                for g in gids:
                    i=index.get(int(g));leaf=0 if model['mask']<0 or i is None or i==0 else (model['mask']>>(i-1))&1;ww=np.asarray(e['folds'][0]['w']) if i is None else w[leaf];privatebeta.append(float(ww.sum()/2));privategamma.append(float((ww[1]-ww[0])/2))
                for phi in (-1,1):
                    key='dense_'+str(len(checks));dense[key]=c.prev.c.old.read(p,first,second,np.asarray(privatebeta)+phi*np.asarray(privategamma));checks.append(dict(key=key,index=e['index'],program=e['program'],mode=mode,phi=phi))
    np.savez(H/'READ_CHECKS.npz',**dense);summ,criteria,status=c.summaries(records);traincoef=sum(2*len(x[m]['w']) for e in models for x in e['folds'] for m in ('TRAIN_MATCHED','TRAIN_ACCOUNTED'));membership=sum(len(x['frames']) for e in models for x in e['folds']);out=dict(status=status,criteria=criteria,summaries=summ,entries=records,synthetic=c.synthetic(),checks=checks,metadata=meta,fit_whole=len(tr),fit_active=len(ta),models_sha256=o.sha(H/'MODELS.json'),read_checks_sha256=o.sha(H/'READ_CHECKS.npz'),original_B63_result_sha256=o.sha(b63/'RESULT.json'),original_B63_audit_sha256=o.sha(b63/'AUDIT.json'),original_B64_result_sha256=o.sha(b64/'RESULT.json'),original_B64_audit_sha256=o.sha(b64/'AUDIT.json'),costs=dict(total_scored_candidate_fold_models=totalcandidates,max_candidate_pool=maxpool,TRAIN_band_coefficient_count=traincoef,TRAIN_coefficient_payload_bytes=traincoef*8,pair_frame_identity_payload_bytes=membership*8,models_diagnostic_file_bytes=(H/'MODELS.json').stat().st_size,read_diagnostic_archive_bytes=(H/'READ_CHECKS.npz').stat().st_size,reused_query_payload_bytes=q.nbytes,reused_PRE_probability_payload_bytes=sum(v.nbytes for v in probs.values())),claim='Exhaustive2groupTRAIN-coefficient family diagnostic. TRAIN_MATCHED underaccountssearch, ORACLE held-answerinformedselection notlearnedmodel. Identitylookupcost/unseenpair/default/wholeLM/ownership unverified.');(H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','criteria','summaries','costs')}))
if __name__=='__main__':main()
