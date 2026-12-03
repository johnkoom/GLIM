import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,struct
from pathlib import Path
import numpy as np
import core as c
HERE=Path(__file__).resolve().parent;R=HERE.parent;o=c.o

def main():
    lock=json.loads((HERE/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    b63=R/'_glim_nested_source_credit_b63_20261003';b64=R/'_glim_one_predicate_domains_b64_20261003'
    original=json.loads((b63/'RESULT.json').read_text());reference=json.loads((b64/'RESULT.json').read_text());refmap={(e['parent'],e['index']):e for e in reference['entries']}
    data,words,meta=o.dataset();assert meta==original['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0]
    source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']]
    parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);features=np.load(b64/'FEATURES.npz',allow_pickle=False);descriptor=json.loads((b64/'FEATURE_DESCRIPTOR.json').read_text());desc=descriptor['features'];perms=descriptor['permutations'];book=np.asarray(o.codebooks()['TRUE'],dtype=np.uint64)
    reps={}
    for k in range(3):
        fr,ix=np.unique(parts['frame_'+str(k)],return_index=True);reps[k]=dict(zip(map(int,fr),map(int,ix)))
    codec=c.prev.c.old.Codec(book);events={e['index']:e for e in c.prev.events(data,ta,codec,eligible)};docmap={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];probs={p:arc['PRE_'+p] for p in c.prev.PARENTS}
    models=[];states={};packets={m:bytearray() for m in c.MODES};prepared=[];candidate_count=0
    for e in original['entries']:
        if not e['support_eligible']:continue
        event=events[e['index']];k=e['program']['field'];frames=np.asarray([x['frame'] for x in e['pair_states'][0]],dtype=np.uint64);glyph=(event['first']-0xac00).astype(int);group=parts['frame_'+str(k)][glyph];allowed=np.isin(group,frames);fold=np.asarray([docmap[int(d)] for d in event['doc']]);b,z=c.prev.condition(q,probs,event,e['parent']);source=(event['phi']>0).astype(int);gi=np.searchsorted(frames,group[allowed]);cases=[]
        for j in (0,1):
            use=allowed&(fold==j);cases.append(dict(b=b[use],z=z[use],t=event['t'][use],source=source[use],gi=np.searchsorted(frames,group[use]),doc=event['doc'][use]))
        per_family={};indices=[reps[k][int(f)] for f in frames];ref=refmap[e['parent'],e['index']]
        for family in c.FAMILIES:
            values=features[str(k)+'_'+family][indices];compiled=c.compile_outer(cases,values);per_family[family]=compiled
            for j,result in enumerate(compiled):
                docs,di,dG,dH,dN=c.statistics(cases[j],len(frames));oldstates=e['pair_states'][j]
                for name,x in (('G',dG),('H',dH),('N',dN)):
                    assert np.max(np.abs(x.sum(axis=0)-np.asarray([s[name] for s in oldstates])))<1e-7
                    if family=='TRUE':states[e['parent']+'_'+str(e['index'])+'_'+str(j)+'_'+name]=x
                if family=='TRUE':states[e['parent']+'_'+str(e['index'])+'_'+str(j)+'_doc_ids']=docs
                oldmodel=ref['models'][family][j];control=result['Q_control'];assert control['feature']==oldmodel['feature'] and control['invert']==oldmodel['invert'];assert abs(control['Q']-oldmodel['Q'])<1e-7
                assert [(x['feature'],x['invert']) for x in control['candidate_training']]==[(x['feature'],x['invert']) for x in oldmodel['candidate_training']];candidate_count+=len(result['candidates'])
                for mode in c.MODES:
                    m=result['selectors'][mode];packets[mode].extend(struct.pack('<HBBBBBB',e['index'],c.prev.PARENTS.index(e['parent']),j,c.FAMILIES.index(family),m['feature'] if m['feature']>=0 else 255,m['invert'],len(m['w'])));packets[mode].extend(np.asarray(m['w'],dtype='<f8').tobytes())
        models.append(dict(index=e['index'],program=e['program'],parent=e['parent'],N=e['N'],models=per_family));prepared.append((e,event,allowed,fold,b,z,glyph))
    (HERE/'MODELS.json').write_text(json.dumps(models,indent=2));np.savez(HERE/'TRAIN_STATS.npz',**states)
    for mode,p in packets.items():(HERE/('DEPLOYMENT_'+mode+'.bin')).write_bytes(p)
    # All TRAIN-only selections, final coefficients and packets are persisted before scoring outerHELD.
    entries=[];checks=[];arrays={};seen=set()
    for saved,(e,event,allowed,fold,b,z,glyph) in zip(models,prepared):
        held=[];ref=refmap[e['parent'],e['index']];k=e['program']['field']
        for j in (0,1):
            use=allowed&(fold!=j);scores={mode:{} for mode in c.MODES}
            for family in c.FAMILIES:
                for mode in c.MODES:
                    m=saved['models'][family][j]['selectors'][mode];leaf=c.old.leaf_read(m,family,k,glyph[use],book,perms,desc);v=np.asarray(m['w'])[leaf,(event['phi'][use]>0).astype(int)];scores[mode][family]=c.old.old.old.gain(b[use],z[use],event['t'][use],np.ones(int(use.sum())),v)
            held.append(scores)
        gains={mode:{f:sum(x[mode][f] for x in held) for f in c.FAMILIES} for mode in c.MODES};entries.append(dict(**saved,held_folds=held,gains=gains,reference_Q=ref['gains'],reference_PRIVATE=e['gains']['PRIVATE_BOTH']))
        if e['parent']=='RECENT' and k not in seen:
            seen.add(k);first,second=codec.pairs(e['program']);p=np.arange(1,11175,dtype=float);p/=p.sum()
            for family in ('TRUE','JAMO_BIN'):
                m=saved['models'][family][0]['selectors']['DOC_CV'];leaf=c.old.leaf_read(m,family,k,first,book,perms,desc);w=np.asarray(m['w'])[leaf]
                for phi in (-1,0,1):
                    theta=(w[:,0]+w[:,1])/2+phi*(w[:,1]-w[:,0])/2;key='dense_'+str(len(checks));arrays[key]=c.prev.c.old.read(p,first,second,theta);checks.append(dict(key=key,index=e['index'],program=e['program'],family=family,phi=phi))
    np.savez(HERE/'READ_CHECKS.npz',**arrays);summ,criteria,status=c.summaries(entries);coeff=sum(2*len(m['selectors'][mode]['w']) for e in models for ms in e['models'].values() for m in ms for mode in c.MODES)
    out=dict(status=status,criteria=criteria,summaries=summ,entries=entries,synthetic=c.synthetic(),checks=checks,metadata=meta,fit_whole=len(tr),fit_active=len(ta),models_sha256=o.sha(HERE/'MODELS.json'),train_stats_sha256=o.sha(HERE/'TRAIN_STATS.npz'),packet_sha256={m:o.sha(HERE/('DEPLOYMENT_'+m+'.bin')) for m in c.MODES},read_checks_sha256=o.sha(HERE/'READ_CHECKS.npz'),original_B63_result_sha256=o.sha(b63/'RESULT.json'),original_B63_audit_sha256=o.sha(b63/'AUDIT.json'),original_B64_result_sha256=o.sha(b64/'RESULT.json'),original_B64_audit_sha256=o.sha(b64/'AUDIT.json'),costs=dict(candidate_training_fold_models=candidate_count,selected_models=len(models)*2*len(c.FAMILIES)*len(c.MODES),band_coefficient_count=coeff,coefficient_payload_bytes=coeff*8,compact_packet_bytes={m:len(p) for m,p in packets.items()},train_stats_payload_bytes=sum(x.nbytes for x in states.values()),train_stats_archive_bytes=(HERE/'TRAIN_STATS.npz').stat().st_size,models_diagnostic_file_bytes=(HERE/'MODELS.json').stat().st_size,read_diagnostic_archive_bytes=(HERE/'READ_CHECKS.npz').stat().st_size,reused_query_payload_bytes=q.nbytes,reused_PRE_probability_payload_bytes=sum(x.nbytes for x in probs.values())),claim='TRAIN-only leave-one-document predictive condition selection with unchanged final fit/pool. Exposed FIT/support/PRE parents only; no independent future/wholeLM/native ownership/totalcost success.');(HERE/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','criteria','summaries','costs')}))

if __name__=='__main__':main()
