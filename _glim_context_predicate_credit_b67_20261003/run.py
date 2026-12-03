import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,struct
from pathlib import Path
import numpy as np
import core as c
HERE=Path(__file__).resolve().parent;R=HERE.parent;o=c.o

def write_json(path,value):
    with path.open('w',encoding='utf8') as f:json.dump(value,f,indent=2)

def main():
    lock=json.loads((HERE/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);b63=R/'_glim_nested_source_credit_b63_20261003';b64=R/'_glim_one_predicate_domains_b64_20261003';original=json.loads((b63/'RESULT.json').read_text());reference=json.loads((b64/'RESULT.json').read_text());refmap={(e['parent'],e['index']):e for e in reference['entries']}
    data,words,meta=o.dataset();assert meta==original['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];src=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in src['programs'][0]['entries'] if e['support']['eligible']];parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);book=np.asarray(o.codebooks()['TRUE'],dtype=np.uint64);features,desc,perms=c.features(book);np.savez(HERE/'FEATURES.npz',**features);(HERE/'FEATURE_DESCRIPTOR.json').write_text(json.dumps(dict(features=desc,permutations=perms,seed=6401),indent=2));codec=c.prev.c.old.Codec(book);events={e['index']:e for e in c.prev.events(data,ta,codec,eligible)}
    docmap={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];probs={p:arc['PRE_'+p] for p in c.prev.PARENTS};models=[];prepared=[];packets={p:bytearray() for p in c.PROTOCOLS};candidate_count=0
    for e in original['entries']:
        if not e['support_eligible']:continue
        event=events[e['index']];k=e['program']['field'];frames=np.asarray([x['frame'] for x in e['pair_states'][0]],dtype=np.uint64);group=parts['frame_'+str(k)][(event['first']-0xac00).astype(int)];allowed=np.isin(group,frames);fold=np.asarray([docmap[int(d)] for d in event['doc']]);b,z=c.prev.condition(q,probs,event,e['parent']);context=(data['c1'][event['rows']]-0xac00).astype(int);assert np.all((context>=0)&(context<11172));source=(event['phi']>0).astype(int);assert np.array_equal(source,(context%28>0).astype(int));cases=[]
        for j in (0,1):
            use=allowed&(fold==j);cases.append(dict(b=b[use],z=z[use],t=event['t'][use],source=source[use],frame=group[use],glyph=context[use]))
        per_protocol={}
        for protocol in c.PROTOCOLS:
            per_family={};per_protocol[protocol]=per_family
            for family in c.FAMILIES:
                compiled=c.compile_outer(cases,features[family],protocol);per_family[family]=compiled
                for j,m in enumerate(compiled):
                    candidate_count+=len(m['candidate_training'])+1;assert abs(m['baseline_Q']-e['folds'][j]['surrogate']['SHARED_BOTH'])<1e-7
                    gg,hh,nn=np.asarray(m['leaf_G']).sum(axis=0),np.asarray(m['leaf_H']).sum(axis=0),np.asarray(m['leaf_N']).sum(axis=0)
                    for key,a in (('G',gg),('H',hh),('N',nn)):assert np.max(np.abs(a-np.asarray(e['folds'][j][key])))<1e-7
                    packets[protocol].extend(struct.pack('<HBBBBBB',e['index'],c.prev.PARENTS.index(e['parent']),j,c.FAMILIES.index(family),m['feature'] if m['feature']>=0 else 255,m['invert'],len(m['w'])));packets[protocol].extend(np.asarray(m['w'],dtype='<f8').tobytes())
        models.append(dict(index=e['index'],program=e['program'],parent=e['parent'],N=e['N'],models=per_protocol));prepared.append((e,event,allowed,fold,b,z,context,source))
    write_json(HERE/'MODELS.json',models)
    for protocol,packet in packets.items():(HERE/('DEPLOYMENT_'+protocol+'.bin')).write_bytes(packet)
    # All observed-context TRAIN models/packets are finalized before any held score.
    entries=[];checks=[];arrays={};seen=set();source_all=(np.arange(11172)%28>0).astype(int)
    for saved,(e,event,allowed,fold,b,z,context,source) in zip(models,prepared):
        held=[]
        for j in (0,1):
            use=allowed&(fold!=j);scores={p:{} for p in c.PROTOCOLS}
            for protocol in c.PROTOCOLS:
                for family in c.FAMILIES:
                    m=saved['models'][protocol][family][j];leaf=c.leaf_read(m,family,context[use],book,perms,desc);theta=np.asarray(m['w'])[leaf,source[use]];scores[protocol][family]=c.old.old.old.gain(b[use],z[use],event['t'][use],np.ones(int(use.sum())),theta)
            held.append(scores)
        gains={p:{f:sum(x[p][f] for x in held) for f in c.FAMILIES} for p in c.PROTOCOLS};entries.append(dict(**saved,held_folds=held,gains=gains,reference_SHARED=e['gains']['SHARED_BOTH'],reference_PRIVATE=e['gains']['PRIVATE_BOTH'],reference_OUTPUT_TRUE=refmap[e['parent'],e['index']]['gains']['TRUE']))
        k=e['program']['field']
        if e['parent']=='RECENT' and k not in seen:
            seen.add(k);first,second=codec.pairs(e['program']);p=np.arange(1,11175,dtype=float);p/=p.sum()
            for protocol in c.PROTOCOLS:
                for family in c.FAMILIES:
                    m=saved['models'][protocol][family][0];leaf=c.leaf_read(m,family,np.arange(11172),book,perms,desc)
                    for side in range(len(m['w'])):
                        for src in range(2):
                            if not m['reachable'][side][src]:continue
                            g=int(np.flatnonzero((leaf==side)&(source_all==src))[0]);theta=m['w'][side][src];key='dense_'+str(len(checks));arrays[key]=c.prev.c.old.read(p,first,second,theta);checks.append(dict(key=key,index=e['index'],program=e['program'],protocol=protocol,family=family,context_glyph=g,leaf=side,source=src))
    np.savez(HERE/'READ_CHECKS.npz',**arrays);summ,criteria,status=c.summaries(entries);coeff=sum(2*len(m['w']) for e in models for fs in e['models'].values() for ms in fs.values() for m in ms);reachable=sum(int(np.asarray(m['reachable']).sum()) for e in models for fs in e['models'].values() for ms in fs.values() for m in ms)
    out=dict(status=status,criteria=criteria,summaries=summ,entries=entries,synthetic=c.synthetic(features['TRUE']),checks=checks,metadata=meta,fit_whole=len(tr),fit_active=len(ta),models_sha256=o.sha(HERE/'MODELS.json'),features_sha256=o.sha(HERE/'FEATURES.npz'),descriptor_sha256=o.sha(HERE/'FEATURE_DESCRIPTOR.json'),packet_sha256={p:o.sha(HERE/('DEPLOYMENT_'+p+'.bin')) for p in c.PROTOCOLS},read_checks_sha256=o.sha(HERE/'READ_CHECKS.npz'),original_B63_result_sha256=o.sha(b63/'RESULT.json'),original_B63_audit_sha256=o.sha(b63/'AUDIT.json'),original_B64_result_sha256=o.sha(b64/'RESULT.json'),original_B64_audit_sha256=o.sha(b64/'AUDIT.json'),costs=dict(candidate_training_fold_models=candidate_count,selected_models=len(models)*2*len(c.FAMILIES)*len(c.PROTOCOLS),stored_band_coefficient_count=coeff,reachable_band_coefficient_count=reachable,coefficient_payload_bytes=coeff*8,compact_packet_bytes={p:len(v) for p,v in packets.items()},feature_payload_bytes=sum(x.nbytes for x in features.values()),feature_archive_bytes=(HERE/'FEATURES.npz').stat().st_size,descriptor_bytes=(HERE/'FEATURE_DESCRIPTOR.json').stat().st_size,models_diagnostic_file_bytes=(HERE/'MODELS.json').stat().st_size,read_diagnostic_archive_bytes=(HERE/'READ_CHECKS.npz').stat().st_size,reused_query_payload_bytes=q.nbytes,reused_PRE_probability_payload_bytes=sum(x.nbytes for x in probs.values())),claim='Observed c1 contextpredicate full-field residualsharing; CROSSED and structural reachable-cell REFINED diagnostics. ExposedFIT support/PRE, no independentfuture/wholeLM/ownership/totalcost advantage.');write_json(HERE/'RESULT.json',out);print(json.dumps({k:out[k] for k in ('status','criteria','summaries','costs')}))

if __name__=='__main__':main()
