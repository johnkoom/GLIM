import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,struct
from pathlib import Path
import numpy as np
import core as c
H=Path(__file__).resolve().parent;R=H.parent;o=c.o

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);b63=R/'_glim_nested_source_credit_b63_20261003';old=json.loads((b63/'RESULT.json').read_text());assert o.sha(b63/'RESULT.json')==json.loads((b63/'AUDIT.json').read_text())['result_sha256'];book=np.asarray(o.codebooks()['TRUE'],dtype=np.uint64);features,desc,perms=c.features(book);np.savez(H/'FEATURES.npz',**features);(H/'FEATURE_DESCRIPTOR.json').write_text(json.dumps(dict(features=desc,permutations=perms,seed=6401),indent=2));parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);representatives={}
    for k in range(3):
        frame,ix=np.unique(parts['frame_'+str(k)],return_index=True);representatives[k]=dict(zip(map(int,frame),map(int,ix)))
    models=[];packet=bytearray()
    for e in old['entries']:
        k=e['program']['field'];frames=[s['frame'] for s in e['pair_states'][0]];rep=[representatives[k][f] for f in frames];perfamily={}
        for family in c.FAMILIES:
            fs=[];values=features[str(k)+'_'+family][rep];compiled=c.compile_states(e['pair_states'],values)
            for j in (0,1):
                states=e['pair_states'][j];G=np.asarray([s['G'] for s in states],dtype=float).reshape(-1,2);H_=np.asarray([s['H'] for s in states],dtype=float).reshape(-1,2);N=np.asarray([s['N'] for s in states],dtype=int).reshape(-1,2);model=compiled[j];fs.append(model);packet.extend(struct.pack('<HBBBBBB',e['index'],c.prev.PARENTS.index(e['parent']),j,c.FAMILIES.index(family),model['feature'] if model['feature']>=0 else 255,model['invert'],len(model['w'])));packet.extend(np.asarray(model['w'],dtype='<f8').tobytes())
            perfamily[family]=fs
        models.append(dict(index=e['index'],program=e['program'],parent=e['parent'],support_eligible=e['support_eligible'],N=e['N'],models=perfamily))
    (H/'MODELS.json').write_text(json.dumps(models,indent=2));(H/'DEPLOYMENT.bin').write_bytes(packet)
    # All model choices and compact packets are finalized before scoring held labels.
    data,words,meta=o.dataset();assert meta==old['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];support=json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/SUPPORT.json').read_text());sup={e['index']:e for e in support};docmap={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};codec=c.prev.c.old.Codec(book);evs={e['index']:e for e in c.prev.events(data,ta,codec,eligible)};arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];probs={p:arc['PRE_'+p] for p in c.prev.PARENTS};records=[];checks=[];arrays={};seen=set()
    for saved,e in zip(models,old['entries']):
        event=evs[e['index']];k=e['program']['field'];glyph=(event['first']-0xac00).astype(int);group=parts['frame_'+str(k)][glyph];frames=[g['frame'] for g in sup[e['index']]['groups'] if g['eligible']];allowed=np.isin(group,frames);fold=np.asarray([docmap[int(d)] for d in event['doc']]);b,z=c.prev.condition(q,probs,event,e['parent']);source=(event['phi']>0).astype(int);heldscores=[]
        for j in (0,1):
            use=allowed&(fold!=j);scores={}
            for family in c.FAMILIES:
                model=saved['models'][family][j];leaf=c.leaf_read(model,family,k,glyph[use],book,perms,desc);w=np.asarray(model['w']);theta=w[leaf,source[use]];scores[family]=c.old.old.gain(b[use],z[use],event['t'][use],np.ones(int(use.sum())),theta)
            heldscores.append(scores)
        gains={f:sum(s[f] for s in heldscores) for f in c.FAMILIES};records.append(dict(**saved,gains=gains,held_folds=heldscores,reference_SHARED_BOTH_gain_bits=e['gains']['SHARED_BOTH'],reference_PRIVATE_BOTH_gain_bits=e['gains']['PRIVATE_BOTH']))
        if e['parent']=='RECENT' and frames and k not in seen:
            seen.add(k);first,second=codec.pairs(e['program']);p=np.arange(1,11175,dtype=float);p/=p.sum()
            for family in ('TRUE','JAMO_BIN'):
                model=saved['models'][family][0];leaf=c.leaf_read(model,family,k,first,book,perms,desc);w=np.asarray(model['w'])[leaf]
                for phi in (-1,0,1):
                    theta=(w[:,0]+w[:,1])/2+phi*(w[:,1]-w[:,0])/2;key='dense_'+str(len(checks));arrays[key]=c.prev.c.old.read(p,first,second,theta);checks.append(dict(key=key,index=e['index'],program=e['program'],family=family,phi=phi))
    np.savez(H/'READ_CHECKS.npz',**arrays);summ,criteria,status=c.summaries(records);count=sum(2*len(m['w']) for e in models for fs in e['models'].values() for m in fs);out=dict(status=status,criteria=criteria,summaries=summ,entries=records,synthetic=c.synthetic(),checks=checks,metadata=meta,fit_whole=len(tr),fit_active=len(ta),models_sha256=o.sha(H/'MODELS.json'),packet_sha256=o.sha(H/'DEPLOYMENT.bin'),features_sha256=o.sha(H/'FEATURES.npz'),descriptor_sha256=o.sha(H/'FEATURE_DESCRIPTOR.json'),read_checks_sha256=o.sha(H/'READ_CHECKS.npz'),original_B63_result_sha256=o.sha(b63/'RESULT.json'),original_B63_audit_sha256=o.sha(b63/'AUDIT.json'),costs=dict(canonical_codebook_payload_bytes=book.nbytes,role_permutation_payload_bytes=sum(len(p) for p in perms),band_coefficient_count=count,coefficient_payload_bytes=count*8,compact_packet_bytes=len(packet),feature_payload_bytes=sum(v.nbytes for v in features.values()),feature_archive_bytes=(H/'FEATURES.npz').stat().st_size,feature_descriptor_bytes=(H/'FEATURE_DESCRIPTOR.json').stat().st_size,models_diagnostic_file_bytes=(H/'MODELS.json').stat().st_size,read_diagnostic_archive_bytes=(H/'READ_CHECKS.npz').stat().st_size,reused_query_payload_bytes=q.nbytes,reused_PRE_probability_payload_bytes=sum(v.nbytes for v in probs.values()),reused_parent_archive_file_bytes=(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz').stat().st_size),claim='One learned invariant-field predicate shares nestedsourceCredit; no per-pair identity guard in compact packet. Qualityscore on exposed supportedFIT docs only, not wholeLM/independentquality/GLIMownership/totalcost advantage.');(H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','criteria','summaries','costs')}))
if __name__=='__main__':main()
