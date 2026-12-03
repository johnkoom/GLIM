import core as c
import math,json
import numpy as np
lock=c.read(c.H/'LOCK.json')
for n,v in lock['inputs'].items():assert c.sha(c.ROOT/n)==v
for n,v in lock['code'].items():assert c.sha(c.H/n)==v
books=c.codebooks();np.savez_compressed(c.H/'CODEBOOK.npz',**books)
tr=c.read(c.OLD/'TRAIN_RECORDS.json');reads=c.trace(tr);p=c.common(tr);positive=np.array([any(r['hit']) for r in tr]);models={};traces={};support={};trainmatches={}
with np.load(c.OLD/'TRAIN_L.npz') as z:L=z['L']
for kind in c.KINDS:
    M,E=c.matches(reads,books,kind);pi,trace=c.fit(M,p,L,positive);models[kind]=pi;traces[kind]=trace;trainmatches[kind]=M
    support[kind]=dict(programmes=M.shape[1],experts=len(pi),TRAIN_match_incidence=int(M.sum()),TRAIN_chunks_matched=int(M.any(axis=(1,2)).sum()),TRAIN_positive_chunks_matched=int(M[positive].any(axis=(1,2)).sum()),TRAIN_nonzero_program_distance_cells=int(M[positive].any(axis=0).sum()),root_weight=float(pi[0]))
c.save('TRAIN_READS.json',reads);c.save('PROGRAMMES.json',{k:c.programmes(k) for k in c.KINDS});c.save('FIT_TRACES.json',traces);np.savez_compressed(c.H/'MODELS.npz',**models);np.savez_compressed(c.H/'TRAIN_MATCHES.npz',**trainmatches)
assert np.array_equal(trainmatches['TRUE'],trainmatches['JAMO']) and np.array_equal(models['TRUE'],models['JAMO'])
c.save('TRAIN_FREEZE.json',dict(files={n:c.sha(c.H/n) for n in ['CODEBOOK.npz','TRAIN_READS.json','PROGRAMMES.json','FIT_TRACES.json','MODELS.npz','TRAIN_MATCHES.npz']},EVAL_semantic_content_not_used=True))
# Development EVAL is read only after the above frozen TRAIN artifacts.
ev=c.read(c.OLD/'EVAL_RECORDS.json');er=c.trace(ev);ep=c.common(ev)
with np.load(c.OLD/'EVAL_L.npz') as z:EL=z['L']
with np.load(c.OLD/'PREDICTIONS.npz') as z:pred={'COUNT_ROUTE':z['COUNT_ROUTE']}
theta={};ematches={};eligible_true=None
for kind in c.KINDS:
    M,E=c.matches(er,books,kind);ematches[kind]=M;theta[kind]=c.distribution(models[kind],M,ep);pred[kind]=c.score(theta[kind],EL)
    support[kind].update(EVAL_match_incidence=int(M.sum()),EVAL_chunks_matched=int(M.any(axis=(1,2)).sum()))
    if kind=='TRUE':eligible_true=E
SM=c.swap_eligible(ematches['TRUE'],eligible_true);theta['TRUE_SWAP']=c.distribution(models['TRUE'],SM,ep);pred['TRUE_SWAP']=c.score(theta['TRUE_SWAP'],EL);ematches['TRUE_SWAP']=SM
assert np.array_equal(ematches['TRUE'],ematches['JAMO']) and np.array_equal(pred['TRUE'],pred['JAMO'])
hits=np.array([any(r['hit']) for r in ev]);unseen=np.array([r['unseen_pool'] for r in ev]);newhit=np.array([r['unseen_hit'] for r in ev]);doc=np.array([r['doc'] for r in ev]);docs=sorted(set(doc.tolist()));scores={};root=pred['COUNT_ROUTE'];ln2=math.log(2)
for k,ll in pred.items():
    gain=(ll-root)/ln2;scores[k]=dict(BPC=float(-ll.sum()/ln2/40088),loss_bits=float(-ll.sum()/ln2),gain_bits_vs_COUNT=float(gain.sum()),unseen_pool_gain_bits_vs_COUNT=float(gain[unseen].sum()),positive_gain_bits_vs_COUNT=float(gain[hits].sum()),negative_gain_bits_vs_COUNT=float(gain[~hits].sum()),unseen_hit_gain_bits_vs_COUNT=float(gain[newhit].sum()),per_doc_gain_bits_vs_COUNT=[float(gain[doc==d].sum()) for d in docs])
    assert np.max(np.abs(gain[~hits]))<1e-10
controls=['COUNT_ROUTE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','TRUE_SWAP'];perdoc=np.array([scores['TRUE']['per_doc_gain_bits_vs_COUNT']])-np.array([scores[k]['per_doc_gain_bits_vs_COUNT'] for k in controls]);rng=np.random.default_rng(7901);indices=rng.integers(0,len(docs),(2000,len(docs)));draws=perdoc[:,indices].sum(axis=2);ci_count=np.quantile(draws[0],[.025,.975]).tolist();ci_best=np.quantile(draws.min(axis=0),[.025,.975]).tolist()
newwords={r['w'] for r in ev if r['unseen_hit']};newdocs={r['doc'] for r in ev if r['unseen_hit']}
gates=dict(sample=len(newwords)>=20 and len(newdocs)>=8,whole=all(scores['TRUE']['loss_bits']<scores[k]['loss_bits'] for k in controls),unseen_pool=all(scores['TRUE']['unseen_pool_gain_bits_vs_COUNT']>scores[k]['unseen_pool_gain_bits_vs_COUNT'] for k in controls),doc_COUNT_CI=ci_count[0]>0,doc_best_control_CI=ci_best[0]>0)
status='INCONCLUSIVE_SAMPLE' if not gates['sample'] else 'LIMITED_JOINT_BINDING_GAIN' if all(gates.values()) else 'NO_GAIN_IN_JOINT_BINDING_SCOPE'
c.save('EVAL_READS.json',er);np.savez_compressed(c.H/'EVAL_MATCHES.npz',**ematches);np.savez_compressed(c.H/'EVAL_THETA.npz',**theta);np.savez_compressed(c.H/'PREDICTIONS.npz',**pred)
c.save('RESULT.json',dict(status=status,gates=gates,scores=scores,TRUE_COUNT_doc_CI_bits=ci_count,TRUE_best_control_doc_CI_bits=ci_best,support=support,TRAIN_chunks=len(tr),TRAIN_copy_positive_chunks=int(positive.sum()),EVAL_chunks=len(ev),EVAL_copy_positive_chunks=int(hits.sum()),unseen_copy_word_types=len(newwords),unseen_copy_docs=len(newdocs),TRUE_SWAP_changed_chunk_programmes=int(np.any(ematches['TRUE']!=SM,axis=2).sum()),JAMO_match_fit_prediction_exactly_equal=True,scope='joint conditional-copy program/source selection, shared complete fields; no GLIM-owned quality/semantic discovery/total-cost/Transformer claim',stage2_checklist_percent=83,goal_percent=0))
print(json.dumps(dict(status=status,gates=gates,BPC={k:s['BPC'] for k,s in scores.items()},extra_bits={k:s['gain_bits_vs_COUNT'] for k,s in scores.items()},COUNT_CI=ci_count,best_CI=ci_best,support=support),ensure_ascii=False))
