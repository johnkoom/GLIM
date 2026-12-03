"""One development pass, immutable experts, streaming document credit archives."""
import core as c
import json,numpy as np
c.verify();models,projected,perm,codec,support,gate=c.initialize();docs=c.chain.documents()
c.save('BEFORE_SCORE.json',{'base_fit_calls':0,'fit_doc_ids':sorted(c.chain.A),'development_doc_ids':sorted(c.chain.B),
    'expert_freeze':c.load(c.base.P/'MODEL_FREEZE.json'),'support_gate':gate,'credit_initial':.5,'reset_credit_each_doc':True,
    'independent_final_test':False})
out=[];meta=[];snapshots=[];records=[];events=0
for d in sorted(c.chain.B):
    state=(c.chain.START,c.chain.START,(),());books=c.empty()
    for pos,y in enumerate(docs[d]):
        if d==min(c.chain.B) and len(snapshots)<2 and pos>=[32,128][len(snapshots)] and c.chain.active(state) and c.chain.han(y):
            snapshots.append({'doc':d,'pos':pos,'state':state,'books':c.dump(books)})
        p,ticket,work=c.predict(models,projected,state,y,perm,support,gate,books)
        out.append(p);meta.append([d,pos,y]);events+=bool(work)
        c.observe(books,ticket,work);state=c.chain.parent.advance(state,y)
    name=f'FINAL_{d}.json';c.save(name,c.dump(books));records.append({'doc':d,'file':name,'sha256':c.sha(c.H/name),'bytes':(c.H/name).stat().st_size})
prob=np.array(out);meta=np.array(meta,dtype=np.int64);assert prob.shape==(24040,17) and len(snapshots)==2
with np.load(c.B117/'PREDICTIONS.npz') as z:assert np.array_equal(meta,z['meta']) and np.array_equal(prob[:,:10],z['probability'])
with np.load(c.B115/'DEVELOPMENT_PREDICTIONS.npz') as z:
    assert np.array_equal(meta[:,:2],z['rows'][:,:2])
    assert np.max(np.abs(prob[:,10]-z['probability'][:,3]))<2e-13
np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob,meta=meta)
c.save('DENSE_SNAPSHOTS.json',snapshots);c.save('CREDIT_MANIFEST.json',records)
res=c.score(prob,meta[:,0]);res.update({'base_fit_calls':0,'active_han_credit_events':events,'fit_doc_ids':sorted(c.chain.A),
    'development_doc_ids':sorted(c.chain.B),'new_public_documents_read':0,'document_credit_reset':True})
c.save('RESULT.json',res);c.verify();c.base.frozen()
assert sum(p.stat().st_size for p in c.H.rglob('*') if p.is_file())<=64*1024**2
print(json.dumps({'status':res['status'],'bpc':res['bpc'],'ci':res['strongest_doc_ci']}))
