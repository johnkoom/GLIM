"""Single exposed-development prequential pass; experts remain frozen."""
import core as c
import json,math
import numpy as np
c.verify();models,projected,perm,codec=c.frozen();docs=c.chain.documents()
c.save('BEFORE_SCORE.json',{'base_fit_calls':0,'fit_doc_ids':sorted(c.chain.A),'development_doc_ids':sorted(c.chain.B),
    'experts_freeze':c.load(c.P/'MODEL_FREEZE.json'),'credit_initial':.5,'reset_credit_each_doc':True,'independent_final_test':False})
out=[];meta=[];snapshots=[];finals={};events=0
for d in sorted(c.chain.B):
    state=(c.chain.START,c.chain.START,(),());books={n:{} for n in ['JOINT_TRUE']+c.NODE_NAMES}
    for pos,y in enumerate(docs[d]):
        if d==min(c.chain.B) and len(snapshots)<2 and pos>=[32,128][len(snapshots)] and c.chain.active(state) and c.chain.han(y):
            snapshots.append({'doc':d,'pos':pos,'state':state,'books':c.dump_books(books)})
        p,ticket=c.predict(models,projected,state,y,perm,books)
        out.append(p);meta.append([d,pos,y]);events+=bool(ticket)
        c.observe(books,ticket);state=c.chain.parent.advance(state,y)
    finals[str(d)]=c.dump_books(books)
assert len(out)==24040 and len(snapshots)==2
prob=np.array(out);meta=np.array(meta,dtype=np.int64)
np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob,meta=meta)
c.save('DENSE_SNAPSHOTS.json',snapshots);c.save('FINAL_CREDIT.json',finals)
res=c.score(prob,meta[:,0]);res.update({'base_fit_calls':0,'active_han_credit_events':events,'credit_policy':'predict whole glyph, then observe path; reset each document',
    'fit_doc_ids':sorted(c.chain.A),'development_doc_ids':sorted(c.chain.B),'new_public_documents_read':0})
c.save('RESULT.json',res);c.verify();c.frozen()
assert sum(p.stat().st_size for p in c.H.rglob('*') if p.is_file())<=64*1024**2
print(json.dumps({'status':res['status'],'bpc':res['bpc'],'ci':res['strongest_doc_ci'],'symbols':res['symbols']}))
