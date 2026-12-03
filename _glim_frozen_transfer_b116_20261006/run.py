"""One frozen-model score pass on the previously frozen public bodies."""
import core as c
import json,time

c.verify();start=time.perf_counter();datafreeze=c.load(c.H/'DATA_FREEZE.json')
for name,value in datafreeze.items():assert c.sha(c.H/name)==value
m,base,gate=c.frozen();checkpoint={str(row['path']):row['sha256'] for row in c.load(c.H/'LOCK.json')['files'] if str(c.P) in row['path']}
c.save('BEFORE_SCORE.json',{'checkpoint_hashes':checkpoint,'data_hashes':datafreeze,'gate':gate,'training_calls':0,'ready_before_score':True})
texts=c.load(c.H/'DOCUMENTS.json');docs={int(d):[*(ord(ch) for ch in text),c.EOS] for d,text in texts.items()}
rows=m.rows_for(docs,sorted(docs),base);prob=m.mix(rows,gate)
c.np.savez_compressed(c.H/'PREDICTIONS.npz',rows=rows,probability=prob)
score=c.score(rows,prob)
score.update(status='FROZEN_POLICY_DOCUMENT_TRANSFER_PASS' if score['quality_gate'] else 'NO_GAIN_IN_FROZEN_POLICY_DOCUMENT_SCOPE',
             independent_scope='New public policy bodies disjoint from model A13 and exposed TRAIN26 under registered filters; not all-history/all-genre independence.',
             fit_calls=0,documents=len(docs),source_chars=sum(len(t) for t in texts.values()),eos=len(docs),
             stage2_percent=83,goal_percent=0,seconds_internal=time.perf_counter()-start)
c.save('RESULT.json',score);c.verify()
for name,value in datafreeze.items():assert c.sha(c.H/name)==value
print(json.dumps({'status':score['status'],'bpc':dict(zip(c.NAMES,score['bpc'])),'ci':score['strongest_doc_ci'],'symbols':len(rows)}))
