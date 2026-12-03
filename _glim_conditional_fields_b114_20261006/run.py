import core as c
import json,time

c.verify();start=time.perf_counter();codec=c.make_codec();docs=c.documents()
perm=c.np.random.default_rng(c.SEED).permutation(11172).tolist()
c.save('CODEC.json',codec);c.save('PERMUTATION.json',perm)
c.save('FIXTURE.json',c.finite_fixture())
tables=c.parent.parent_fit(docs,c.A);models,events=c.fit(docs,perm)
c.save('PARENT.json',c.parent.parent_json(tables));c.save('MODEL.json',c.model_json(models))
c.save('MODEL_FREEZE.json',{n:c.sha(c.H/(n+'.json')) for n in ['MODEL','PARENT','CODEC','PERMUTATION']})
projected=c.prepare_parent(tables)
fit_words={r['w'] for r in c.parent.parse_docs(docs,c.A)}
prob=[];meta=[];checks=0
for d in sorted(c.B):
    s=(c.START,c.START,(),());word_at={}
    for r in c.parent.parse_docs(docs,{d}):
        for p in range(r['pos'],r['pos']+len(r['w'])+1):word_at[p]=r['w']
    for pos,y in enumerate(docs[d]):
        ps=c.predict(models,projected,s,y,perm)
        assert all(0<p<=1 for p in ps)
        assert abs(ps[3]-ps[4])<1e-15
        if not c.han(y) or not c.active(s):assert all(p==ps[0] for p in ps)
        prob.append(ps);meta.append({'doc':d,'pos':pos,'target':y,'active':c.active(s),'new_word':word_at[pos] not in fit_words})
        checks+=1;s=c.parent.advance(s,y)
prob=c.np.asarray(prob,dtype=c.np.float64)
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob)
c.save('SCORE_META.json',meta)
score=c.scores(prob,docs,meta)
score.update(status='LIMITED_DEVELOPMENT_GAIN' if score['quality_gate'] else 'NO_GAIN_IN_CONDITIONAL_FIELD_SCOPE',
             fit_symbols=20694,fit_active_han_events=events,model_contexts={m:len(v) for m,v in models.items()},
             fit_doc_ids=sorted(c.A),development_doc_ids=sorted(c.B),tau=c.TAU,gate=c.GATE,
             seconds_internal=time.perf_counter()-start,independent_final_test=False,stage2_percent=83,goal_percent=0)
c.save('RESULT.json',score)
c.verify();f=c.load(c.H/'MODEL_FREEZE.json')
for n,value in f.items():assert c.sha(c.H/(n+'.json'))==value
print(json.dumps({'status':score['status'],'bpc':dict(zip(c.MODELS,score['bpc'])),'ci':score['strongest_doc_ci'],'active_fit_han':events}))
