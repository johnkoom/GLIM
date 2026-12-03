"""One authorized synthetic positive-trace learner test; no natural corpus."""
import core as c
import time,math
from collections import Counter,defaultdict
start=time.perf_counter();c.verify()
book=c.load(c.ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
train,M=c.data();c.save('DATA.json',{'training':train,'M':M,'seed':c.SEED})
hist=Counter();bigrams=defaultdict(Counter)
for trace in train:
    previous=-1
    for y in trace:hist[y]+=1;bigrams[previous][y]+=1;previous=y
c.save('BASELINE.json',{'unigram':dict(hist),'bigram':{str(k):dict(v) for k,v in bigrams.items()}})
artifacts={};discovery={};pair_used=node_used=0
for rep in ('TRUE','JAMO'):
    t=time.perf_counter();strings=c.fields(book,rep);G=c.grammar(strings);P=c.pta(train,strings,G)
    node_used+=len(P['g']);assert node_used<=c.NODE_CAP,'TOTAL_NODE_CAP'
    L=c.lookup_model(P);model=c.merge_model(P,G,c.PAIR_CAP-pair_used);pair_used+=model['operations'];F=c.fallback(P,G)
    c.save(rep+'_GRAMMAR.json',G);c.save(rep+'_PTA.json',P);c.save(rep+'_LOOKUP.json',L);c.save(rep+'_MODEL.json',model);c.save(rep+'_FALLBACK.json',F)
    artifacts[rep]=(strings,G,P,model,L,F)
    discovery[rep]={'pta_nodes':len(P['g']),'states':len(model['g']),'lookup_states':L['groups'],'attempts':model['attempts'],
       'operations':model['operations'],'accepted':model['accepted'],'rejected':model['rejected'],'low_support_checks':model['low_support_checks'],'training_seconds':time.perf_counter()-t}
files=[p.name for p in c.H.iterdir() if p.name.endswith('.json') and any(p.name.startswith(rep+'_') for rep in artifacts)]
files+=['DATA.json','BASELINE.json']
c.save('MODEL_FREEZE.json',{'files':{n:c.sha(c.H/n) for n in sorted(files)},'test_scored_before_freeze':False})
causal={}
fixtures=[[ord('가'),ord('다'),ord('다')]+suffix for suffix in
    ([ord('라'),c.EOS],[ord('나'),c.EOS],[ord('다'),ord('다'),ord('마'),c.EOS])]
for rep,(strings,G,P,model,L,F) in artifacts.items():
    losses=[c.evaluate([trace],strings,G,P,model,L,F)[0][:3] for trace in fixtures]
    assert losses[0]==losses[1]==losses[2],'FUTURE_SUFFIX_CHANGED_PAST_LOSS'
    causal[rep]={'traces':fixtures,'prefix_symbols':3,'prefix_losses':losses,'maximum_error':0.0}
c.save('CAUSAL_CHECK.json',causal)
test=c.test_data(M);c.save('TEST_DATA.json',{'testing':test,'M':M,'rule':'M plus 1/3/7/15; generated after model freeze'})
baseline=[]
for trace in test:
    previous=-1
    for y in trace:
        baseline.append([-math.log2((h[y]+1/11173)/(sum(h.values())+1)) for h in (hist,bigrams.get(previous,Counter()))]);previous=y
predictions={};scores={};length_results={};symbol_count=len(baseline)
for rep,(strings,G,P,model,L,F) in artifacts.items():
    # Reload deployable graph and fallback, rather than scoring an unsaved model.
    reloaded=c.load(c.H/(rep+'_MODEL.json'));assert reloaded==model
    loss,meta,missing=c.evaluate(test,strings,G,P,reloaded,L,F)
    assert len(loss)==symbol_count
    arms=['TRANSITION','LOOKUP','RESET','UNIGRAM','BIGRAM']
    matrix=[a+b for a,b in zip(loss,baseline)];totals=[sum(row[k] for row in matrix) for k in range(5)]
    gains=[(x-totals[0])/symbol_count for x in totals]
    grouped={}
    for length in sorted(set(r[0] for r in meta)):
        positions=[i for i,r in enumerate(meta) if r[0]==length]
        grouped[str(length)]={'symbols':len(positions),'bpc':[sum(matrix[i][k] for i in positions)/len(positions) for k in range(5)]}
    scores[rep]={'arms':arms,'symbols':symbol_count,'bits':totals,'bpc':[x/symbol_count for x in totals],
       'gains_bpc':gains,'gate':all(gains[k]>=.02 for k in (1,2,4)),'missing_bit_queries':missing}
    predictions[rep]={'loss':matrix,'meta':meta};length_results[rep]=grouped
c.save('PREDICTIONS.json',predictions)
verdict='PASS_SYNTHETIC_TRANSITION_LEARNING_COMPONENT' if scores['TRUE']['gate'] else 'NO_GAIN_IN_SYNTHETIC_TRANSITION_SCOPE'
c.save('RESULT.json',{'verdict':verdict,'scores':scores,'length_results':length_results,'discovery':discovery,
   'training_traces':len(train),'test_traces':len(test),'training_max_k':M,'test_lengths':[M+i for i in (1,3,7,15)],
   'natural_validation':False,'native_structural_advantage_claim':False,'speed_advantage_claim':False,
   'effective_capacity_matched':False,'whole_goal_achieved':False,'stage2':'83% (5/6)','seconds_internal':time.perf_counter()-start})
c.verify()
for n,v in c.load(c.H/'MODEL_FREEZE.json')['files'].items():assert c.sha(c.H/n)==v
print(verdict);print(scores);print(discovery)
