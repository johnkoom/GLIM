import core as c
import math,pickle,time
from collections import defaultdict
import numpy as np

start=time.perf_counter();c.verify()
freeze=c.load(c.H/'TRAIN_FREEZE.json')
for n,d in freeze['files'].items():assert c.sha(c.H/n)==d
programs=c.load(c.H/'PROGRAMS.json');models=c.load(c.H/'MODEL.json');discovery=c.load(c.H/'DISCOVERY.json')
with (c.B89/'PARENTS.pkl').open('rb') as f:raw=pickle.load(f)
D=c.p.boundary_distribution();parent=c.AggregateParent(raw,sorted(D));model,lookup=c.models();reg=c.load(c.B71/'REGISTRY.json');fold={d:i for i,m in enumerate(reg['parent_docs']) for d in m}
all_checks=0;maxmass=0.;maxnorm=0.;maxlp=0.;maxgrad=0.;maxfd=0.;reference_predictions={};novelglyph={'active_events':0,'generated_noncopy_hits':0,'newsource_generated_noncopy_hits':0,'docs':set(),'glyphs':set()}

def independent(data,theta,columns):
    K=len(columns);mapping={v:i for i,v in enumerate(columns)};byentry=[[] for _ in data['row']]
    for e,f in zip(data['entry'],data['feature']):
        if int(f) in mapping:byentry[int(e)].append(mapping[int(f)])
    byrow=[[] for _ in data['base']]
    for e,row in enumerate(data['row']):byrow[int(row)].append(e)
    grad=np.array(theta,dtype=float);delta=[];normerror=0.;logs=[]
    for row,entries in enumerate(byrow):
        scores=[math.fsum(float(theta[k]) for k in byentry[e]) for e in entries]
        logs=[math.log(float(data['rest'][row]))]+[float(data['logmass'][e])+s for e,s in zip(entries,scores)]
        top=max(logs);z=top+math.log(math.fsum(math.exp(v-top) for v in logs))
        targetscore=math.fsum(s for e,s in zip(entries,scores) if data['match'][e]);delta.append(targetscore-z)
        normerror=max(normerror,abs(math.fsum(math.exp(v-z) for v in logs)-1))
        for e,s in zip(entries,scores):
            post=math.exp(float(data['logmass'][e])+s-z);value=post-int(data['match'][e])
            for k in byentry[e]:grad[k]+=value
    return np.asarray(delta),grad,normerror

for split in ('TRAIN','EVAL'):
    data=c.unpack(c.H/(split+'_CACHE.npz'));records=c.load(c.B77/(split+'_RECORDS.json'));ctx,symbols=c.contexts(split)
    byrow=[[] for _ in records]
    for e,r in enumerate(data['row']):byrow[int(r)].append(e)
    got=[{} for _ in records]
    for e,f in zip(data['entry'],data['feature']):
        row=int(data['row'][e]);assert int(f) not in got[row];got[row][int(f)]=str(data['word'][e])
    for row,r in enumerate(records):
        sources=r['sources'];expected={j:w for j,w in enumerate(sources)};feature=8
        for kind in ('TRUE','TOKEN'):
            for pi,prog in enumerate(programs[kind]):
                out=c.reference_execute(sources,prog,kind)
                if out is not None:expected[feature]=out
                assert out==c.execute(sources,prog,kind)
                if split=='EVAL' and kind=='TRUE' and out is not None:
                    word=sources[prog[0]];idx=0 if prog[1]=='FIRST' else len(word)-1;glyph=word[idx]
                    if glyph not in discovery['TRUE']['selected'][pi]['original_glyphs']:
                        novelglyph['active_events']+=1;novelglyph['docs'].add(r['doc']);novelglyph['glyphs'].add(glyph)
                        hit=out==r['w'] and data['noncopy'][row]
                        novelglyph['generated_noncopy_hits']+=int(hit)
                        novelglyph['newsource_generated_noncopy_hits']+=int(hit and data['newgenerated'][row])
                feature+=1
        assert got[row]==expected
        for e in byrow[row]:assert bool(data['match'][e])==(data['word'][e]==r['w'])
        assert len(byrow[row])==len(set(got[row].values()))
        all_checks+=1
    # Direct original 30 scalar boundary queries versus the aggregate compiler,
    # at deterministic broad document/position probes and all words at each probe.
    sampled=sorted(set(np.linspace(0,len(records)-1,64,dtype=int)))
    for row in sampled:
        r=records[row];s=ctx[(r['doc'],r['pos'])];mode=1-fold[r['doc']] if split=='TRAIN' else 'CHAR_MIX'
        for e in byrow[row]:
            word=str(data['word'][e]);base=c.p.Parent.word(parent,s,word,mode,sorted(D));R=c.p.mix_word(base,word,s,model,D)
            error=abs(R['mass']-math.exp(float(data['logmass'][e])));maxmass=max(maxmass,error);assert error<1e-12
            end,lp=parent.prefix(s,word,mode);term=parent.terminal(end,mode)
            assert abs(term-base['terminal_mass'])<1e-12
    preds={'REF':data['base']};permodel={}
    for name,m in models.items():
        theta=np.asarray(m['theta']);delta,grad,ne=independent(data,theta,m['columns']);maxnorm=max(maxnorm,ne);preds[name]=data['base']+delta
        reference=c.Objective(data,m['columns']).evaluate(theta);maxlp=max(maxlp,float(np.max(np.abs(delta-reference[2]))));maxgrad=max(maxgrad,float(np.max(np.abs(grad-reference[1]))))
        assert maxlp<1e-10 and maxgrad<1e-8
        if split=='TRAIN':
            assert abs(float(grad@grad/2)-m['gap_bound_nat'])<1e-8 and float(grad@grad/2)<=.01
            # Nonstationary coefficient point checks true gradient, not just zero gradient at optimum.
            subset={k:v for k,v in data.items()};ob=c.Objective(data,m['columns']);t=np.linspace(-.2,.3,len(theta))
            g=ob.evaluate(t)[1]
            for j in range(len(theta)):
                plus=t.copy();minus=t.copy();plus[j]+=1e-5;minus[j]-=1e-5
                fd=(ob.evaluate(plus)[0]-ob.evaluate(minus)[0])/2e-5;maxfd=max(maxfd,abs(fd-g[j]))
            assert maxfd<1e-5
    fname='TRAIN_PREDICTIONS.npz' if split=='TRAIN' else 'PREDICTIONS.npz'
    with np.load(c.H/fname) as z:
        for name in z.files:assert np.max(np.abs(z[name]-preds[name]))<1e-10
    if split=='EVAL':reference_predictions=preds

# Independent string-only discovery reconstruction; no native mask or main discover function.
book={'TRUE':{},'TOKEN':{}}
for r in c.load(c.B77/'TRAIN_RECORDS.json'):
    w=r['w']
    if not c.han(w):continue
    for j,s in enumerate(r['sources']):
        if not 1<=len(s)<=16 or len(s)!=len(w):continue
        diff=[i for i in range(len(w)) if s[i]!=w[i]]
        if len(diff)!=1 or diff[0] not in (0,len(w)-1):continue
        i=diff[0];v=c.values(s[i]);u=c.values(w[i]);fields=[k for k in range(3) if v[k]!=u[k]]
        if len(fields)!=1:continue
        k=fields[0]
        for pos,idx in [('FIRST',0),('LAST',len(w)-1)]:
            if idx!=i:continue
            keys={'TRUE':(j,pos,('CHO','JUNG','JONG')[k],v[k],u[k]),'TOKEN':(j,pos,s[i],w[i])}
            for kind,key in keys.items():
                e=book[kind].setdefault(key,[0,set(),set(),set()]);e[0]+=1;e[1].add(s);e[2].add(r['doc']);e[3].add(s[i])
for kind,table in book.items():
    selected=sorted((k for k,e in table.items() if e[0]>=2 and len(e[1])>=2 and len(e[2])>=2),key=lambda k:(-table[k][0],k))[:24]
    assert [list(k) for k in selected]==programs[kind]
    for k,saved in zip(selected,discovery[kind]['selected']):
        e=table[k];assert e[0]==saved['count'] and sorted(e[1])==saved['source_words'] and sorted(e[2])==saved['documents'] and sorted(e[3])==saved['original_glyphs']

result=c.load(c.H/'RESULT.json');ev=c.unpack(c.H/'EVAL_CACHE.npz');recreated=c.results(ev,reference_predictions,result['EVAL'],programs)
assert recreated['status']==result['status'] and recreated['gates']==result['gates']
for key in ('overall_strongest_doc_CI_bits','newsource_strongest_doc_CI_bits'):assert np.max(np.abs(np.asarray(recreated[key])-result[key]))<1e-8
for name,score in recreated['scores'].items():
    for key,value in score.items():assert abs(value-result['scores'][name][key])<1e-8
with np.load(c.B77/'PREDICTIONS.npz') as z:assert np.max(np.abs(z['COUNT_ROUTE']-reference_predictions['REF']))<=1e-10
novelglyph['docs']=sorted(novelglyph['docs']);novelglyph['glyphs']=sorted(novelglyph['glyphs'])
c.save('AUDIT.json',{'status':'PASS','all_record_feature_checks':all_checks,'native_vs_jamo_complete_outputs_equal':True,'independent_string_discovery_equal':True,'compiler_vs_30boundary_mass_max_error':maxmass,'scalar_independent_logprob_max_error':maxlp,'scalar_independent_gradient_max_error':maxgrad,'normalization_max_error':maxnorm,'nonstationary_finite_difference_max_error':maxfd,'new_mutable_glyph':novelglyph,'full_pred_score_CI_replay':True,'frozen_REF_replay':True,'code_contract_match':True,'internal_seconds':time.perf_counter()-start})
print('AUDIT PASS',all_checks,'NEW MUTABLE GLYPH',novelglyph,flush=True)
