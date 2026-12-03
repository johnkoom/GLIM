import core as c
import copy,time
c.verify();tick=time.perf_counter();P=c.Predictor(c.load(c.H/'MODEL.json'))
docs=c.load(c.H/'DOCS.json');books={};factors={};global_counts=[0,0];pred=[];tickets=[];trace=[]
for docid,d in enumerate(docs):
    text=d['text'];history=[];word='';position=0
    events=[]
    for ch in text:
        if ch.isspace():events.append((word,ord(ch)));word=''
        else:word+=ch
    events.append((word,c.EOS))
    for w,boundary in events:
        source=c.key(history[-1]) if history else 'START'
        ctx=P.context.get(c.key(history[-2]),2) if len(history)>=2 else 2
        n=books.setdefault(source,[0]*6);f=factors.setdefault(source,list(P.prior))
        probs,ps,joint=P.ticket(n,ctx,f,global_counts)
        tickets.append({'doc':docid,'source':source,'ctx':ctx,'counts':list(n),'global':list(global_counts),'factor':list(f),'joint':joint,'p':probs})
        logs=[P.logword(p,w,boundary) for p in probs]
        # Save actual production prefix values; telescoping alone is not an independent audit.
        prefix=[[P.logprefix(p,w[:j]) for p in probs] for j in range(len(w)+1)]
        steps=[[prefix[j+1][i]-prefix[j][i] for i in range(7)] for j in range(len(w))]
        steps.append([logs[i]-prefix[-1][i] for i in range(7)])
        for i in range(7):assert abs(sum(v[i] for v in steps)-logs[i])<1e-10
        pred.append({'doc':docid,'source':source,'ctx':ctx,'word':w,'boundary':boundary,'raw_symbols':len(w)+1,'log_probability':logs,
                     'prefix_log_probability':prefix,'next_symbol_log_probability':steps})
        if w in P.S:
            y=P.S.index(w);factors[source]=P.observe_factor(f,ps,y);n[2*ctx+y]+=1;global_counts[y]+=1
        history.append(w);position+=len(w)+1
    assert position==len(text)+1
c.save('TICKETS.json',tickets);c.save('PREDICTIONS.json',{'models':c.NAMES,'rows':pred})
c.save('FINAL_STATE.json',{'counts':books,'factors':factors,'global':global_counts})
# A fixed algebraic production fixture, not a new fit or quality rerun.
zero=copy.deepcopy(P.m);zero['theta']=[0.]*4;Z=c.Predictor(zero)
fixtures=[]
for p in [.001,.1,.5,.9,.999]:
    for u in ['',P.S[0],P.S[1],'새','가A','A','🙂']:
        fixtures.append({'p':p,'prefix':u,'log_prefix':P.logprefix(p,u),
                         'log_word_and_boundary':[P.logword(p,u,d) for d in [c.EOS,9,10,32]]})
c.save('RUNTIME_CHECKS.json',{'family_p_by_context':P.p,'zero_theta_p_by_context':Z.p,'prefix_fixtures':fixtures})
c.save('EXECUTION_FREEZE.json',{'prediction_sha256':c.sha(c.H/'PREDICTIONS.json'),'ticket_sha256':c.sha(c.H/'TICKETS.json'),
                              'state_sha256':c.sha(c.H/'FINAL_STATE.json'),'runtime_checks_sha256':c.sha(c.H/'RUNTIME_CHECKS.json'),
                              'oracle_loaded_before_predictions':False})
oracle=c.load(c.H/'ORACLE.json');matched={i for i,o in enumerate(oracle) if o['matched_family']}
loss=[0.]*7;within=[0.]*7;outside=[0.]*7;N=NI=NO=0;by_source={}
for row in pred:
    sid=docs[row['doc']]['source_id'];b=by_source.setdefault(str(sid),[0.]*7);N+=row['raw_symbols']
    if sid in matched:NI+=row['raw_symbols']
    else:NO+=row['raw_symbols']
    for i,v in enumerate(row['log_probability']):
        bits=-v/c.math.log(2);loss[i]+=bits;b[i]+=bits
        (within if sid in matched else outside)[i]+=bits
gate=all((within[i]-within[0])/NI>=.002 for i in range(1,7))
bounds={k:v[0]-v[4] for k,v in by_source.items()};assert max(bounds.values())<=1+1e-8
c.save('RESULT.json',{'status':'PRODUCTION_RESULT_AUDIT_PENDING','proposed_verdict':'LIMITED_CAUSAL_ROLE_READ_IN_SYNTHETIC_RAW_SCOPE' if gate else 'NO_GAIN_IN_REGISTERED_SYNTHETIC_RAW_SCOPE',
    'models':c.NAMES,'raw_symbols':N,'matched_raw_symbols':NI,'outside_raw_symbols':NO,'bits':loss,'matched_bits':within,'outside_bits':outside,
    'bpc':[v/N for v in loss],'matched_bpc':[v/NI for v in within],'matched_quality_gate':gate,'minimum_matched_bpc_gain':.002,
    'source_bits':by_source,'joint_minus_source_KT_bits':bounds,'max_source_regret_bits':max(bounds.values()),
    'sources':len(oracle),'docs':len(docs),'word_events':len(pred),'programs':len(P.family)+1,
    'natural_quality_scored':False,'static_unseen_word_test':False,'prequential_adaptation':True,'native_exclusive_quality_proven':False,
    'seconds_internal':time.perf_counter()-tick})
c.verify();print(c.json.dumps({'verdict':c.load(c.H/'RESULT.json')['proposed_verdict'],'matched_bpc':dict(zip(c.NAMES,[v/NI for v in within])),
                              'source_regret_max':max(bounds.values()),'events':len(pred),'seconds':time.perf_counter()-tick}))
