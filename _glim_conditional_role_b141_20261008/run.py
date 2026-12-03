import core as c,time
c.verify();tick=time.perf_counter();book=c.load(c.H/'ADDRESS_BOOK.json');L=c.Legal(c.load(c.H/'LEGAL_PARENT.json'))
src={e['key']:i for i,e in enumerate(book['sources'])};ctx={e['key']:i for i,e in enumerate(book['contexts'])}
tab=[[[0,0] for _ in range(4)] for _ in range(4)]
for text in c.load(c.H/'TRAIN_TEXT.json'):
    history=[]
    for w,d in c.parsed(text):
        if w in L.S and len(history)>=2:
            tab[src[c.key(history[-1])]][ctx[c.key(history[-2])]][L.S.index(w)]+=1
        history.append(w)
families={'CONDITIONAL':[c.conditional(tab,z,u,2) for z in c.PARTS for u in c.PARTS],
          'GLOBAL_CONDITIONAL':[c.conditional(tab,[0]*4,u,1) for u in c.PARTS],
          'SEPARATE_CONDITIONAL':[c.conditional(tab,list(range(4)),u,4) for u in c.PARTS],
          'PROFILE':[c.full_fit(tab,'PROFILE',z,u) for z in c.PARTS for u in c.PARTS],
          'ABSOLUTE':[c.full_fit(tab,'ABSOLUTE',z,u) for z in c.PARTS for u in c.PARTS],
          'ADDITIVE':[c.full_fit(tab,'ADDITIVE',[0]*4,[0]*4)]}
models={name:c.best(records) for name,records in families.items()}
absolute=models['ABSOLUTE'];families['FROZEN_ABS_PROFILE']=[c.full_fit(tab,'PROFILE',absolute['z'],absolute['u'])]
models['FROZEN_ABS_PROFILE']=families['FROZEN_ABS_PROFILE'][0]
for name in ('CONDITIONAL','GLOBAL_CONDITIONAL','SEPARATE_CONDITIONAL'):models[name]=c.calibrate(tab,models[name])
assert sum(map(len,families.values()))==210
numerical=sum(len(r.get('scalar_fits',[None])) for f in families.values() for r in f)+12
assert numerical==310
global_k=sum(row[0] for source in tab for row in source);total=sum(sum(row) for source in tab for row in source)
global_p=(global_k+.5)/(total+1)
source_p=[(sum(r[0] for r in rows)+.5)/(sum(sum(r) for r in rows)+1) for rows in tab]
source_N=[sum(sum(r) for r in rows) for rows in tab]
calibration_fixtures=[]
for label,y in [('EMPTY',None),('ZERO_SUCCESS',1),('ALL_SUCCESS',0)]:
    small=[[[0,0] for _ in range(4)] for _ in range(4)]
    if y is not None:
        for s in range(4):small[s][0][y]=100
    fitted=c.calibrate(small,{'z':[0]*4,'u':[0,1,0,1],'delta':[0.]})
    calibration_fixtures.append({'label':label,'counts':small,'model':fitted})
c.save('CALIBRATION_FIXTURES.json',calibration_fixtures)
c.save('COUNT_STATE.json',tab);c.save('FIT_RECORDS.json',families)
c.save('MODEL.json',{'models':models,'source_KT':source_p,'source_N':source_N,'global_KT':global_p,'TRAIN_sha256':c.sha(c.H/'TRAIN_TEXT.json'),
                     'parents_provided':False,'inherited_theta':False,'development_hidden_previously_exposed':True,'new_word_router_learned':False})
c.save('MODEL_FREEZE.json',{'MODEL_sha256':c.sha(c.H/'MODEL.json'),'FIT_RECORDS_sha256':c.sha(c.H/'FIT_RECORDS.json'),
                          'hidden_loaded_before_freeze':False})
names=['CONDITIONAL','PROFILE','ABSOLUTE','FROZEN_ABS_PROFILE','SOURCE_KT','GLOBAL_CONDITIONAL','SEPARATE_CONDITIONAL','ADDITIVE','GLOBAL_KT']
def read(name,sword,aword):
    s=src.get(c.key(sword));a=ctx.get(c.key(aword))
    if s is None or source_N[s]==0:return global_p
    if name=='SOURCE_KT':return source_p[s]
    if name=='GLOBAL_KT':return global_p
    m=models[name]
    if name in ('CONDITIONAL','GLOBAL_CONDITIONAL','SEPARATE_CONDITIONAL'):
        x=m['u'][a]-.5 if a is not None else 0.
        return float(c.sigmoid(m['alpha'][s]+m['delta'][m['z'][s]]*x))
    if a is None:return source_p[s] if m['kind']=='ABSOLUTE' else float(c.sigmoid(m['coefficients'][s]))
    X=c.design(m['kind'],c.np.array([s]),c.np.array([a]),m['z'],m['u'])
    return float(c.sigmoid((X@c.np.array(m['coefficients']))[0]))
# Only now load the exposed old hidden counts; these are development replay.
OLD=c.ROOT/'_glim_relative_role_b139_20261008';ob=c.load(OLD/'ADDRESS_BOOK.json')
inverse={e['key']:e['word'] for k in ('sources','contexts') for e in ob[k]}
docs=[]
for r in c.load(OLD/'HIDDEN.json'):
    for y,n in [(0,r['output0']),(1,r['n']-r['output0'])]:
        docs.extend([inverse[r['context']]+' '+inverse[r['source']]+' '+L.S[y]]*n)
pred=[];loss=[0.]*len(names);N=0
for di,text in enumerate(docs):
    history=[]
    for w,d in c.parsed(text):
        sword=history[-1] if history else '';aword=history[-2] if len(history)>=2 else ''
        p=[read(name,sword,aword) for name in names];logs=[L.logword(v,w,d) for v in p]
        prefix=[[L.logprefix(v,w[:j]) for v in p] for j in range(len(w)+1)]
        steps=[[prefix[j+1][i]-prefix[j][i] for i in range(len(names))] for j in range(len(w))]+[[logs[i]-prefix[-1][i] for i in range(len(names))]]
        pred.append({'doc':di,'source_word':sword,'context_word':aword,'word':w,'boundary':d,'p':p,'log_probability':logs,
                     'prefix_log_probability':prefix,'next_symbol_log_probability':steps})
        for i,v in enumerate(logs):loss[i]-=v/c.math.log(2)
        N+=len(w)+1;history.append(w)
c.save('DEVELOPMENT_DOCS.json',docs);c.save('PREDICTIONS.json',{'models':names,'rows':pred})
runtime=[]
for name in names:
    for sword in ['UNKNOWN']+[e['word'] for e in book['sources']]:
        for aword in ['UNKNOWN']+[e['word'] for e in book['contexts']]:runtime.append({'model':name,'source':sword,'context':aword,'p':read(name,sword,aword)})
saved_N=source_N[0];source_N[0]=0
for name in names:runtime.append({'zero_source_N':True,'model':name,'p':read(name,book['sources'][0]['word'],book['contexts'][0]['word'])})
source_N[0]=saved_N
for p in [.01,.5,.99]:
    for w in ['',L.S[0],L.S[1],'가A','🙂']:runtime.append({'legal_p':p,'word':w,'log_prefix':L.logprefix(p,w),'log_word':L.logword(p,w,c.EOS)})
c.save('RUNTIME_CHECKS.json',runtime)
gate=all((loss[i]-loss[0])/N>=.002 for i in range(1,len(names)))
c.save('RESULT.json',{'status':'PRODUCTION_RESULT_AUDIT_PENDING','proposed_verdict':'LIMITED_PARENT_FREE_CONDITIONAL_ROLE_GAIN_IN_DEVELOPMENT_SYNTHETIC_SCOPE' if gate else 'NO_GAIN_IN_REGISTERED_PARENT_FREE_DEVELOPMENT_SCOPE',
    'models':names,'bits':loss,'bpc':[v/N for v in loss],'raw_symbols':N,'documents':len(docs),'word_events':len(pred),
    'quality_gate':gate,'minimum_bpc_gain':.002,'conditional_roles':{'source':models['CONDITIONAL']['z'],'context':models['CONDITIONAL']['u']},
    'profile_roles':{'source':models['PROFILE']['z'],'context':models['PROFILE']['u']},
    'candidate_partitions':210,'training_numerical_optimizations':310,'fixed_fixture_optimizations':12,'numerical_optimizations':322,'provided_parents':False,'inherited_theta':False,
    'natural_quality_scored':False,'independent_test':False,'previously_exposed_development':True,'native_exclusive_quality_proven':False,
    'B140_bound_inherited':False,'seconds_internal':time.perf_counter()-tick})
c.verify();print(c.json.dumps({'verdict':c.load(c.H/'RESULT.json')['proposed_verdict'],'bpc':dict(zip(names,[v/N for v in loss])),
                              'conditional_roles':c.load(c.H/'RESULT.json')['conditional_roles'],'optimizations':numerical+12,'seconds':time.perf_counter()-tick}))
