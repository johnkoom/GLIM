import core as c
import pickle,re
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
with c.np.load(c.H/'BANK.npz') as z:bank={name:z[name] for name in z.files}
models=c.load(c.H/'MODEL.json');records=c.load(c.B77/'TRAIN_RECORDS.json')
with (c.H/'FIT_PARENT.pkl').open('rb') as file:saved_raw=pickle.load(file)
saved_D={int(k):v for k,v in c.load(c.H/'FIT_BOUNDARY.json').items()}
EOS=0x110000;START=EOS+1;layers=(('U',1),('c1',16),('c2',16),('u',32),('RECENT',32));uniform=1/(EOS-2048+1)
def fresh():return dict(previous2=START,previous=START,prefix='',raw_history=[],copy_history=[])
def addr(s,name):
    if name=='U':return 0
    if name=='c1':return s['previous']
    if name=='c2':return s['previous2'],s['previous']
    if name=='u':return s['prefix']
    return s['raw_history'][-1],s['prefix']
def active(s):return len(s['raw_history'])>=2 and len(s['prefix'])<=4 and all('가'<=x<='힣' for x in s['prefix'])
def step(s,y):
    if y==EOS:return
    char=chr(y)
    if char.isspace():
        raw=re.sub('[^가-힣]+$','',s['prefix'])
        if raw and all('가'<=x<='힣' for x in raw):s['raw_history']=(s['raw_history']+[raw])[-8:]
        if s['prefix'] and all('가'<=x<='힣' for x in s['prefix']):s['copy_history']=(s['copy_history']+[s['prefix']])[-8:]
        s['prefix']=''
    else:s['prefix']+=char
    s['previous2'],s['previous']=s['previous'],y
with c.np.load(c.B71/'TRAIN_ROWS.npz') as z:docids=z['doc'];ys=z['y']
raw={name:{} for name,_ in layers};counts=c.Counter();recovered=[]
for doc in sorted(set(map(int,docids))):
    sequence=list(map(int,ys[docids==doc]));assert sequence[-1]==EOS;s=fresh();begin=0
    for pos,y in enumerate(sequence):
        on=active(s)
        if doc in c.FIT:
            for name,_ in layers:
                if name in ('u','RECENT') and not on:continue
                raw[name].setdefault(addr(s,name),c.Counter())[y]+=1
            if y==EOS or chr(y).isspace():counts[y]+=1
        if y==EOS or chr(y).isspace():
            recovered.append(dict(doc=doc,pos=begin,w=''.join(map(chr,sequence[begin:pos])),d=y,sources=list(reversed(s['copy_history']))));begin=pos+1
        step(s,y)
assert raw==saved_raw
totals={name:{key:sum(counter.values()) for key,counter in table.items()} for name,table in raw.items()}
boundary=[y for y in range(EOS) if not 0xd800<=y<=0xdfff and chr(y).isspace()]+[EOS]
dist={y:(counts[y]+1)/(sum(counts.values())+len(boundary)) for y in boundary};assert dist==saved_D and abs(sum(dist.values())-1)<1e-12
assert len(recovered)==len(records)==len(bank['base'])
for a,b in zip(recovered,records):assert a=={k:b[k] for k in a}
# All candidates from an independent Unicode/Jamo implementation. No target input.
engine=c.compiler.Engine('JAMO',c.JOBS);digest=c.hashlib.sha256();maxbase=0.;current=None;s=None
for i,r in enumerate(recovered):
    if current!=r['doc']:current=r['doc'];s=fresh()
    outputs=[None,*engine.execute(r['sources'])]
    digest.update(c.json.dumps(outputs,ensure_ascii=False,separators=(',',':')).encode('utf8'));digest.update(b'\n')
    assert c.np.array_equal(bank['valid'][i],[w is not None for w in outputs])
    assert c.np.array_equal(bank['hit'][i],[w==r['w'] if w is not None else False for w in outputs])
    lp=0.
    for y in [*map(ord,r['w']),r['d']]:
        probability=uniform;on=active(s)
        for name,alpha in layers:
            if name in ('u','RECENT') and not on:continue
            key=addr(s,name);counter=raw[name].get(key,{});probability=(counter.get(y,0)+alpha*probability)/(totals[name].get(key,0)+alpha)
        lp+=c.math.log(probability);step(s,y)
    maxbase=max(maxbase,abs(lp-bank['base'][i]));assert abs(lp-bank['base'][i])<1e-10
    assert abs(bank['bd'][i]-c.math.log(dist[r['d']]))<1e-14
assert digest.hexdigest()==c.load(c.H/'BANK_METADATA.json')['generation_sha256']
fit=c.np.isin(bank['doc'],c.FIT);diag=~fit;predictions={};gradient_checks={};maxnorm=0.
def independent_logits(model):
    d=c.np.array(model['delta']);out=c.np.array(model['initial'])
    out[1:9]+=d[:8]
    for i,prog in enumerate(c.PROGRAMS if model['kind']!='COPY_ONLY' else []):
        if model['kind']=='FIXED':out[9+i]+=d[8+i]
        elif model['kind']=='SHARED':out[9+i]+=d[8+i//56]+d[45+prog[1]]+d[53+prog[2]]
        else:out[9+i]+=d[8+prog[1]]+d[16+prog[2]]
    return out
for model in models:
    logits=independent_logits(model);pi=c.np.exp(logits-c.logsumexp(logits));size=len(pi)
    assert c.np.max(abs(pi-c.np.array(model['pi'])))<1e-13
    invalid=~bank['valid'][:,:size];hit=bank['hit'][:,:size]
    fallback=invalid@pi;match=hit@pi;maxnorm=max(maxnorm,float(c.np.max(abs(fallback+(~invalid)@pi-1))))
    with c.np.errstate(divide='ignore'):lp=c.np.logaddexp(bank['base']+c.np.log(fallback),bank['bd']+c.np.log(match))
    predictions[model['kind']]=lp[diag]
    F,initial=c.design(model['kind']);data=c.dataset(bank,fit,size)
    loss,gradient,reported_lp,_,_=c.objective(c.np.array(model['delta']),F,initial,data,True)
    assert c.np.max(abs(reported_lp-lp[fit]))<1e-10
    assert abs(float(c.np.max(abs(gradient)))-model['max_abs_gradient'])<1e-9
    # Independent probability derivative over all FIT observations; gather shared features explicitly.
    ratioR=c.np.exp(bank['base'][fit]-lp[fit]);has=hit[fit].any(axis=1);ratioD=c.np.zeros(len(ratioR))
    ratioD[has]=c.np.exp(bank['bd'][fit][has]-lp[fit][has])
    delta_score=logits-initial
    g_logit=fit.sum()*pi-pi*(invalid[fit].T@ratioR+hit[fit].T@ratioD)+delta_score
    g=c.np.zeros(len(model['delta']));g[:8]=g_logit[1:9]
    for i,prog in enumerate(c.PROGRAMS if model['kind']!='COPY_ONLY' else []):
        if model['kind']=='FIXED':columns=[8+i]
        elif model['kind']=='SHARED':columns=[8+i//56,45+prog[1],53+prog[2]]
        else:columns=[8+prog[1],16+prog[2]]
        for col in columns:g[col]+=g_logit[9+i]
    assert c.np.max(abs(g-gradient))<1e-8
    # Meaningful finite differences on a fixed 16-row FIT slice, plus theta0 recovery.
    choices=c.np.flatnonzero(fit);indices=choices[c.np.linspace(0,len(choices)-1,16,dtype=int)];mask=c.np.zeros(len(fit),dtype=bool);mask[indices]=True;small=c.dataset(bank,mask,size)
    delta=c.np.array(model['delta']);value,gg=c.objective(delta,F,initial,small)
    probes=c.np.unique(c.np.linspace(0,len(delta)-1,min(12,len(delta)),dtype=int));error=0.
    for j in probes:
        hi=delta.copy();lo=delta.copy();hi[j]+=1e-5;lo[j]-=1e-5
        fd=(c.objective(hi,F,initial,small)[0]-c.objective(lo,F,initial,small)[0])/2e-5;error=max(error,abs(fd-gg[j]))
    assert error<1e-5
    _,_,zero_lp,zero_pi,_=c.objective(c.np.zeros(len(delta)),F,initial,small,True)
    assert c.np.max(abs(zero_pi-c.np.exp(initial-c.logsumexp(initial))))<1e-14
    gradient_checks[model['kind']]=dict(independent_full_gradient_error=float(c.np.max(abs(g-gradient))),finite_difference_error=error,certified=model['certified'])
assert maxnorm<1e-12
with c.np.load(c.H/'DIAG_PREDICTIONS.npz') as z:
    for kind,lp in predictions.items():assert c.np.max(abs(z[kind]-lp))<1e-10
    assert c.np.array_equal(z['R'],bank['base'][diag])
result=c.load(c.H/'RESULT.json');base=bank['base'][diag];symbols=int(bank['symbols'][diag].sum())
for kind,lp in {'R':base,**predictions}.items():
    assert abs(result['metrics'][kind]['BPC']+float(lp.sum()/c.math.log(2)/symbols))<1e-10
    assert abs(result['metrics'][kind]['gain_R_bits']-float((lp-base).sum()/c.math.log(2)))<1e-9
# Independent bootstrap and gates use actual per-document gains.
for kind in ('R','COPY_ONLY','FIXED','DISTANCE_ONLY'):
    lp=base if kind=='R' else predictions[kind];diff=(predictions['SHARED']-lp)/c.math.log(2)
    perdoc=c.np.array([c.math.fsum(diff[bank['doc'][diag]==doc]) for doc in c.DIAG]);rng=c.np.random.default_rng(9601)
    draws=[c.math.fsum(perdoc[indices]) for indices in rng.integers(0,13,size=(1000,13))];ci=c.np.quantile(draws,[.025,.975])
    assert c.np.max(abs(ci-result['SHARED_contrasts'][kind]['document_CI']))<1e-8
    assert abs(c.math.fsum(diff)-result['SHARED_contrasts'][kind]['gain_bits'])<1e-8
generated=bank['noncopy']&diag;sample=generated.sum()>=20 and len(set(map(int,bank['doc'][generated])))>=5
quality=all(x['gain_bits']>0 and x['document_CI'][0]>0 for x in result['SHARED_contrasts'].values())
assert result['sample_gate']==bool(sample) and result['quality_gate']==quality
assert result['status']==('INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_GAIN' if quality else 'NO_GAIN_IN_SHARED_ROLE_POLICY_SCOPE')
# Duplicate output and invalid action normalization: one complete-word mixture, not per-glyph choices.
probes=0
for i in c.np.linspace(0,len(records)-1,32,dtype=int):
    pi=c.np.array(models[0]['pi']);outputs=[None,*engine.execute(records[i]['sources'])];wordmass=c.defaultdict(float);rest=0.
    for word,weight in zip(outputs,pi):
        if word is None:rest+=weight
        else:wordmass[word]+=weight
    assert abs(rest+sum(wordmass.values())*sum(dist.values())-1)<1e-12;probes+=1
c.save('AUDIT.json',dict(status='PASS',independent_FIT_parent_counts=True,independent_boundary_counts=True,raw_chunk_and_history_rows=len(records),
                         all_candidate_generation_digest_match=True,all_action_valid_hit_cells_checked=int(bank['valid'].size),parent_logprob_max_error=maxbase,
                         full_frozen_DIAG_predictions=True,full_gradient_checks=gradient_checks,normalization_max_error=maxnorm,duplicate_word_mixture_probes=probes,
                         EVAL_content_read=False,scope='Exposed TRAIN-internal likelihood implementation; no independent final evaluation or ownership proof',internal_seconds=c.time.perf_counter()-start))
print('PASS',len(records),'records;',bank['valid'].size,'action cells')
