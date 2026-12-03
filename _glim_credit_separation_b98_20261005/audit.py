import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
bank=c.a.bank();records=c.load(c.b.B77/'TRAIN_RECORDS.json');docs=c.pickle.loads((c.H/'DOC_COUNTS.pkl').read_bytes())
# Independent state progression and exact counts from chunks, not TRAIN_ROWS.
def step(state,y):
    prev2,prev,prefix,raw,copy=state
    if y==c.p.EOS:return state
    ch=chr(y)
    if ch.isspace():
        word=prefix
        while word and not '가'<=word[-1]<='힣':word=word[:-1]
        if word and all('가'<=x<='힣' for x in word):raw=(*raw[-7:],word)
        if prefix and all('가'<=x<='힣' for x in prefix):copy=(*copy[-7:],prefix)
        prefix=''
    else:prefix+=ch
    return prev,y,prefix,raw,copy
def keys(state):
    _,prev,prefix,raw,_=state;prev2=state[0];on=len(raw)>=2 and len(prefix)<=4 and all('가'<=x<='힣' for x in prefix)
    return {'U':0,'c1':prev,'c2':(prev2,prev),'u':prefix,'RECENT':(raw[-1],prefix) if raw else None},on
rebuilt={d:{name:{} for name,_ in c.p.LAYERS} for d in c.FIT};states={d:(c.p.START,c.p.START,'',(),()) for d in c.FIT}
for r in records:
    d=r['doc']
    if d not in rebuilt:continue
    st=states[d]
    for y in [*map(ord,r['w']),r['d']]:
        addr,on=keys(st)
        for name,_ in c.p.LAYERS:
            if name in ('u','RECENT') and not on:continue
            rebuilt[d][name].setdefault(addr[name],c.Counter())[y]+=1
        st=step(st,y)
    states[d]=st
assert rebuilt==docs
full={name:{} for name,_ in c.p.LAYERS}
for raw in rebuilt.values():
    for name,table in raw.items():
        for addr,counts in table.items():full[name].setdefault(addr,c.Counter()).update(counts)
assert full==c.pickle.loads((c.a.B96/'FIT_PARENT.pkl').read_bytes())
# Explicitly aggregate the other twelve documents, independent of subtraction.
parents={};entries=0
for held in c.FIT:
    table={name:{} for name,_ in c.p.LAYERS}
    for doc,raw in rebuilt.items():
        if doc==held:continue
        for name,items in raw.items():
            for addr,counts in items.items():table[name].setdefault(addr,c.Counter()).update(counts)
    parents[held]={name:{addr:(dict(v),sum(v.values())) for addr,v in items.items()} for name,items in table.items()}
    for name,items in full.items():
        for addr,counts in items.items():
            expected=counts-rebuilt[held][name].get(addr,c.Counter());actual=parents[held][name].get(addr,({},0))[0]
            assert dict(expected)==actual;entries+=len(expected)
def scalar(st,y,table):
    addr,on=keys(st);prob=1/(c.p.EOS-2048+1)
    for name,alpha in c.p.LAYERS:
        if name in ('u','RECENT') and not on:continue
        counts,total=table[name].get(addr[name],({},0));prob=(counts.get(y,0)+alpha*prob)/(total+alpha)
    return prob
with c.np.load(c.H/'PARENT_LOGPROBS.npz') as z:stored_full=z['full'];lodo=z['lodo']
fulltable={name:{addr:(dict(v),sum(v.values())) for addr,v in table.items()} for name,table in full.items()}
states={d:(c.p.START,c.p.START,'',(),()) for d in c.FIT};maxparent=0.;chars=0
for i,r in enumerate(records):
    if r['doc'] not in states:continue
    d=r['doc'];st=states[d];lf=ll=0.
    assert list(reversed(st[4]))==r['sources']
    for y in [*map(ord,r['w']),r['d']]:lf+=c.math.log(scalar(st,y,fulltable));ll+=c.math.log(scalar(st,y,parents[d]));st=step(st,y);chars+=1
    maxparent=max(maxparent,abs(lf-stored_full[i]),abs(lf-bank['base'][i]),abs(ll-lodo[i]));states[d]=st
assert maxparent<1e-10
dist={k:c.np.array(v) for k,v in c.load(c.H/'DISTRIBUTIONS.json').items()};primary=c.np.array(next(m for m in c.load(c.B97/'MODEL.json') if m['kind']=='GATE_SHARED')['pi'])
fixed=c.np.array(next(m for m in c.load(c.B97/'MODEL.json') if m['kind']=='GATE_FIXED')['pi']);old=c.np.array(next(m for m in c.load(c.a.B96/'MODEL.json') if m['kind']=='SHARED')['pi'])
for name,source in zip(c.KINDS,(primary,c.np.ones(len(primary)),fixed,old)):
    pi=dist[name];assert c.np.array_equal(pi[:9],primary[:9]);assert abs(pi.sum()-1)<1e-13
    assert c.np.max(abs(pi[9:]/pi[9:].sum()-source[9:]/source[9:].sum()))<1e-13
result=c.load(c.H/'RESULT.json');preds=c.np.load(c.H/'PREDICTIONS.npz');maxpred=0.;maxcredit=0.;gradchecks={}
for dataset,members,basekey in (('FIT_FULL',c.FIT,'full'),('FIT_LODO',c.FIT,'lodo'),('DIAG',c.DIAG,'bank')):
    ix=c.np.flatnonzero(c.np.isin(bank['doc'],members));assert c.np.array_equal(ix,preds[dataset+'_rows'])
    base=bank['base'][ix] if basekey=='bank' else (stored_full if basekey=='full' else lodo)[ix]
    for name,pi in dist.items():
        prefix=dataset+'_'+name+'_';lp=preds[prefix+'lp'];post=c.np.zeros(len(pi)-9)
        values={k:c.np.empty(len(ix)) for k in ('lp','gen_match','copy_match','gen_invalid','copy_invalid','none','gen_target_mass','valid_gen_mass')}
        for startrow in range(0,len(ix),256):
            sl=slice(startrow,min(startrow+256,len(ix)));rows=ix[sl];V=bank['valid'][rows];hit=bank['hit'][rows]
            invalid=~V;fallback=invalid@pi;mass=hit@pi
            with c.np.errstate(divide='ignore'):logq=c.np.logaddexp(base[sl]+c.np.log(fallback),bank['bd'][rows]+c.np.log(mass))
            rr=c.np.exp(base[sl]-logq);dd=c.np.zeros(len(rows));has=mass>0;dd[has]=c.np.exp(bank['bd'][rows][has]-logq[has])
            got={'lp':logq,'gen_match':dd*(hit[:,9:]@pi[9:]),'copy_match':dd*(hit[:,1:9]@pi[1:9]),'gen_invalid':rr*(invalid[:,9:]@pi[9:]),'copy_invalid':rr*(invalid[:,1:9]@pi[1:9]),'none':rr*pi[0],'gen_target_mass':hit[:,9:]@pi[9:],'valid_gen_mass':V[:,9:]@pi[9:]}
            for key,v in got.items():values[key][sl]=v;maxcredit=max(maxcredit,float(c.np.max(abs(v-preds[prefix+key][sl]))))
            if name=='SHARED' and dataset!='DIAG':post+=pi[9:]*(invalid[:,9:].T@rr+hit[:,9:].T@dd)
        for strata,take in (('all',c.np.ones(len(ix),bool)),('generated_noncopy',bank['noncopy'][ix]),('outside_generated_noncopy',~bank['noncopy'][ix])):
            saved=result['summaries'][dataset][name][strata];assert saved['rows']==int(take.sum())
            for key,v in values.items():assert abs(float(v[take].sum())-saved[key+'_sum'])<1e-8
        assert abs(result['summaries'][dataset][name]['BPC']+float(values['lp'].sum()/c.math.log(2)/bank['symbols'][ix].sum()))<1e-10
        if name=='SHARED' and dataset!='DIAG':
            amount=post.sum();g=(pi[9:]/pi[9:].sum())*amount-post;shared=c.np.zeros(53)
            for i,prog in enumerate(c.b.PROGRAMS):
                for col in (i//56,37+prog[1],45+prog[2]):shared[col]+=g[i]
            saved=c.load(c.H/'GEN_DATA_GRADIENT.json')[dataset];err=max(float(c.np.max(abs(g-saved['action_data_gradient']))),float(c.np.max(abs(shared-saved['shared_feature_data_gradient']))));assert err<1e-8;gradchecks[dataset]=err
    for name in c.KINDS[1:]:
        diff=(preds[dataset+'_SHARED_lp']-preds[dataset+'_'+name+'_lp'])/c.math.log(2);perdoc=c.np.array([c.math.fsum(diff[bank['doc'][ix]==d]) for d in members]);rng=c.np.random.default_rng(9801)
        ci=c.np.quantile([c.math.fsum(perdoc[j]) for j in rng.integers(0,len(members),size=(1000,len(members)))],[.025,.975]);saved=result['contrasts'][dataset][name]
        assert abs(float(diff.sum())-saved['gain_bits'])<1e-8 and c.np.max(abs(ci-saved['document_CI']))<1e-8
        assert abs(float(diff[bank['noncopy'][ix]].sum())-saved['generated_noncopy_gain_bits'])<1e-8
        for entry,d,value in zip(saved['per_document'],members,perdoc):assert entry['doc']==d and abs(entry['gain_bits']-value)<1e-8
assert maxcredit<1e-9
for name in c.KINDS:
    for key in ('gen_match','copy_match','gen_invalid','copy_invalid','none'):
        delta=float((preds['FIT_LODO_'+name+'_'+key]-preds['FIT_FULL_'+name+'_'+key]).sum());assert abs(delta-result['parent_credit_change'][name][key+'_delta'])<1e-8
    fitrows=preds['FIT_FULL_rows'];generated=bank['noncopy'][fitrows]
    delta=float((preds['FIT_LODO_'+name+'_gen_match']-preds['FIT_FULL_'+name+'_gen_match'])[generated].sum())
    assert abs(delta-result['parent_credit_change'][name]['generated_noncopy_gen_match_delta'])<1e-8
fitrows=preds['FIT_FULL_rows'];assert abs(float((lodo[fitrows]-bank['base'][fitrows]).sum()/c.math.log(2))-result['parent_R_LODO_minus_full_bits'])<1e-8
grad=c.load(c.H/'GEN_DATA_GRADIENT.json');gf=c.np.array(grad['FIT_FULL']['shared_feature_data_gradient']);gl=c.np.array(grad['FIT_LODO']['shared_feature_data_gradient'])
assert abs(float(c.np.max(abs(gl-gf)))-result['GEN_gradient_comparison']['max_abs_shared_gradient_change'])<1e-8
contrast=result['contrasts']['DIAG']['UNIFORM'];quality=contrast['gain_bits']>=1 and contrast['document_CI'][0]>0
assert result['quality_gate']==quality and result['fit_parameter_updates']==0
assert result['status']==('LIMITED_GEN_SELECTION_SIGNAL' if quality else 'NO_GAIN_IN_FIXED_GATE_GEN_SELECTION_SCOPE')
c.save('AUDIT.json',dict(status='PASS',independent_chunk_counts_all_FIT_docs=True,LODO_explicit_other_twelve_aggregations=len(parents),LODO_count_cells=entries,parent_target_characters=chars,max_parent_logprob_error=maxparent,fixed_gate_COPY_and_GEN_conditionals=True,full_predictions_Credit_CI_replayed=True,max_prediction_credit_error=maxcredit,GEN_data_gradient_errors=gradchecks,fit_parameter_updates=0,EVAL_content_read=False,internal_seconds=c.time.perf_counter()-start))
print('PASS fixed GEN intervention and exact LODO Credit')
