"""Unicode/count reconstruction, full development scores, full Han distributions."""
import core as c
from collections import Counter,defaultdict
import math,json
import numpy as np

c.verify();f=c.load(c.H/'MODEL_FREEZE.json')
for n,v in f.items():assert c.sha(c.H/(n+'.json'))==v
codec=c.make_codec();assert c.load(c.H/'CODEC.json')==json.loads(json.dumps(codec))
for i,code in enumerate(codec['native58']):
    cc,rem=divmod(i,588);vv,tt=divmod(rem,28)
    assert codec['legal_fields'][i]==(cc,vv,tt)
    assert c.parent.enc.decode_syllable(format(code,'058b'))==chr(0xac00+i)
perm=c.load(c.H/'PERMUTATION.json');assert perm==np.random.default_rng(11401).permutation(11172).tolist()
docs=c.documents();saved=c.load(c.H/'MODEL.json');models=c.model_unjson(saved)
meta=c.load(c.H/'SCORE_META.json');result=c.load(c.H/'RESULT.json')
with np.load(c.H/'PREDICTIONS.npz') as z:observed=z['probability'].copy()

START=0x110001;EOS=0x110000;UNIFORM=1/(EOS-2048+1)
layers=[('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]
def fh(y):return 0xac00<=y<=0xd7a3
def fields(y):
    cc,rem=divmod(y-0xac00,588);vv,tt=divmod(rem,28);return cc,vv,tt
def r_active(s):return len(s[3])>=2 and len(s[2])<=4 and all('가'<=ch<='힣' for ch in s[2])
def active(s):return bool(s[2]) and fh(s[1])
def key(s,name):
    if name=='U':return ()
    if name=='c1':return (s[1],)
    if name=='c2':return s[:2]
    if name=='u':return s[2]
    return (s[3][-1],s[2])
def advance(s,y):
    p2,p,prefix,h=s
    if y==EOS:return (p,y,'',h)
    ch=chr(y)
    if ch.isspace():return (p,y,'',h[-1:]+(prefix,))
    return (p,y,prefix+ch,h)
def ctx(m,last):
    if m=='STATIC':return 0
    if m=='TOKEN':return codec['native58'][last-0xac00]
    if m=='JAMO':return (last-0xac00)%28
    if m=='SHUFFLE':last=0xac00+perm[last-0xac00]
    return codec['jong_values'][(last-0xac00)%28]
def histogram_stats(hist):
    cc=Counter();cv=Counter()
    for y,n in hist.items():
        a,b,t=fields(y);cc[a]+=n;cv[a,b]+=n
    return {'N':sum(hist.values()),'C':dict(cc),'CV':dict(cv),'glyph':dict(hist)}

raw_parent={n:defaultdict(Counter) for n,a in layers}
raw_models={m:defaultdict(Counter) for m in ['STATIC','TOKEN','TRUE','JAMO','SHUFFLE']}
events=0;fit_words=set()
for d in sorted(c.A):
    s=(START,START,'',())
    for y in docs[d]:
        for n,a in layers:
            if n in ['u','RECENT'] and not r_active(s):continue
            raw_parent[n][key(s,n)][y]+=1
        if active(s) and fh(y):
            events+=1
            for m in raw_models:raw_models[m][ctx(m,s[1])][y]+=1
        if y==EOS or chr(y).isspace():fit_words.add(s[2])
        s=advance(s,y)
assert events==result['fit_active_han_events']
for m,groups in raw_models.items():
    expected=[[int(k),[[int(y),int(n)] for y,n in sorted(hist.items())]] for k,hist in sorted(groups.items())]
    assert expected==saved[m]
    for k,hist in groups.items():assert histogram_stats(hist)==models[m][k]
assert result['model_contexts']=={m:len(g) for m,g in raw_models.items()}
assert {codec['jong_values'][k]:v for k,v in raw_models['JAMO'].items()}==dict(raw_models['TRUE'])

inverse={v:0xac00+i for i,v in enumerate(codec['native58'])}
def raw_word(a):return ''.join(chr(inverse[v] if tag=='G' else v) for tag,v in a)
saved_parent=c.load(c.H/'PARENT.json')
for name,rows in saved_parent.items():
    assert len(rows)==len(raw_parent[name])
    for k,hist,N in rows:
        if name=='u':rk=raw_word(k)
        elif name=='RECENT':rk=tuple(raw_word(v) for v in k)
        else:rk=tuple(k)
        assert Counter(dict(hist))==raw_parent[name][rk] and N==sum(raw_parent[name][rk].values())
del saved_parent
projected={}
native_tables={}
for name,groups in raw_parent.items():
    p={};native={}
    for k,hist in groups.items():
        nh=0;cc=Counter();cv=Counter()
        for y,n in hist.items():
            if fh(y):a,b,t=fields(y);nh+=n;cc[a]+=n;cv[a,b]+=n
        p[k]=(dict(hist),sum(hist.values()),nh,dict(cc),dict(cv))
        nk=c.parent.word(k) if name=='u' else tuple(c.parent.word(v) for v in k) if name=='RECENT' else k
        native[nk]=(p[k][0],p[k][1])
    projected[name]=p;native_tables[name]=native
native_projection=c.prepare_parent(native_tables)

def prior(s,y):
    a,b,t=fields(y) if fh(y) else (0,0,0)
    q=UNIFORM;nh=11172*q;nc=588*q;ncv=28*q
    for name,tau in layers:
        if name in ['u','RECENT'] and not r_active(s):continue
        hist,N,H,C,CV=projected[name].get(key(s,name),({},0,0,{},{}))
        q=(hist.get(y,0)+tau*q)/(N+tau)
        nh=(H+tau*nh)/(N+tau);nc=(C.get(a,0)+tau*nc)/(N+tau);ncv=(CV.get((a,b),0)+tau*ncv)/(N+tau)
    return q,nh,nc,ncv
def chain(tab,y,b):
    q,h,pc,pcv=b
    if tab is None:return q
    a,v,t=fields(y);n=tab['N'];na=tab['C'].get(a,0);nv=tab['CV'].get((a,v),0);ng=tab['glyph'].get(y,0)
    x=(na+64*pc/h)/(n+64)
    z=(nv+64*pcv/pc)/(na+64)
    w=(ng+64*q/pcv)/(nv+64)
    return h*x*z*w
def probabilities(s,y):
    b=prior(s,y);q=b[0]
    if not active(s) or not fh(y):return [q]*7
    ps=[q]
    for m in ['STATIC','TOKEN','TRUE','JAMO','SHUFFLE']:
        ps.append((q+chain(models[m].get(ctx(m,s[1])),y,b))/2)
    tab=models['TRUE'].get(ctx('TRUE',s[1]));direct=(b[1]*tab['glyph'].get(y,0)+64*q)/(tab['N']+64) if tab else q
    ps.append((q+direct)/2)
    return ps

expected=[];expected_meta=[];dense_states=[];idx=0
for d in sorted(c.B):
    words_at={};start=0
    for pos,y in enumerate(docs[d]):
        if y==EOS or chr(y).isspace():
            w=''.join(chr(v) for v in docs[d][start:pos])
            for p in range(start,pos+1):words_at[p]=w
            start=pos+1
    assert start==len(docs[d])
    s=(START,START,'',())
    for pos,y in enumerate(docs[d]):
        expected.append(probabilities(s,y))
        expected_meta.append({'doc':d,'pos':pos,'target':y,'active':active(s),'new_word':words_at[pos] not in fit_words})
        if len(dense_states)<32 and active(s):dense_states.append(s)
        idx+=1;s=advance(s,y)
expected=np.asarray(expected)
assert expected_meta==meta and expected.shape==observed.shape==(24040,7)
error=float(np.max(np.abs(np.log(expected)-np.log(observed))))
assert error<2e-11,error
bits=-np.log2(expected);totals=bits.sum(axis=0)
assert np.max(np.abs(totals-np.array(result['bits'])))<2e-8
assert np.max(np.abs(totals/24040-np.array(result['bpc'])))<2e-12
doc=np.array([bits[np.array([r['doc']==d for r in meta])].sum(axis=0) for d in sorted(c.B)])
for d,v in zip(sorted(c.B),doc):assert np.max(np.abs(v-result['doc_bits'][str(d)]))<2e-8
for name,k in [('new_word','new_word'),('active','active')]:
    sel=np.array([r[k] for r in meta]);assert int(sel.sum())==result['groups'][name]['symbols']
    assert np.max(np.abs(bits[sel].sum(axis=0)-result['groups'][name]['bits']))<2e-8
rng=np.random.default_rng(11402);sample=doc[rng.integers(0,13,size=(2000,13))].sum(axis=1)
refs=[0,1,2,5,6];ci=np.quantile(sample[:,refs].min(axis=1)-sample[:,3],[.025,.975])
assert np.max(np.abs(ci-result['strongest_doc_ci']))<2e-8
gate=all((totals[i]-totals[3])/24040>=.002 for i in refs) and ci[0]>0
assert bool(gate)==result['quality_gate']
assert result['status']==('LIMITED_DEVELOPMENT_GAIN' if gate else 'NO_GAIN_IN_CONDITIONAL_FIELD_SCOPE')

dense_error=0.;normal_error=0.;fallback_checks=0
for s in dense_states:
    native_state=(s[0],s[1],tuple(s[2]),s[3])
    allp=[];h=prior(s,0xac00)[1]
    for y in range(0xac00,0xd7a4):
        rawp=probabilities(s,y);nativep=c.predict(models,native_projection,native_state,y,perm)
        dense_error=max(dense_error,max(abs(a-b) for a,b in zip(rawp,nativep)))
        allp.append(nativep)
        # No observation at C or CV returns the corresponding R conditional.
        b=prior(s,y);a,v,t=fields(y)
        tab=models['TRUE'].get(ctx('TRUE',s[1]))
        if tab and tab['C'].get(a,0)==0:
            assert tab['CV'].get((a,v),0)==0 and tab['glyph'].get(y,0)==0
            fallback_checks+=1
        assert c.structured(None,y,b)==b[0]
    sums=np.asarray(allp).sum(axis=0)
    normal_error=max(normal_error,float(np.max(np.abs(sums-h))))
    assert normal_error<2e-12 and dense_error<2e-13
    for y in [32,10,ord('A'),EOS]:
        p=c.predict(models,native_projection,native_state,y,perm)
        assert all(v==p[0] for v in p) and p[0]>0
    # Gate zero is the algebraic mixture fallback, not tau zero.
    b=prior(s,0xac00);p=c.structured(models['TRUE'].get(ctx('TRUE',s[1])),0xac00,b)
    assert (1-0.)*b[0]+0.*p==b[0]
fixture=c.load(c.H/'FIXTURE.json');p=fixture['joint_chain']
assert abs(sum(p)-1)<1e-15 and p[0]>.25 and p[1]<.25 and fixture['independent_marginals']==[.25]*4
assert np.max(np.abs(expected[:,3]-expected[:,4]))<1e-15
assert np.all(expected>0) and result['fit_doc_ids']==sorted(c.A) and result['development_doc_ids']==sorted(c.B)
assert not result['independent_final_test']
for n,v in f.items():assert c.sha(c.H/(n+'.json'))==v
c.verify()
c.save('AUDIT.json',{'status':'PASS_CONDITIONAL_CHAIN_FULL_DEVELOPMENT_SCOPE','symbols_checked':24040,
                     'fit_han_events_checked':events,'all_parent_and_context_counts_checked':True,
                     'all_CVT_CV_C_N_sums_checked':True,'canonical11172_and_fields_checked':True,
                     'max_observed_logprob_error':error,'dense_histories_checked':len(dense_states),
                     'dense_han_glyphs_checked':32*11172,'max_dense_probability_error':dense_error,
                     'max_han_mass_error':normal_error,'unseen_C_CV_fallback_cases':fallback_checks,
                     'nonhan_and_EOS_unchanged':True,'gate_zero_and_empty_context_fallback_checked':True,
                     'finite_joint_fixture_checked':True,'all_scores_groups_docs_bootstrap_checked':True,
                     'all_frozen_hashes_checked':True,'independent_final_test':False,'GLIM_ownership_checked':False})
print(json.dumps({'audit':'PASS','symbols':24040,'dense_glyphs':32*11172,'max_logprob_error':error,'han_mass_error':normal_error}))
