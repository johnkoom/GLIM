"""Independent sequential posterior and complete raw-likelihood audit; no learner import."""
import hashlib,importlib.util,json,math,time
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;EOS=0x110000;tick=time.perf_counter()
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,v):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def locked():
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
locked();m=load(H/'MODEL.json');docs=load(H/'DOCS.json');result=load(H/'RESULT.json')
freeze=load(H/'EXECUTION_FREEZE.json')
for n,k in [('PREDICTIONS.json','prediction'),('TICKETS.json','ticket'),('FINAL_STATE.json','state'),('RUNTIME_CHECKS.json','runtime_checks')]:
    assert sha(H/n)==freeze[k+'_sha256']
assert freeze['oracle_loaded_before_predictions'] is False
sp=importlib.util.spec_from_file_location('audit_encoder',ROOT/'glim_encoder.py')
encoder=importlib.util.module_from_spec(sp);sp.loader.exec_module(encoder)
@lru_cache(None)
def key(w):
    v=bytearray()
    for c in w:
        z=ord(c);native=0xac00<=z<=0xd7a3
        v.append(int(native));v.extend((int(encoder.encode_syllable(c),2) if native else z).to_bytes(8,'little'))
    return v.hex()
def near(a,b,tol=2e-9):assert abs(a-b)<=tol,(a,b,abs(a-b))
def vector(a,b,tol=2e-9):
    assert len(a)==len(b)
    for x,y in zip(a,b):near(x,y,tol)
def normalized(logs):
    mx=max(logs);v=[math.exp(x-mx) for x in logs];s=math.fsum(v)
    return [x/s for x in v]
OLD=ROOT/'_glim_relative_role_b139_20261008';book=load(OLD/'ADDRESS_BOOK.json')
inverse={e['key']:e['word'] for k in ('sources','contexts','outputs') for e in book[k]}
observed=Counter();chunks=0
for r in load(OLD/'TRAIN.json'):
    for w,n in [(inverse[r['source']],r['n']),(inverse[r['context']],r['n']),
                (book['outputs'][0]['word'],r['output0']),(book['outputs'][1]['word'],r['n']-r['output0'])]:
        observed.update({c:n for c in w});chunks+=n
assert m['chars']=={key(c):n for c,n in observed.items()}
assert m['char_total']==sum(observed.values()) and m['chunks']==chunks
relative=load(OLD/'MODEL.json')['models']['RELATIVE_ROLE_JOINT']
assert m['theta']==relative['theta']
assert m['literal_words']==[e['word'] for e in book['outputs']]
assert m['contexts']==[{'word':e['word'],'key':key(e['word']),'class':relative['u'][i]} for i,e in enumerate(book['contexts'])]
assert not any(m[k] for k in ('true_source_parents_provided','source_roles_provided','new_word_role_global_fit'))
white=[z for z in range(EOS) if not 0xd800<=z<=0xdfff and chr(z).isspace()]
U=EOS-2048-len(white);assert U==m['U'];assert m['boundary_size']==len(white)+1
near(m['stop'],chunks/(chunks+m['char_total']))
near((sum(observed.values())+len(observed)/U+(U-len(observed))/U)/(m['char_total']+1),1)
near((sum(m['boundary_counts'].values())+len(white)+1)/(chunks+len(white)+1),1)
assert m['boundary_counts']=={'32':2400,str(EOS):1200}
def cp(c):
    assert not c.isspace() and not 0xd800<=ord(c)<=0xdfff
    return (observed.get(c,0)+1/U)/(m['char_total']+1)
def logG(w):return math.log(m['stop'])+math.fsum(math.log1p(-m['stop'])+math.log(cp(c)) for c in w)
S=m['literal_words'];gs=[math.exp(logG(w)) for w in S];K=.75+.25*sum(gs)
def logword(p,w,d):
    assert d==EOS or d in white
    value=math.log(K*(p if w==S[0] else 1-p)) if w in S else math.log(.25)+logG(w)
    return value+math.log((m['boundary_counts'].get(str(d),0)+1)/(chunks+len(white)+1))
def logprefix(p,u):
    ids=[i for i,s in enumerate(S) if s.startswith(u)]
    if not ids:return math.log(.25)+logG(u)-math.log(m['stop'])
    gp=math.exp(logG(u))/m['stop']
    return math.log(.25*(gp-sum(gs[i] for i in ids))+K*sum(p if i==0 else 1-p for i in ids))
grid=m['grid'];assert grid==[i/20 for i in range(1,20)]
family=[]
for b in grid:
    for role in range(3):
        base=(.75*b+.25*gs[0])/K
        family.append([base if role==0 or ctx==2 else
                       1/(1+math.exp(-(math.log(base/(1-base))+m['theta'][2*(role-1)+ctx]))) for ctx in range(3)])
prior=[1/114]*57+[.5]
def projection(v):
    total=math.fsum(v[:-1])
    if total<=1e-300:return list(v)
    table=[v[3*j:3*j+3] for j in range(19)]
    row=[math.fsum(x) for x in table];col=[math.fsum(x[r] for x in table) for r in range(3)]
    out=[row[j]*col[r]/total for j in range(19) for r in range(3)]+[v[-1]]
    near(math.fsum(out),1);return out
names=['JOINT','FACTOR_UPDATE','MAP_READ','PRIOR_READ','SOURCE_KT','SOURCE_CONTEXT_KT','GLOBAL_KT']
pr=load(H/'PREDICTIONS.json');tickets=load(H/'TICKETS.json');assert pr['models']==names
books={};flogs={};factors={};global_counts=[0,0];rows=pr['rows'];index=0;regret={};max_prefix=0.
raw=0;loss=[0.]*7;within=[0.]*7;outside=[0.]*7;NI=NO=0;per_source={};empty=mixed=0
oracle=load(H/'ORACLE.json');matched={i for i,o in enumerate(oracle) if o['matched_family']}
assert len(docs)==2304 and len(oracle)==12 and matched==set(range(9))
ctxmap={e['word']:e['class'] for e in m['contexts']}
for di,doc in enumerate(docs):
    events=[];word='';history=[]
    for c in doc['text']:
        assert not 0xd800<=ord(c)<=0xdfff
        if c.isspace():events.append((word,ord(c)));word=''
        else:word+=c
    events.append((word,EOS));assert len(events)==3
    assert events[1][0]==oracle[doc['source_id']]['source']
    assert doc['step']==di%192 and doc['source_id']==di//192
    step=doc['step'];expected_class=0 if step<64 else 1 if step<128 else step%2
    expected_word='처음' if step in (63,127,191) else book['contexts'][expected_class+2*(step%2)]['word']
    assert events[0][0]==expected_word
    consumed=0
    for w,d in events:
        source=key(history[-1]) if history else 'START';ctx=ctxmap.get(history[-2],2) if len(history)>=2 else 2
        n=books.setdefault(source,[0]*6);flogs.setdefault(source,[math.log(x) for x in prior]);f=factors.setdefault(source,list(prior))
        a=sum(n[::2]);b=sum(n[1::2]);kt=(a+.5)/(a+b+1)
        values=[h[ctx] for h in family]+[kt];joint=normalized(flogs[source])
        ps=[math.fsum(x*y for x,y in zip(joint,values)),math.fsum(x*y for x,y in zip(f,values)),
            values[max(range(58),key=lambda j:joint[j])],math.fsum(x*y for x,y in zip(prior,values)),kt,
            (n[2*ctx]+.5)/(n[2*ctx]+n[2*ctx+1]+1),(global_counts[0]+.5)/(sum(global_counts)+1)]
        t=tickets[index];r=rows[index];index+=1
        assert t['doc']==r['doc']==di and t['source']==r['source']==source and t['ctx']==r['ctx']==ctx
        assert t['counts']==n and t['global']==global_counts
        vector(t['factor'],f);vector(t['joint'],joint);vector(t['p'],ps)
        assert r['word']==w and r['boundary']==d and r['raw_symbols']==len(w)+1
        logs=[logword(p,w,d) for p in ps];vector(r['log_probability'],logs,1e-8)
        prefix=[[logprefix(p,w[:j]) for p in ps] for j in range(len(w)+1)]
        assert len(r['prefix_log_probability'])==len(prefix)
        for actual,expected in zip(r['prefix_log_probability'],prefix):vector(actual,expected,1e-8)
        steps=[[prefix[j+1][i]-prefix[j][i] for i in range(7)] for j in range(len(w))]+[[logs[i]-prefix[-1][i] for i in range(7)]]
        assert len(r['next_symbol_log_probability'])==len(steps)
        for actual,expected in zip(r['next_symbol_log_probability'],steps):vector(actual,expected,1e-8)
        for p,lp in zip(ps,logs):
            chain=0.;u=''
            for c in w:chain+=logprefix(p,u+c)-logprefix(p,u);u+=c
            chain+=logword(p,u,d)-logprefix(p,u);near(chain,lp,1e-8)
        before=regret.setdefault(source,0.);u=''
        for c in w:
            u+=c;partial=before+(logprefix(ps[4],u)-logprefix(ps[0],u))/math.log(2)
            max_prefix=max(max_prefix,partial);assert partial<=1+1e-8
        sr=before+(logs[4]-logs[0])/math.log(2);regret[source]=sr
        max_prefix=max(max_prefix,sr);assert sr<=1+1e-8
        raw+=len(w)+1;consumed+=len(w)+1;empty+=not w;mixed+=any(ord(c)<128 for c in w)
        sid=str(doc['source_id']);pl=per_source.setdefault(sid,[0.]*7)
        if doc['source_id'] in matched:NI+=len(w)+1
        else:NO+=len(w)+1
        for j,lp in enumerate(logs):
            value=-lp/math.log(2);loss[j]+=value;pl[j]+=value
            (within if doc['source_id'] in matched else outside)[j]+=value
        if w in S:
            y=S.index(w);lik=[p if y==0 else 1-p for p in values]
            flogs[source]=[v+math.log(p) for v,p in zip(flogs[source],lik)]
            new=[v*p for v,p in zip(f,lik)];z=math.fsum(new)
            factors[source]=projection([v/z for v in new]);n[2*ctx+y]+=1;global_counts[y]+=1
        history.append(w)
    assert consumed==len(doc['text'])+1
assert index==len(rows)==len(tickets)==6912 and raw==result['raw_symbols'] and NI==result['matched_raw_symbols'] and NO==result['outside_raw_symbols']
vector(loss,result['bits'],2e-7);vector(within,result['matched_bits'],2e-7);vector(outside,result['outside_bits'],2e-7)
for k,v in per_source.items():vector(v,result['source_bits'][k],2e-7)
gate=all((within[j]-within[0])/NI>=.002 for j in range(1,7));assert gate==result['matched_quality_gate']
state=load(H/'FINAL_STATE.json');assert state['counts']==books and state['global']==global_counts
for k,f in factors.items():vector(f,state['factors'][k])
# Compose any disjoint observation bags with six integer additions.
composed=0
for n in books.values():
    left=[v//2 for v in n];right=[v-a for v,a in zip(n,left)];assert [a+b for a,b in zip(left,right)]==n
    direct=[]
    for i,h in enumerate(family):
        direct.append(math.log(prior[i])+math.fsum(n[2*c]*math.log(h[c])+n[2*c+1]*math.log1p(-h[c]) for c in range(3)))
    a=sum(n[::2]);b=sum(n[1::2])
    direct.append(math.log(.5)+math.lgamma(a+.5)+math.lgamma(b+.5)-math.lgamma(a+b+1)-2*math.lgamma(.5))
    # The production count evidence also equals an independently updated sequential posterior.
    sk=next(k for k,v in books.items() if v is n)
    vector(normalized(direct),normalized(flogs[sk]));composed+=1
# All Unicode continuation probabilities sum analytically, including unobserved scalar mass.
legal_checks=0
for p in [.001,.1,.5,.9,.999]:
    for u in ['',S[0],S[1],'새','가A','A','🙂']:
        gp=math.exp(logG(u))/m['stop'];extended=[i for i,w in enumerate(S) if w.startswith(u) and len(w)>len(u)]
        children=.25*((1-m['stop'])*gp-sum(gs[i] for i in extended))+K*sum(p if i==0 else 1-p for i in extended)
        ended=K*(p if u==S[0] else 1-p) if u in S else .25*math.exp(logG(u))
        near((children+ended)/math.exp(logprefix(p,u)),1,1e-10);legal_checks+=1
near(math.exp(logprefix(.5,'')),1)
native_keys={key(chr(z)) for z in range(0xac00,0xd7a4)};assert len(native_keys)==11172
assert key('가A')==key('가')+key('A') and key('가')!=key('A')
for z in range(0xd800,0xe000):
    try:cp(chr(z))
    except AssertionError:pass
    else:raise AssertionError('Surrogate accepted')
for base in grid:
    pb=(.75*base+.25*gs[0])/K
    near(1/(1+math.exp(-math.log(pb/(1-pb)))),pb)
    near(K*pb,.75*base+.25*gs[0]);near(K*(1-pb),.75*(1-base)+.25*gs[1])
runtime=load(H/'RUNTIME_CHECKS.json')
for ctx in range(3):
    vector(runtime['family_p_by_context'][str(ctx)],[h[ctx] for h in family])
    vector(runtime['zero_theta_p_by_context'][str(ctx)],[(.75*b+.25*gs[0])/K for b in grid for _ in range(3)])
assert len(runtime['prefix_fixtures'])==35
for f in runtime['prefix_fixtures']:
    near(f['log_prefix'],logprefix(f['p'],f['prefix']),1e-8)
    vector(f['log_word_and_boundary'],[logword(f['p'],f['prefix'],d) for d in [EOS,9,10,32]],1e-8)
# Exact alias certificate: a 2x2 diagonal posterior and matching product marginals.
context0=[F(1,2),F(1,10),F(9,10),F(1,2)]
table=[[F(1,10),F(1,2)],[F(1,2),F(9,10)]]
joint=[F(1,2),F(0),F(0),F(1,2)];ind=[F(1,4)]*4;prob=[x for row in table for x in row]
assert sum(w*p for w,p in zip(joint,context0))==sum(w*p for w,p in zip(ind,context0))==F(1,2)
near(float(sum(w*p for w,p in zip(joint,prob))),.5);near(float(sum(w*p for w,p in zip(ind,prob))),.5)
def fraction_update(weights):
    v=[w*p for w,p in zip(weights,prob)];z=sum(v);return [w/z for w in v]
jnext=fraction_update(joint);inext=fraction_update(ind)
# Projection preserves marginals of the independently projected posterior.
r0=sum(inext[:2]);r1=sum(inext[2:]);c0=inext[0]+inext[2];c1=inext[1]+inext[3]
inext=[r0*c0,r0*c1,r1*c0,r1*c1]
qj=sum(w*p for w,p in zip(jnext,prob));qi=sum(w*p for w,p in zip(inext,prob))
assert qj==F(41,50) and qi==F(33,50)
save('ALIAS_CERTIFICATE.json',{'scope':'EXACT_SEPARATE_TWO_PARENT_TWO_ROLE_COUNTEREXAMPLE_NOT_B139_THETA',
    'initial_prediction':.5,'after_context1_output0_joint':float(qj),'after_projection':float(qi),'joint_fraction':str(qj),'projected_fraction':str(qi)})
locked();summary={'verdict':'PASS','raw_events':index,'raw_symbols':raw,'causal_ticket_checks':index,'expert_programs':58,
    'independent_sequential_posterior':True,'production_prefix_values_compared':True,'production_zero_theta_compared':True,
    'joint_count_composition_books':composed,'max_every_raw_symbol_prefix_regret_bits':max_prefix,
    'legal_prefix_normalizations':legal_checks,'canonical_hangul_unique_keys':len(native_keys),'surrogates_rejected':2048,
    'empty_words_scored':empty,'ascii_words_scored':mixed,'quality_gate_pass':gate,'natural_transfer_proven':False,
    'seconds_internal':time.perf_counter()-tick}
save('AUDIT.json',summary);print(json.dumps(summary))
