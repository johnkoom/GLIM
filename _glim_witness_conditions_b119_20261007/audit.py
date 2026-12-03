"""Unicode/Counter verification. Does not import the production learner."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;P=ROOT/'_glim_conditional_fields_b114_20261006'
spec=importlib.util.spec_from_file_location('b119_unicode_reference',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
    p=H/n;assert not p.exists();data=(json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    assert len(data)<=64*1024**2;p.write_bytes(data)
def verify():
    for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
PROPOSE=[0,9,13,24,28,32];CONFIRM=[38,49,53,69,80,84,88]
A=PROPOSE+CONFIRM;B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
WIDTH={'TRUE':58,'SHUFFLE':58,'JAMO':15,'TOKEN':14};NAMES=['R','FIXED','SUPPORT','SHARED','ERROR_TRUE','INPUT_TRUE','ERROR_SHUFFLE','ERROR_JAMO','ERROR_TOKEN'];REFS=[0,1,2,3,5,6,8]

def records(docs,ids):
    out=[]
    for d in sorted(ids):
        two=[];state=(ref.START,ref.START,'',())
        for pos,y in enumerate(docs[d]):
            out.append((d,pos,y,tuple(two),state,not bool(state[2])))
            if ref.han(y):two=(two+[y])[-2:]
            state=ref.advance(state,y)
    return out

def encode(pair,kind,codec,perm):
    def one(y):
        n=y-0xac00
        if kind=='TOKEN':return n
        if kind=='TRUE':return codec['native58'][n]
        if kind=='SHUFFLE':return codec['native58'][perm[n]]
        c,v,t=ref.fields(y);return 1024*c+32*v+t
    return (one(pair[0])<<WIDTH[kind])+one(pair[1]) if len(pair)==2 else 0

def branch(x,p):
    if p is None:return 0
    assert len(p['bits']) in (1,2) and sum(1<<i for i in p['bits'])==p['mask']
    return int(sum((x>>i)&1 for i in p['bits'])%2==p['value'])

def counters(rows,kind,p,codec,perm):
    cs=[Counter(),Counter()]
    for r in rows:
        if len(r[3])==2 and ref.han(r[2]):cs[branch(encode(r[3],kind,codec,perm),p)][r[2]]+=1
    return [ref.stats(c) for c in cs]

def probability(r,kind,p,tables,base,codec,perm):
    if len(r[3])<2 or not ref.han(r[2]):return base[0]
    b=branch(encode(r[3],kind,codec,perm),p);_,ss=ref.conditional(tables[b],r[2],base)
    return (base[0]+base[1]*math.prod(ss))/2

def regenerate(rows,kind,mode,bases,codec,perm):
    # Replays birth with a bit-position loop rather than production bitset picking.
    xs=[encode(r[3],kind,codec,perm) for r in rows]
    eligible=[i for i,r in enumerate(rows) if len(r[3])==2 and (mode=='INPUT' or ref.han(r[2]))]
    width=2*WIDTH[kind];variable=0
    if eligible:
        for i in eligible:variable|=xs[i]^xs[eligible[0]]
    if mode=='ERROR':
        priority=sorted(eligible,key=lambda i:(math.log(bases[i][0]),rows[i][0],rows[i][1]))
        by_y={}
        for i in priority:by_y.setdefault(rows[i][2],[]).append(i)
        pairs=[]
        for ids in by_y.values():
            for t in range(min(len(ids)-1,8)):
                i=ids[t];j=next((z for z in ids[t+1:] if rows[z][0]!=rows[i][0]),ids[t+1])
                if rows[i][0]!=rows[j][0]:pairs.append((i,j))
        pairs.sort(key=lambda p:(math.log(bases[p[0]][0])+math.log(bases[p[1]][0]),p))
    else:
        priority=sorted(eligible,key=lambda i:(hashlib.sha256(str(xs[i]).encode('ascii')).digest(),rows[i][0],rows[i][1]))
        pairs=[(priority[t],priority[(17*t+1)%len(priority)]) for t in range(min(4096,len(priority)))] if priority else []
    births=[];seen=set();evaluated=0
    for t,(i,j) in enumerate(pairs):
        if evaluated>=4096 or len(seen)>=64:break
        if rows[i][0]==rows[j][0]:continue
        n=priority[(37*t+11)%len(priority)]
        if mode=='ERROR':
            n=next((z for z in priority[(37*t+11)%len(priority):] if rows[z][2]!=rows[i][2]),None)
            if n is None:continue
        evaluated+=1;d=xs[i]^xs[j];e=xs[i]^xs[n]
        order=list(range(t%width,width))+list(range(t%width))
        one=next((b for b in order if variable>>b&1 and not (d>>b&1) and e>>b&1),None)
        zero=next((b for b in order if variable>>b&1 and d>>b&1 and not (e>>b&1)),None)
        other=next((b for b in order if variable>>b&1 and d>>b&1 and e>>b&1),None)
        proposed=[]
        if one is not None:proposed.append([one])
        if zero is not None and other is not None:proposed.append(sorted([zero,other]))
        for bits in proposed:
            value=sum(xs[i]>>b&1 for b in bits)%2;key=(tuple(bits),value)
            if key in seen:continue
            if len(seen)>=64:break
            seen.add(key);p={'bits':bits,'mask':sum(1<<b for b in bits),'value':value}
            births.append({'condition':p,'rows':[i,j,n],'docs':[rows[z][0] for z in (i,j,n)],
                           'same_output_pair':rows[i][2]==rows[j][2]})
    return births,evaluated

verify();start=time.perf_counter();codec=load(H/'CODEC.json');perm=load(H/'PERMUTATION.json')
assert codec==load(P/'CODEC.json') and sorted(perm)==list(range(11172))
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
g=records(docs,PROPOSE);c=records(docs,CONFIRM);aa=records(docs,A);bb=records(docs,B)
_,prop,_,_=ref.reconstruct(docs,PROPOSE,codec,load(P/'PERMUTATION.json'))
_,full,old_shared,old_tables=ref.reconstruct(docs,A,codec,load(P/'PERMUTATION.json'))
cbase=[ref.prior(prop,r[4],r[2]) for r in c];gbase=[ref.prior(prop,r[4],r[2]) for r in g]
births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json')
max_gain_error=0.;witness_count=0;candidate_count=0;max_log_error=0.
for name,trace in births.items():
    rebuilt,attempts=regenerate(g,trace['kind'],trace['mode'],gbase,codec,perm)
    assert rebuilt==trace['trace'] and attempts==trace['witnesses']
    kind=trace['kind'];variable=0;eligible=[r for r in g if len(r[3])==2 and (trace['mode']=='INPUT' or ref.han(r[2]))]
    if eligible:
        first=encode(eligible[0][3],kind,codec,perm)
        for r in eligible:variable|=encode(r[3],kind,codec,perm)^first
    assert variable==trace['variable_mask'] and trace['candidates']<=64 and trace['witnesses']<=4096
    seen=set()
    for witness in trace['trace']:
        i,j,n=witness['rows'];p=witness['condition'];xs=[encode(g[z][3],kind,codec,perm) for z in (i,j,n)]
        assert branch(xs[0],p)==branch(xs[1],p)==1 and branch(xs[2],p)==0
        assert not p['mask']&~variable and g[i][0]!=g[j][0]
        assert witness['docs']==[g[z][0] for z in (i,j,n)]
        if trace['mode']=='ERROR':assert g[i][2]==g[j][2] and g[i][2]!=g[n][2]
        seen.add((tuple(p['bits']),p['value']));witness_count+=1
    assert len(seen)==trace['candidates']==len(checks[name])
    root=counters(g,kind,None,codec,perm);q0=[probability(r,kind,None,root,b,codec,perm) for r,b in zip(c,cbase)]
    accepted=[]
    for check in checks[name]:
        p=check['condition'];assert (tuple(p['bits']),p['value']) in seen
        tabs=counters(g,kind,p,codec,perm);gain=Counter();support=[0,0]
        for r,b,q in zip(c,cbase,q0):
            got=probability(r,kind,p,tabs,b,codec,perm);gain[r[0]]+=math.log2(got/q)
            if len(r[3])==2 and ref.han(r[2]):support[branch(encode(r[3],kind,codec,perm),p)]+=1
        sg=[t[1] for t in tabs];dc=[gain[d] for d in CONFIRM];total=math.fsum(dc)
        desc=2+len(p['bits'])*math.ceil(math.log2(2*WIDTH[kind]));penalty=desc+math.log2(len(checks[name])+1)
        decision=min(sg+support)>=16 and total>penalty and sum(v>0 for v in dc)>=4
        assert check['support_propose']==sg and check['support_confirm']==support
        assert check['accepted']==decision and check['description_bits']==desc
        assert abs(check['penalty_bits']-penalty)<1e-12 and abs(check['score']-(total-penalty))<1e-7
        error=max(abs(total-check['gain_bits']),max(abs(a-b) for a,b in zip(dc,check['doc_gain_bits'])))
        max_gain_error=max(max_gain_error,error);assert error<1e-7
        if decision:accepted.append((total-penalty,p))
        candidate_count+=1
    selected=models[name]['condition']
    assert (selected is None)==(not accepted)
    allowed=[v for v in checks[name] if v['accepted']]
    exact_choice=min(allowed,key=lambda v:(-v['score'],tuple(v['condition']['bits']),v['condition']['value']))['condition'] if allowed else None
    assert exact_choice==selected
    if selected is not None:
        score=next(v for v,p in accepted if p==selected);assert max(v for v,p in accepted)-score<1e-7
    expected=counters(aa,kind,selected,codec,perm)
    for raw,tab in zip(models[name]['hist'],expected):assert dict(raw)==tab[0]
shared=counters(aa,'TRUE',None,codec,perm)
for raw,tab in zip(models['SHARED']['hist'],shared):assert dict(raw)==tab[0]
tabs={name:counters(aa,m['kind'],m['condition'],codec,perm) for name,m in models.items()}
support=Counter()
for r in aa:
    if ref.active(r[4]):support[r[4][2]]+=1
gate=load(ROOT/'_glim_prefix_use_b115_20261006'/'MODEL.json')['final_gate']['support']
pred=[]
for r in bb:
    base=ref.prior(full,r[4],r[2]);rr=base[0];fixed=rr;ss=rr;n=0
    if ref.active(r[4]):
        n=support[r[4][2]]
        if ref.han(r[2]):
            ctx=codec['jong_values'][(r[4][1]-0xac00)%28]
            _,cond=ref.conditional(old_tables['TRUE'].get(ctx),r[2],base);ss=base[1]*math.prod(cond);fixed=(rr+ss)/2
    bucket=0 if n==0 else 1 if n<4 else 2 if n<16 else 3
    pp=[rr,fixed,(1-gate[bucket])*rr+gate[bucket]*ss]
    for name in NAMES[3:]:
        m=models[name];pp.append(probability(r,m['kind'],m['condition'],tabs[name],base,codec,perm))
    pred.append(pp)
pred=np.array(pred)
with np.load(H/'PREDICTIONS.npz') as z:stored=z['probability'];meta=z['rows']
assert np.array_equal(meta,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in bb]))
max_log_error=float(np.max(np.abs(np.log(pred)-np.log(stored))));assert max_log_error<1e-10
with np.load(H/'DENSE_CHECKS.npz') as z:dense=z['probability'];dbase=z['base'];dmeta=z['rows']
snapshots=[r for r in bb if len(r[3])==2 and ref.han(r[2])][:2];dense_error=0.;mass_error=0.
for si,r in enumerate(snapshots):
    assert list(dmeta[si])==[r[0],r[1],*r[3]]
    sums=[0.]*6;hanmass=ref.prior(full,r[4],0xac00)[1]
    for yi,y in enumerate(range(0xac00,0xd7a4)):
        row=(r[0],r[1],y,r[3],r[4],r[5]);base=ref.prior(full,r[4],y)
        assert max(abs(a-b) for a,b in zip(base,dbase[si,yi]))<1e-12
        for mi,name in enumerate(NAMES[3:]):
            m=models[name];q=probability(row,m['kind'],m['condition'],tabs[name],base,codec,perm)
            assert q>0;dense_error=max(dense_error,abs(q-dense[si,mi,yi]));sums[mi]+=q
    mass_error=max(mass_error,max(abs(s-hanmass) for s in sums))
assert dense_error<1e-12 and mass_error<1e-10
fixture=load(H/'FIXTURE.json');gg=codec['native58'][0];nn=codec['native58'][588]
for p in fixture['parity_witness_conditions']:
    assert branch((gg<<58)|gg,p)==branch((nn<<58)|nn,p)==1
    assert branch((gg<<58)|nn,p)==0
    if len(p['bits'])==2:
        for a in (gg,nn):
            for b in (gg,nn):assert branch((a<<58)|b,p)==int(a==b)
assert fixture['same_input_conflict_generates_no_condition'] and fixture['INPUT_targets_and_likelihood_changed_conditions_equal']
pairs=[(0xac00,0xac00),(0xae4c,0xae4c),(0xac00,0xae4c),(0xae4c,0xac00)]
fake=[(i,0,0xac00+(i%2)*588,pairs[i%4],None,False) for i in range(8)]
changed=[(r[0],r[1],32 if i%2 else ref.EOS,r[3],r[4],r[5]) for i,r in enumerate(fake)]
f0,_=regenerate(fake,'TRUE','INPUT',[[1.]*4]*8,codec,perm)
f1,_=regenerate(changed,'TRUE','INPUT',[[.001]*4]*8,codec,perm)
keys=lambda rows:sorted((tuple(w['condition']['bits']),w['condition']['value']) for w in rows)
assert keys(f0)==keys(f1)==sorted((tuple(p['bits']),p['value']) for p in fixture['INPUT_fixture_conditions'])
same=[(i,0,0xac00+(i%2)*588,(0xac00,0xac00),None,False) for i in range(8)]
none,_=regenerate(same,'TRUE','ERROR',[[.01]*4]*8,codec,perm);assert not none
empty=ref.stats(Counter());sparse=ref.stats(Counter({0xac00:1}));samplebase=(.001,.4,.02,.003)
rr,ss=ref.conditional(empty,0xac00,samplebase);assert max(abs(a-b) for a,b in zip(rr,ss))<1e-15
rr,ss=ref.conditional(sparse,0xae4c,samplebase);assert ss[1:]==rr[1:] and all(v>0 for v in ss)
rr,ss=ref.conditional(sparse,0xac1c,samplebase);assert ss[2]==rr[2] and all(v>0 for v in ss)
fb=fixture['runtime_fallback'];uniform=(1/11172,1.,1/19,1/399)
for i,y in enumerate(fb['targets']):
    for table,key in [(empty,'empty_probability'),(sparse,'sparse_probability')]:
        _,ss=ref.conditional(table,y,uniform);expected=(uniform[0]+math.prod(ss))/2
        assert abs(fb[key][i]-expected)<1e-15
loss=-np.log2(pred);docbits=np.array([loss[meta[:,0]==d].sum(axis=0) for d in B]);bpc=loss.sum(axis=0)/len(bb)
rng=np.random.default_rng(11902);draw=rng.integers(0,len(B),(2000,len(B)));samples=docbits[draw].sum(axis=1)
ci=np.quantile((samples[:,REFS]-samples[:,4,None]).min(axis=1),[.025,.975]);passed=bool(all(bpc[i]-bpc[4]>=.002 for i in REFS) and ci[0]>0)
result=load(H/'RESULT.json');assert result['quality_gate']==passed
assert np.max(np.abs(bpc-result['bpc']))<1e-10 and np.max(np.abs(ci-result['strongest_doc_ci']))<1e-7
assert result['models']==NAMES and result['symbols']==len(bb) and result['references']==REFS and result['doc_ids']==B
assert np.max(np.abs(loss.sum(axis=0)-result['bits']))<1e-7 and np.max(np.abs(docbits-result['doc_bits']))<1e-7
assert result['condition_selected']=={name:m['condition'] for name,m in models.items()}
assert result['propose_symbols']==len(g) and result['confirm_symbols']==len(c) and result['fit_symbols']==len(aa)
assert result['status']==('LIMITED_DEVELOPMENT_GAIN' if passed else 'NO_GAIN_IN_WITNESS_CONDITION_SCOPE')
verify();assert sha(H/'MODEL.json')==load(H/'MODEL_FREEZE.json')['model_sha256']
save('AUDIT.json',{'status':'PASS','scope':'Inherited Unicode R reference plus new Counter conditions/counts/probabilities/selection verification; not all-history or independence proof.',
     'candidate_confirmations_checked':candidate_count,'birth_witnesses_checked':witness_count,'max_confirmation_gain_error_bits':max_gain_error,
     'complete_birth_priority_rotation_and_limits_replayed':True,'fallback_empty_and_unseen_C_CV_checked':True,'synthetic_witness_checked':True,
     'development_probabilities_checked':int(pred.size),'max_logprob_error':max_log_error,'dense_Han_values_checked':int(dense.size),
     'dense_probability_error':dense_error,'Han_mass_error':mass_error,'seconds_internal':time.perf_counter()-start})
print(json.dumps(load(H/'AUDIT.json')))
