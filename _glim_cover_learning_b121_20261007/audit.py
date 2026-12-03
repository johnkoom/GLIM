"""Independent Unicode/Counter probabilities and NumPy Boolean learner replay."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,math,struct,time
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_witness_conditions_b119_20261007';P=ROOT/'_glim_conditional_fields_b114_20261006'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('b121_unicode_reference',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b121_encoder_reference',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88];A=PROP+CONF;B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
WIDTH={'TRUE':58,'SHUFFLE':58,'JAMO':15,'TOKEN':14}
NAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO','COVER_TRUE','COVER_LABEL_SHUFFLE','COVER_SHUFFLE','COVER_JAMO','COVER_TOKEN'];REFS=[0,1,2,3,4,6,7,8,9]
def verify():
    for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256'],r['path']
def rows(docs,ids):
    out=[]
    for d in sorted(ids):
        two=[];s=(ref.START,ref.START,'',())
        for pos,y in enumerate(docs[d]):
            out.append((d,pos,y,tuple(two),s,not bool(s[2])))
            if ref.han(y):two=(two+[y])[-2:]
            s=ref.advance(s,y)
    return out
def encode(records,kind,codec,perm):
    def one(y):
        n=y-0xac00
        if kind=='TRUE':return codec['native58'][n]
        if kind=='SHUFFLE':return codec['native58'][perm[n]]
        if kind=='TOKEN':return n
        c,v,t=ref.fields(y);return 1024*c+32*v+t
    return [(one(r[3][0])<<WIDTH[kind])+one(r[3][1]) if len(r[3])==2 else 0 for r in records]
def predicate(xs,p):
    if p is None:return np.zeros(len(xs),dtype=np.int64)
    bits=[[(b,(r['value']>>b)&1) for b in range(116) if r['mask']>>b&1] for r in p['clauses']]
    # Explicit literal conjunction and disjunction, separate from packed bit masks.
    return np.array([int(any(all(x>>b&1==v for b,v in clause) for clause in bits)) for x in xs],dtype=np.int64)
def pkey(p):return tuple((r['mask'],r['value']) for r in p['clauses'])
def replay(xs,labels,width):
    n=len(xs);features=np.array([[bool(x>>b&1) for x in xs] for b in range(width)],dtype=np.bool_)
    trace=[];candidates={};tests=attempts=0
    for target in range(4):
        for polarity in (0,1):
            positive=labels[:,target]==polarity;uncovered=positive.copy();clauses=[]
            threshold=min(19*n,20*int(positive.sum())+2*n);denom=20*n
            for attempt in range(8):
                available=np.flatnonzero(uncovered)
                if len(available)<16:break
                seed=int(available[len(available)//2]);matched=np.ones(n,dtype=np.bool_);used=[];steps=[]
                for depth in range(4):
                    pc=int(np.sum(matched&positive));total=int(matched.sum())
                    if used and pc>=16 and pc*denom>=total*threshold:break
                    best=None;bp,bt=pc,total
                    for bit in range(width):
                        if bit in used:continue
                        value=int(features[bit,seed]);candidate=matched&(features[bit]==bool(value))
                        p=int(np.sum(candidate&positive));t=int(candidate.sum());tests+=1
                        if p<16 or p*bt<=bp*t:continue
                        best=(bit,value,candidate);bp,bt=p,t
                    if best is None:break
                    bit,value,matched=best;used.append(bit)
                    steps.append({'bit':bit,'value':value,'positive':bp,'total':bt})
                p=int(np.sum(matched&positive));t=int(matched.sum());accepted=bool(used and p>=16 and p*denom>=t*threshold)
                row={'target':target,'polarity':polarity,'attempt':attempt,'seed':seed,'steps':steps,'positive':p,'total':t,'accepted':accepted}
                if accepted:
                    mask=sum(2**bit for bit in used);value=sum(2**bit for bit in used if xs[seed]>>bit&1)
                    clause={'mask':mask,'value':value};clauses.append(clause)
                    pred={'clauses':[dict(r) for r in clauses]};candidates.setdefault(pkey(pred),pred)
                    uncovered &= ~matched;row['clause']=clause
                else:uncovered[seed]=False
                trace.append(row);attempts+=1
    return [candidates[k] for k in sorted(candidates)],trace,tests,attempts
def counter_tables(records,branches):
    out=[Counter(),Counter()]
    for r,b in zip(records,branches):
        if len(r[3])==2 and ref.han(r[2]):out[int(b)][r[2]]+=1
    return [ref.stats(t) for t in out]
def joint(records,branches,tables,base):
    # Independent Counter scalar formula; precomputed lexical base is target-blind.
    out=base[:,0].copy()
    for i,(r,b) in enumerate(zip(records,branches)):
        if len(r[3])<2 or not ref.han(r[2]):continue
        rr,ss=ref.conditional(tables[int(b)],r[2],tuple(base[i]))
        out[i]=(base[i,0]+base[i,1]*math.prod(ss))/2
    return out
verify();start=time.perf_counter();assert not (H/'AUDIT.json').exists()
codec=load(OLD/'CODEC.json');perm=load(OLD/'PERMUTATION.json')
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(11172)]==codec['native58']
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
g=rows(docs,PROP);c=rows(docs,CONF);a=rows(docs,A);b=rows(docs,B)
ids=[i for i,r in enumerate(g) if len(r[3])==2 and ref.han(r[2])]
labels=[]
for i in ids:
    cho,vowel,coda=enc.decompose_syllable(chr(g[i][2]))
    cl=len(enc.get_consonant_bits(cho));vl=len(enc.get_vowel_bits(vowel));tl=len(enc.get_consonant_bits(coda)) if coda else 0
    labels.append([int(tl>0),int(cl>=8),int(vl>=6),int(tl>=8)])
labels=np.array(labels,dtype=np.int8);target_record=load(H/'PROPOSAL_TARGETS.json')
assert target_record['row_ids']==ids and target_record['labels']==labels.tolist()
_,prop,_,_=ref.reconstruct(docs,PROP,codec,load(P/'PERMUTATION.json'))
_,full,_,old_tables=ref.reconstruct(docs,A,codec,load(P/'PERMUTATION.json'))
cb=np.array([ref.prior(prop,r[4],r[2]) for r in c]);bb=np.array([ref.prior(full,r[4],r[2]) for r in b])
births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json')
allxs={};tables={};checked_candidates=0;checked_tests=0;max_gain_error=0.
root=counter_tables(g,np.zeros(len(g),dtype=np.int64));q0=joint(c,np.zeros(len(c),dtype=np.int64),root,cb)
doc=np.array([r[0] for r in c])
for name,trace in births.items():
    kind=trace['kind'];width=2*WIDTH[kind];xg=encode(g,kind,codec,perm);xc=encode(c,kind,codec,perm)
    ys=labels.copy()
    if trace['label_shuffle']:
        rng=np.random.default_rng(12101)
        for d in PROP:
            group=[i for i,j in enumerate(ids) if g[j][0]==d];ys[group]=labels[rng.permutation(group)]
            assert Counter(map(tuple,ys[group]))==Counter(map(tuple,labels[group]))
    candidates,rebuilt,tests,attempts=replay([xg[i] for i in ids],ys,width)
    assert rebuilt==trace['trace'] and tests==trace['single_literal_tests'] and attempts==trace['seed_attempts']
    assert ys.sum(axis=0).tolist()==trace['binary_target_counts']
    assert len(candidates)==trace['candidates']<=64 and tests<=4*2*8*4*width
    assert [r['condition'] for r in checks[name]]==candidates
    selected_checks=[]
    for check in checks[name]:
        p=check['condition'];bg=predicate(xg,p);bc=predicate(xc,p)
        tab=counter_tables(g,bg);q=joint(c,bc,tab,cb);gain=np.log2(q/q0)
        sg=[t[1] for t in tab];sc=[sum(len(r[3])==2 and ref.han(r[2]) and int(branch)==v for r,branch in zip(c,bc)) for v in (0,1)]
        dg=[float(gain[doc==d].sum()) for d in CONF];total=float(gain.sum())
        desc=3+sum(2+sum(mask['mask']>>i&1 for i in range(width))*(math.ceil(math.log2(width))+1) for mask in p['clauses'])
        penalty=desc+math.log2(len(candidates)+1);accepted=min(sg+sc)>=16 and total>penalty and sum(v>0 for v in dg)>=4
        assert check['support_propose']==sg and check['support_confirm']==sc and check['description_bits']==desc
        assert check['accepted']==accepted and abs(check['penalty_bits']-penalty)<1e-12
        err=max(abs(total-check['gain_bits']),max(abs(v-w) for v,w in zip(dg,check['doc_gain_bits'])))
        max_gain_error=max(max_gain_error,err);assert err<1e-7 and abs(check['score']-(total-penalty))<1e-7
        if accepted:selected_checks.append(check)
        checked_candidates+=1
    selected=min(selected_checks,key=lambda r:(-r['score'],pkey(r['condition'])))['condition'] if selected_checks else None
    assert selected==models[name]['condition']
    xa=encode(a,kind,codec,perm);ta=counter_tables(a,predicate(xa,selected))
    for raw,tab in zip(models[name]['hist'],ta):assert dict(raw)==tab[0]
    tables[name]=ta;allxs[name]=encode(b,kind,codec,perm);checked_tests+=tests
    blob=(H/(name+'_PREDICATE.bin')).read_bytes();magic,bw,count=struct.unpack('<4sHH',blob[:8]);clauses=selected['clauses'] if selected else []
    assert (magic,bw,count)==(b'B121',width,len(clauses)) and len(blob)==8+32*len(clauses)
    for i,r in enumerate(clauses):
        assert int.from_bytes(blob[8+32*i:24+32*i],'little')==r['mask']
        assert int.from_bytes(blob[24+32*i:40+32*i],'little')==r['value']
        assert 0<r['mask']<2**width and r['value']&~r['mask']==0 and r['mask'].bit_count()<=4

# Reconstruct strong refs from Unicode counts rather than trust stored baseline scores.
shared=counter_tables(a,np.zeros(len(a),dtype=np.int64));support=Counter(r[4][2] for r in a if ref.active(r[4]))
gate=load(ROOT/'_glim_prefix_use_b115_20261006'/'MODEL.json')['final_gate']['support']
old_models=load(OLD/'MODEL.json');old_jamo=old_models['ERROR_JAMO'];xj=encode(b,'JAMO',codec,perm)
old_mask=old_jamo['condition'];old_branch=np.array([int(x&old_mask['mask']==old_mask['value']) for x in xj])
old_a=encode(a,'JAMO',codec,perm);oj_a=np.array([int(x&old_mask['mask']==old_mask['value']) for x in old_a])
old_tab=counter_tables(a,oj_a)
fixed=[];sup=[]
for r,base in zip(b,bb):
    rr=base[0];ss=rr;fx=rr;n=0
    if ref.active(r[4]):
        n=support[r[4][2]]
        if ref.han(r[2]):
            ctx=codec['jong_values'][(r[4][1]-0xac00)%28]
            _,cond=ref.conditional(old_tables['TRUE'].get(ctx),r[2],tuple(base));ss=base[1]*math.prod(cond);fx=(rr+ss)/2
    bucket=0 if n==0 else 1 if n<4 else 2 if n<16 else 3
    fixed.append(fx);sup.append((1-gate[bucket])*rr+gate[bucket]*ss)
pred=[bb[:,0],fixed,sup,joint(b,np.zeros(len(b),dtype=np.int64),shared,bb),joint(b,old_branch,old_tab,bb)]
for name in NAMES[5:]:pred.append(joint(b,predicate(allxs[name],models[name]['condition']),tables[name],bb))
pred=np.column_stack(pred)
with np.load(H/'PREDICTIONS.npz') as z:stored=z['probability'];meta=z['rows']
assert np.array_equal(meta,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
logerr=float(np.max(np.abs(np.log(pred)-np.log(stored))));assert logerr<1e-10
with np.load(H/'DENSE_CHECKS.npz') as z:dense=z['probability'];dbase=z['base'];dmeta=z['rows']
denseerr=masserr=0.
snaps=[r for r in b if len(r[3])==2 and ref.han(r[2])][:2]
for si,r in enumerate(snaps):
    grid=[(r[0],r[1],y,r[3],r[4],r[5]) for y in range(0xac00,0xd7a4)]
    gb=np.array([ref.prior(full,row[4],row[2]) for row in grid])
    assert max(abs(gb-dbase[si]).flat)<1e-12 and list(dmeta[si])==[r[0],r[1],*r[3]]
    for mi,name in enumerate(NAMES[5:]):
        kind=models[name]['kind'];xs=encode(grid,kind,codec,perm);branch=predicate(xs,models[name]['condition'])
        pp=joint(grid,branch,tables[name],gb)
        denseerr=max(denseerr,float(np.max(np.abs(pp-dense[si,mi]))))
        masserr=max(masserr,abs(float(pp.sum())-gb[0,1]));assert np.all(pp>0)
assert denseerr<1e-12 and masserr<1e-10
fix=load(H/'FIXTURE.json');xx=list(range(32))*4;yy=np.array([[x&1]*4 for x in xx],dtype=np.int8)
ps,_,tests,_=replay(xx,yy,5)
assert ps==fix['positive_candidates'] and tests==fix['single_bit_literal_tests']
assert any(np.array_equal(predicate(xx,p),yy[:,0]) for p in ps)
none,_,tests,_=replay([0]*128,np.array([[i%2]*4 for i in range(128)],dtype=np.int8),5)
assert not none and tests==fix['conflict_literal_tests']
loss=-np.log2(pred);docbits=np.array([loss[meta[:,0]==d].sum(axis=0) for d in B]);bpc=loss.sum(axis=0)/len(b)
rng=np.random.default_rng(12102);draw=rng.integers(0,len(B),(2000,len(B)));sample=docbits[draw].sum(axis=1)
ci=np.quantile((sample[:,REFS]-sample[:,5,None]).min(axis=1),[.025,.975]);passed=bool(all(bpc[i]-bpc[5]>=.002 for i in REFS) and ci[0]>0)
result=load(H/'RESULT.json');assert result['models']==NAMES and result['references']==REFS and result['doc_ids']==B
assert result['quality_gate']==passed and result['status']==('LIMITED_DEVELOPMENT_GAIN' if passed else 'NO_GAIN_IN_COVER_CONDITION_SCOPE')
assert np.max(np.abs(bpc-result['bpc']))<1e-10 and np.max(np.abs(ci-result['strongest_doc_ci']))<1e-7
assert np.max(np.abs(loss.sum(axis=0)-result['bits']))<1e-7 and np.max(np.abs(docbits-result['doc_bits']))<1e-7
assert result['condition_selected']=={name:m['condition'] for name,m in models.items()}
assert result['new_parent_fits']==0 and result['propose_symbols']==len(g) and result['confirm_symbols']==len(c) and result['fit_symbols']==len(a)
verify();assert sha(H/'MODEL.json')==load(H/'MODEL_FREEZE.json')['model_sha256']
out={'status':'PASS','scope':'Inherited Unicode R reconstruction, new Boolean-array cover replay and Counter joint probabilities; exposed development only',
    'single_literal_tests_replayed':checked_tests,'candidate_confirmations_checked':checked_candidates,
    'max_confirmation_gain_error_bits':max_gain_error,'development_probabilities_checked':int(pred.size),
    'max_logprob_error':logerr,'dense_Han_values_checked':int(dense.size),'dense_probability_error':denseerr,
    'Han_mass_error':masserr,'literal_learner_core_imported':False,'fixtures_verified':True,
    'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
