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
spec=importlib.util.spec_from_file_location('b122_unicode_reference',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b122_encoder_reference',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88];A=PROP+CONF;B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
WIDTH={'TRUE':58,'SHUFFLE':58,'JAMO':15,'TOKEN':14}
KINDS=['TRUE','SHUFFLE','JAMO','TOKEN']
NAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO']+[mode+'_'+kind for kind in KINDS for mode in ('ROOT','GROW')]
PRIMARY=6;REFS=[i for i in range(13) if i!=PRIMARY]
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

def features(xs,width):return np.array([[bool(x>>bit&1) for x in xs] for bit in range(width)],dtype=np.bool_)

def read_array(feat,p):
    if p is None:return np.zeros(feat.shape[1],dtype=np.int64)
    clause=p['clauses'][0];out=np.ones(feat.shape[1],dtype=np.bool_)
    for bit in range(feat.shape[0]):
        if clause['mask']>>bit&1:out &= feat[bit]==bool(clause['value']>>bit&1)
    return out.astype(np.int64)

def array_tables(records,branch):
    yy=np.array([r[2]-0xac00 for r in records]);active=np.array([len(r[3])==2 and ref.han(r[2]) for r in records])
    tab=np.zeros((2,19,21,28),dtype=np.int64)
    for k in (0,1):
        glyph,count=np.unique(yy[active&(branch==k)],return_counts=True)
        tab[k].reshape(-1)[glyph]=count
    return tab

def vector_joint(records,branch,tab,base):
    yy=np.array([r[2]-0xac00 for r in records]);idx=np.array([i for i,r in enumerate(records) if len(r[3])==2 and ref.han(r[2])])
    result=base[:,0].copy();z=yy[idx];cc=z//588;vv=z//28%21;tt=z%28;k=branch[idx]
    total=tab.sum(axis=(1,2,3));cho=tab.sum(axis=(2,3));vowel=tab.sum(axis=3)
    rr,hh,rc,rcv=base[idx].T
    # Separate unique-based aggregation and log conditional products.
    logc=np.log(cho[k,cc]+64*rc/hh)-np.log(total[k]+64)
    logv=np.log(vowel[k,cc,vv]+64*rcv/rc)-np.log(cho[k,cc]+64)
    logt=np.log(tab[k,cc,vv,tt]+64*rr/rcv)-np.log(vowel[k,cc,vv]+64)
    result[idx]=(rr+hh*np.exp(logc+logv+logt))/2
    return result

def p(mask,value):return {'clauses':[{'mask':mask,'value':value}]}

def replay(g,xg,gb,width):
    feat=features(xg,width);rootq=vector_joint(g,np.zeros(len(g),dtype=np.int64),array_tables(g,np.zeros(len(g),dtype=np.int64)),gb)
    root_score=float(np.log2(rootq).sum());cache={};trace=[];tests=0
    def offer(mask,value,origin):
        nonlocal tests
        tests+=1;condition=p(mask,value);branch=read_array(feat,condition);support=[int(np.sum(branch==v)) for v in (0,1)]
        if min(support)<16:
            trace.append({'mask':mask,'value':value,'origin':origin,'support':support,'scored':False});return
        k=(mask,value)
        if k in cache:
            trace.append({'mask':mask,'value':value,'origin':origin,'duplicate':True});return
        q=vector_joint(g,branch,array_tables(g,branch),gb);gain=float(np.log2(q).sum())-root_score
        row={'mask':mask,'value':value,'origin':origin,'support':support,'scored':True,'gain_bits':gain}
        cache[k]=(branch,row);trace.append(row)
    for bit in range(width):offer(2**bit,2**bit,'ROOT')
    roots=[p(*k) for k in sorted(cache)];beam=[];seen=set()
    for k in sorted(cache,key=lambda k:(-round(cache[k][1]['gain_bits'],9),k)):
        branch=cache[k][0].astype(np.bool_);v=branch.tobytes();w=(~branch).tobytes();partition=min(v,w)
        if partition in seen:continue
        seen.add(partition);beam.append(k)
        if len(beam)==2:break
    for mask,value in beam:
        for bit in range(width):
            if mask>>bit&1:continue
            for v in (0,1):offer(mask|2**bit,value|v*2**bit,'AND_EXTENSION')
    return roots,[p(*k) for k in sorted(cache)],trace,beam,tests,root_score

verify();start=time.perf_counter();assert not (H/'AUDIT.json').exists()
codec=load(OLD/'CODEC.json');perm=load(OLD/'PERMUTATION.json')
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(11172)]==codec['native58']
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
g=rows(docs,PROP);c=rows(docs,CONF);a=rows(docs,A);b=rows(docs,B)
_,prop,_,_=ref.reconstruct(docs,PROP,codec,load(P/'PERMUTATION.json'))
_,full,_,old_tables=ref.reconstruct(docs,A,codec,load(P/'PERMUTATION.json'))
gb=np.array([ref.prior(prop,r[4],r[2]) for r in g]);cb=np.array([ref.prior(prop,r[4],r[2]) for r in c]);bb=np.array([ref.prior(full,r[4],r[2]) for r in b])
births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json')
allxs={};tables={};checked_candidates=0;checked_tests=0;max_gain_error=0.;max_train_error=0.
q0=vector_joint(c,np.zeros(len(c),dtype=np.int64),array_tables(g,np.zeros(len(g),dtype=np.int64)),cb);doc=np.array([r[0] for r in c])
ids=[i for i,r in enumerate(g) if len(r[3])==2 and ref.han(r[2])];ge=[g[i] for i in ids];gbe=gb[ids]
for kind in KINDS:
    width=2*WIDTH[kind];xg=encode(g,kind,codec,perm);xc=encode(c,kind,codec,perm);fg=features(xg,width);fc=features(xc,width)
    roots,grown,retrace,beam,tests,score=replay(ge,[xg[i] for i in ids],gbe,width);stored=births[kind]
    assert len(retrace)==len(stored['trace']) and tests==stored['attempts']<=width+4*(width-1)
    assert len(roots)==stored['root_candidates'] and len(grown)==stored['grow_candidates']==stored['scored_conditions']
    assert [{'mask':k[0],'value':k[1]} for k in beam]==stored['beam']
    assert abs(score-stored['root_score_log2'])<1e-7 and len(ge)==stored['eligible_rows']
    for new,old in zip(retrace,stored['trace']):
        nc=dict(new);oc=dict(old)
        if 'gain_bits' in nc:
            err=abs(nc.pop('gain_bits')-oc.pop('gain_bits'));max_train_error=max(max_train_error,err);assert err<1e-7
        assert nc==oc
    checked_tests+=tests
    for mode,candidates in [('ROOT',roots),('GROW',grown)]:
        name=mode+'_'+kind;assert [r['condition'] for r in checks[name]]==candidates
        good=[]
        for condition,check in zip(candidates,checks[name]):
            bg=read_array(fg,condition);bc=read_array(fc,condition);tab=array_tables(g,bg)
            q=vector_joint(c,bc,tab,cb);gain=np.log2(q/q0)
            activec=np.array([len(r[3])==2 and ref.han(r[2]) for r in c])
            sg=tab.sum(axis=(1,2,3)).tolist();sc=[int(np.sum(activec&(bc==v))) for v in (0,1)]
            dg=[float(gain[doc==d].sum()) for d in CONF];total=float(gain.sum())
            literal=sum(condition['clauses'][0]['mask']>>bit&1 for bit in range(width));desc=5+literal*(math.ceil(math.log2(width))+1)
            penalty=desc+math.log2(len(candidates)+1);accepted=min(sg+sc)>=16 and total>penalty and sum(v>0 for v in dg)>=4
            assert sg==check['support_propose'] and sc==check['support_confirm'] and desc==check['description_bits']
            assert accepted==check['accepted'] and abs(penalty-check['penalty_bits'])<1e-12
            err=max(abs(total-check['gain_bits']),max(abs(v-w) for v,w in zip(dg,check['doc_gain_bits'])))
            max_gain_error=max(max_gain_error,err);assert err<1e-7 and abs(check['score']-(total-penalty))<1e-7
            if accepted:good.append(check)
            checked_candidates+=1
        selected=min(good,key=lambda r:(-round(r['score'],9),pkey(r['condition'])))['condition'] if good else None
        assert selected==models[name]['condition']
        xa=encode(a,kind,codec,perm);ta=counter_tables(a,predicate(xa,selected))
        for raw,tab in zip(models[name]['hist'],ta):assert dict(raw)==tab[0]
        tables[name]=ta;allxs[name]=encode(b,kind,codec,perm)
        blob=(H/(name+'_PREDICATE.bin')).read_bytes();magic,bw,count=struct.unpack('<4sHH',blob[:8]);clauses=selected['clauses'] if selected else []
        assert (magic,bw,count)==(b'B122',width,len(clauses)) and len(blob)==8+32*len(clauses)
        for i,r in enumerate(clauses):
            assert int.from_bytes(blob[8+32*i:24+32*i],'little')==r['mask']
            assert int.from_bytes(blob[24+32*i:40+32*i],'little')==r['value']
            assert 0<r['mask']<2**width and r['value']&~r['mask']==0 and r['mask'].bit_count()<=2
# The known complement is guaranteed to be offered as a root, not injected after scoring.
known=load(OLD/'CONFIRMATION.json')['ERROR_JAMO']
oldknown=next(row for row in known if row['condition']['mask']==2 and row['condition']['value']==0)
newknown=next(row for row in checks['ROOT_JAMO'] if row['condition']==p(2,2))
assert abs(oldknown['gain_bits']-newknown['gain_bits'])<1e-7
assert oldknown['support_propose']==newknown['support_propose'][::-1] and oldknown['support_confirm']==newknown['support_confirm'][::-1]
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
loss=-np.log2(pred);docbits=np.array([loss[meta[:,0]==d].sum(axis=0) for d in B]);bpc=loss.sum(axis=0)/len(b)
rng=np.random.default_rng(12202);draw=rng.integers(0,len(B),(2000,len(B)));sample=docbits[draw].sum(axis=1)
ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]);passed=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
result=load(H/'RESULT.json');assert result['models']==NAMES and result['references']==REFS and result['doc_ids']==B
assert result['quality_gate']==passed and result['status']==('LIMITED_DEVELOPMENT_GAIN' if passed else 'NO_GAIN_IN_JOINT_GROWTH_SCOPE')
assert np.max(np.abs(bpc-result['bpc']))<1e-10 and np.max(np.abs(ci-result['strongest_doc_ci']))<1e-7
assert np.max(np.abs(loss.sum(axis=0)-result['bits']))<1e-7 and np.max(np.abs(docbits-result['doc_bits']))<1e-7
assert result['condition_selected']=={name:m['condition'] for name,m in models.items()}
assert result['new_parent_fits']==0 and result['propose_symbols']==len(g) and result['confirm_symbols']==len(c) and result['fit_symbols']==len(a)
verify();assert sha(H/'MODEL.json')==load(H/'MODEL_FREEZE.json')['model_sha256']
out={'status':'PASS','scope':'Inherited Unicode R reconstruction, new Boolean-array joint-loss growth replay and Counter deployed probabilities; exposed development only',
    'proposal_attempts_replayed':checked_tests,'candidate_confirmations_checked':checked_candidates,
    'max_confirmation_gain_error_bits':max_gain_error,'max_proposal_gain_error_bits':max_train_error,'development_probabilities_checked':int(pred.size),
    'max_logprob_error':logerr,'dense_Han_values_checked':int(dense.size),'dense_probability_error':denseerr,
    'Han_mass_error':masserr,'literal_learner_core_imported':False,'known_JAMO_root_complement_checked':True,
    'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
