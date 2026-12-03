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
spec=importlib.util.spec_from_file_location('b124_unicode_reference',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b124_encoder_reference',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88];A=PROP+CONF;B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
WIDTH={'TRUE':58,'SHUFFLE':58,'JAMO':15,'TOKEN':14}
M=11172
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


def cached_data(records,base):
    idx=np.array([i for i,r in enumerate(records) if len(r[3])==2 and ref.han(r[2])]);y=np.array([records[i][2]-0xac00 for i in idx])
    docs=sorted({r[0] for r in records});document=np.array([docs.index(records[i][0]) for i in idx])
    return {'idx':idx,'y':y,'c':y//588,'v':y//28%21,'t':y%28,'doc':document,'docs':docs,'base':base[idx]}

def unique_tables(d,branch,folds=False):
    size=(len(d['docs']) if folds else 1)*2*M
    labels=((d['doc']*2+branch) if folds else branch)*M+d['y']
    keys,n=np.unique(labels,return_counts=True);flat=np.zeros(size,dtype=np.int64);flat[keys]=n
    return flat.reshape((len(d['docs']),2,19,21,28) if folds else (2,19,21,28))

def fast_joint(d,branch,tab):
    n=tab.sum(axis=(1,2,3));nc=tab.sum(axis=(2,3));nv=tab.sum(axis=3);c,v,t=d['c'],d['v'],d['t'];r,h,rc,rcv=d['base'].T
    logc=np.log(nc[branch,c]+64*rc/h)-np.log(n[branch]+64)
    logv=np.log(nv[branch,c,v]+64*rcv/rc)-np.log(nc[branch,c]+64)
    logt=np.log(tab[branch,c,v,t]+64*r/rcv)-np.log(nv[branch,c,v]+64)
    return (r+h*np.exp(logc+logv+logt))/2

def independent_credit(d,branch):
    local=unique_tables(d,branch,True);total=local.sum(axis=0);full=fast_joint(d,branch,total)
    n=total.sum(axis=(1,2,3));ln=local.sum(axis=(2,3,4));nc=total.sum(axis=(2,3));lc=local.sum(axis=(3,4))
    nv=total.sum(axis=3);lv=local.sum(axis=4);c,v,t,doc=d['c'],d['v'],d['t'],d['doc'];r,h,rc,rcv=d['base'].T
    a=nc[branch,c]-lc[doc,branch,c];b=nv[branch,c,v]-lv[doc,branch,c,v];g=total[branch,c,v,t]-local[doc,branch,c,v,t]
    nn=n[branch]-ln[doc,branch];assert np.all((a>=0)&(b>=0)&(g>=0)&(nn>=0))
    logc=np.log(a+64*rc/h)-np.log(nn+64);logv=np.log(b+64*rcv/rc)-np.log(a+64);logt=np.log(g+64*r/rcv)-np.log(b+64)
    q=(r+h*np.exp(logc+logv+logt))/2
    return float(np.log2(q).sum()),float(np.log2(full).sum()),q

def replay(d,feat,width):
    root_loo,root_self,_=independent_credit(d,np.zeros(len(d['y']),dtype=np.int64));cache={};trace=[];tests=0
    def offer(mask,value,origin):
        nonlocal tests
        tests+=1;condition=p(mask,value);b=read_array(feat,condition);support=[int(np.sum(b==v)) for v in (0,1)];k=(mask,value)
        if min(support)<16:
            trace.append({'mask':mask,'value':value,'origin':origin,'support':support,'scored':False});return
        if k in cache:
            trace.append({'mask':mask,'value':value,'origin':origin,'duplicate':True});return
        loo,full,_=independent_credit(d,b)
        row={'mask':mask,'value':value,'origin':origin,'support':support,'scored':True,
            'doc_excluded_gain_bits':loo-root_loo,'in_sample_gain_bits':full-root_self}
        cache[k]=row;trace.append(row)
    for bit in range(width):offer(1<<bit,1<<bit,'ROOT')
    roots=[p(*k) for k in sorted(cache)];order=sorted(cache,key=lambda k:(-round(cache[k]['doc_excluded_gain_bits'],7),k))
    self_order=sorted(cache,key=lambda k:(-round(cache[k]['in_sample_gain_bits'],7),k));beam=[];seen=set()
    for k in order:
        b=read_array(feat,p(*k)).astype(np.bool_);part=min(b.tobytes(),(~b).tobytes())
        if part in seen:continue
        seen.add(part);beam.append(k)
        if len(beam)==2:break
    ranks=[{'mask':k[0],'value':k[1],'doc_excluded_rank':order.index(k)+1,'in_sample_rank':self_order.index(k)+1,
        'doc_excluded_gain_bits':cache[k]['doc_excluded_gain_bits'],'in_sample_gain_bits':cache[k]['in_sample_gain_bits']} for k in sorted(cache)]
    for mask,_ in beam:
        for root_value in (0,1):
            for bit in range(width):
                if mask>>bit&1:continue
                for val in (0,1):offer(mask|2**bit,(mask if root_value else 0)|val*2**bit,'BOTH_SIDE_EXTENSION')
    return roots,[p(*k) for k in sorted(cache)],trace,beam,ranks,tests,root_loo,root_self

verify();start=time.perf_counter();assert not (H/'AUDIT.json').exists()
codec=load(OLD/'CODEC.json');perm=load(OLD/'PERMUTATION.json')
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(M)]==codec['native58']
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
g=rows(docs,PROP);c=rows(docs,CONF);a=rows(docs,A);b=rows(docs,B)
_,prop,_,_=ref.reconstruct(docs,PROP,codec,load(P/'PERMUTATION.json'));_,full,_,old_tables=ref.reconstruct(docs,A,codec,load(P/'PERMUTATION.json'))
gb=np.array([ref.prior(prop,r[4],r[2]) for r in g]);cb=np.array([ref.prior(prop,r[4],r[2]) for r in c]);bb=np.array([ref.prior(full,r[4],r[2]) for r in b])
gd=cached_data(g,gb);cd=cached_data(c,cb)
q0=fast_joint(cd,np.zeros(len(cd['y']),dtype=np.int64),unique_tables(gd,np.zeros(len(gd['y']),dtype=np.int64)))
births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json')
allxs={};tables={};checked_candidates=checked_tests=0;max_gain_error=max_train_error=0.;direct_other_doc_values=0
for kind in KINDS:
    width=2*WIDTH[kind];xg=encode(g,kind,codec,perm);xc=encode(c,kind,codec,perm)
    fg=features([xg[i] for i in gd['idx']],width);fc=features([xc[i] for i in cd['idx']],width)
    roots,grown,newtrace,beam,ranks,tests,root_loo,root_self=replay(gd,fg,width);stored=births[kind]
    assert tests==stored['attempts']<=width+8*(width-1) and len(newtrace)==len(stored['trace'])
    assert len(roots)==stored['root_candidates'] and len(grown)==stored['grow_candidates']==stored['scored_conditions']
    assert stored['beam']==[{'mask':k[0],'value':k[1]} for k in beam] and stored['R_doc_excluded']==stored['full_OOF']==False
    assert abs(root_loo-stored['root_doc_excluded_score'])<1e-7 and abs(root_self-stored['root_in_sample_score'])<1e-7
    assert stored['joint_score_calls_each_objective']==len(grown)+1 and stored['joint_event_terms_both_objectives']==2*len(gd['y'])*(len(grown)+1)
    for actual,expected in zip(newtrace,stored['trace']):
        aa=dict(actual);ee=dict(expected)
        for field in ('doc_excluded_gain_bits','in_sample_gain_bits'):
            if field in aa:
                err=abs(aa.pop(field)-ee.pop(field));max_train_error=max(max_train_error,err);assert err<1e-7
        assert aa==ee
    for rr,ss in zip(ranks,stored['root_ranks']):
        assert all(rr[k]==ss[k] for k in ('mask','value','doc_excluded_rank','in_sample_rank'))
    assert len(ranks)==len(stored['root_ranks'])
    # Counter validation directly rebuilds other-document counts, without count subtraction.
    for condition in [None]+[p(*k) for k in beam]:
        branch=read_array(fg,condition);_,_,qq=independent_credit(gd,branch)
        for di,docid in enumerate(PROP):
            other=[Counter(),Counter()]
            for i in range(len(gd['y'])):
                if gd['doc'][i]!=di:other[int(branch[i])][int(gd['y'][i])+0xac00]+=1
            stats=[ref.stats(v) for v in other]
            for i in np.flatnonzero(gd['doc']==di)[:16]:
                _,cond=ref.conditional(stats[int(branch[i])],int(gd['y'][i])+0xac00,tuple(gd['base'][i]))
                value=(gd['base'][i,0]+gd['base'][i,1]*math.prod(cond))/2
                assert abs(value-qq[i])<1e-12;direct_other_doc_values+=1
    checked_tests+=tests
    cache={}
    for condition in grown:
        bg=read_array(fg,condition);bc=read_array(fc,condition);tab=unique_tables(gd,bg);q=fast_joint(cd,bc,tab);gain=np.log2(q/q0)
        sg=tab.sum(axis=(1,2,3)).tolist();sc=[int(np.sum(bc==v)) for v in (0,1)]
        dg=[float(gain[cd['doc']==i].sum()) for i in range(len(CONF))]
        cache[pkey(condition)]=(sg,sc,float(gain.sum()),dg)
    for mode,candidates in [('ROOT',roots),('GROW',grown)]:
        name=mode+'_'+kind;assert [row['condition'] for row in checks[name]]==candidates;good=[]
        for condition,check in zip(candidates,checks[name]):
            sg,sc,total,dg=cache[pkey(condition)];literal=condition['clauses'][0]['mask'].bit_count();desc=5+literal*(math.ceil(math.log2(width))+1)
            penalty=desc+math.log2(len(candidates)+1);accepted=min(sg+sc)>=16 and total>penalty and sum(v>0 for v in dg)>=4
            assert sg==check['support_propose'] and sc==check['support_confirm'] and desc==check['description_bits'] and accepted==check['accepted']
            err=max(abs(total-check['gain_bits']),max(abs(v-w) for v,w in zip(dg,check['doc_gain_bits'])));max_gain_error=max(max_gain_error,err)
            assert err<1e-7 and abs(check['penalty_bits']-penalty)<1e-12 and abs(check['score']-(total-penalty))<1e-7
            if accepted:good.append(check)
            checked_candidates+=1
        selected=min(good,key=lambda row:(-round(row['score'],7),pkey(row['condition'])))['condition'] if good else None
        assert selected==models[name]['condition'];xa=encode(a,kind,codec,perm);ta=counter_tables(a,predicate(xa,selected))
        for raw,tab in zip(models[name]['hist'],ta):assert dict(raw)==tab[0]
        tables[name]=ta;allxs[name]=encode(b,kind,codec,perm)
        blob=(H/(name+'_PREDICATE.bin')).read_bytes();magic,bw,count=struct.unpack('<4sHH',blob[:8]);clauses=selected['clauses'] if selected else []
        assert (magic,bw,count)==(b'B124',width,len(clauses)) and len(blob)==8+32*len(clauses)
        for i,row in enumerate(clauses):
            assert int.from_bytes(blob[8+32*i:24+32*i],'little')==row['mask'] and int.from_bytes(blob[24+32*i:40+32*i],'little')==row['value']
            assert 0<row['mask']<2**width and row['value']&~row['mask']==0 and row['mask'].bit_count()<=2
    assert load(H/(kind+'_BIRTH.json'))==stored
    assert load(H/(kind+'_CONFIRMATION.json'))=={mode:checks[mode+'_'+kind] for mode in ('ROOT','GROW')}
known=next(row for row in load(OLD/'CONFIRMATION.json')['ERROR_JAMO'] if row['condition']['mask']==2 and row['condition']['value']==0)
newknown=next(row for row in checks['ROOT_JAMO'] if row['condition']==p(2,2))
assert abs(known['gain_bits']-newknown['gain_bits'])<1e-7 and known['support_propose']==newknown['support_propose'][::-1] and known['support_confirm']==newknown['support_confirm'][::-1]
fixture=load(H/'FIXTURE.json');fake=[(0,0,0xac00,(0xac00,0xac00),None,False),(1,0,0xac01,(0xac00,0xac00),None,False)]
dd=cached_data(fake,np.tile([.9/M,.9,.9/19,.9/399],(2,1)));loo,selfscore,_=independent_credit(dd,np.zeros(2,dtype=np.int64))
assert loo<selfscore and abs(loo-fixture['doc_excluded_score'])<1e-12 and abs(selfscore-fixture['in_sample_score'])<1e-12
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
rng=np.random.default_rng(12402);draw=rng.integers(0,len(B),(2000,len(B)));sample=docbits[draw].sum(axis=1)
ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]);passed=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
result=load(H/'RESULT.json');assert result['models']==NAMES and result['references']==REFS and result['doc_ids']==B
assert result['quality_gate']==passed and result['status']==('LIMITED_DEVELOPMENT_GAIN' if passed else 'NO_GAIN_IN_DOC_EXCLUDED_GROWTH_SCOPE')
assert np.max(np.abs(bpc-result['bpc']))<1e-10 and np.max(np.abs(ci-result['strongest_doc_ci']))<1e-7
assert np.max(np.abs(loss.sum(axis=0)-result['bits']))<1e-7 and np.max(np.abs(docbits-result['doc_bits']))<1e-7
assert result['condition_selected']=={name:m['condition'] for name,m in models.items()}
assert result['new_parent_fits']==0 and result['propose_symbols']==len(g) and result['confirm_symbols']==len(c) and result['fit_symbols']==len(a)
verify();assert sha(H/'MODEL.json')==load(H/'MODEL_FREEZE.json')['model_sha256']
out={'status':'PASS','scope':'Inherited Unicode R reconstruction, new Boolean-array doc-excluded two-sided growth replay and Counter deployed probabilities; exposed development only',
    'proposal_attempts_replayed':checked_tests,'candidate_confirmations_checked':checked_candidates,
    'max_confirmation_gain_error_bits':max_gain_error,'max_proposal_gain_error_bits':max_train_error,'development_probabilities_checked':int(pred.size),
    'max_logprob_error':logerr,'dense_Han_values_checked':int(dense.size),'dense_probability_error':denseerr,
    'Han_mass_error':masserr,'literal_learner_core_imported':False,'known_JAMO_root_complement_checked':True,'direct_other_document_Counter_values':direct_other_doc_values,'fixture_verified':True,
    'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
