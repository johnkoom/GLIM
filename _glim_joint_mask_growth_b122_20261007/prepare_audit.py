"""Source assembly only; no corpus access or execution of the learner."""
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
old=(ROOT/'_glim_cover_learning_b121_20261007'/'audit.py').read_text(encoding='utf-8')
prefix=old[:old.index('def replay(')]
prefix=prefix.replace("b121_unicode_reference","b122_unicode_reference").replace("b121_encoder_reference","b122_encoder_reference")
prefix=prefix.replace("NAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO','COVER_TRUE','COVER_LABEL_SHUFFLE','COVER_SHUFFLE','COVER_JAMO','COVER_TOKEN'];REFS=[0,1,2,3,4,6,7,8,9]",
    "KINDS=['TRUE','SHUFFLE','JAMO','TOKEN']\nNAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO']+[mode+'_'+kind for kind in KINDS for mode in ('ROOT','GROW')]\nPRIMARY=6;REFS=[i for i in range(13) if i!=PRIMARY]")
counter=old[old.index('def counter_tables('):old.index('verify();start=')]
tail=old[old.index('# Reconstruct strong refs'):]
tail=tail[:tail.index("fix=load(H/'FIXTURE.json')")]+tail[tail.index('loss=-np.log2(pred);'):]
tail=tail.replace('12102','12202').replace("sample[:,5,None]","sample[:,PRIMARY,None]").replace('bpc[5]','bpc[PRIMARY]')
tail=tail.replace('NO_GAIN_IN_COVER_CONDITION_SCOPE','NO_GAIN_IN_JOINT_GROWTH_SCOPE')
tail=tail.replace("'single_literal_tests_replayed':checked_tests","'proposal_attempts_replayed':checked_tests")
tail=tail.replace("'fixtures_verified':True","'known_JAMO_root_complement_checked':True")
tail=tail.replace('new Boolean-array cover replay and Counter joint probabilities','new Boolean-array joint-loss growth replay and Counter deployed probabilities')
body=r'''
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
'''
text=prefix+counter+body+tail
text=text.replace("'max_confirmation_gain_error_bits':max_gain_error,","'max_confirmation_gain_error_bits':max_gain_error,'max_proposal_gain_error_bits':max_train_error,")
assert not (H/'audit.py').exists();(H/'audit.py').write_text(text,encoding='utf-8')
assert not (H/'watch.py').exists();(H/'watch.py').write_bytes((ROOT/'_glim_cover_learning_b121_20261007'/'watch.py').read_bytes())
print('Source assembly complete; no experiment executed.')
