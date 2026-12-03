"""Assemble independent reference source; no learner or corpus execution."""
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
old=(ROOT/'_glim_joint_mask_growth_b122_20261007'/'audit.py').read_text(encoding='utf-8')
prefix=old[:old.index('def replay(')]
prefix=prefix.replace('b122_unicode_reference','b124_unicode_reference').replace('b122_encoder_reference','b124_encoder_reference')
prefix=prefix.replace("KINDS=['TRUE','SHUFFLE','JAMO','TOKEN']","M=11172\nKINDS=['TRUE','SHUFFLE','JAMO','TOKEN']")
tail=old[old.index('# Reconstruct strong refs'):]
tail=tail.replace('12202','12402').replace('NO_GAIN_IN_JOINT_GROWTH_SCOPE','NO_GAIN_IN_DOC_EXCLUDED_GROWTH_SCOPE')
tail=tail.replace("'max_proposal_gain_error_bits':max_train_error,","'max_proposal_gain_error_bits':max_train_error,")
tail=tail.replace('new Boolean-array joint-loss growth replay','new Boolean-array doc-excluded two-sided growth replay')
body=r'''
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
'''
tail=tail.replace("'known_JAMO_root_complement_checked':True,","'known_JAMO_root_complement_checked':True,'direct_other_document_Counter_values':direct_other_doc_values,'fixture_verified':True,")
source=prefix+body+tail
assert not (H/'audit.py').exists();(H/'audit.py').write_text(source,encoding='utf-8')
assert not (H/'watch.py').exists();(H/'watch.py').write_bytes((ROOT/'_glim_cover_learning_b121_20261007'/'watch.py').read_bytes())
print('Independent audit source assembled; no experiment executed.')
