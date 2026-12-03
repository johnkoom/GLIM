"""Independent Unicode/Counter and direct other-document probability audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,math,struct,time
from collections import Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;M=11172
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256'],r['path']
start=time.perf_counter();assert not (H/'AUDIT.json').exists()
sp=importlib.util.spec_from_file_location('b125_unicode_parent_reference',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b125_encoder_reference',ROOT/'glim_encoder.py');enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
OLD=ROOT/'_glim_witness_conditions_b119_20261007';P=ROOT/'_glim_conditional_fields_b114_20261006'
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88];A=PROP+CONF;B=[2,11,22,26,30,34,47,51,55,78,82,86,90];KINDS=['TRUE','SHUFFLE','JAMO']
codec=load(OLD/'CODEC.json');perm=load(OLD/'PERMUTATION.json')
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(M)]==codec['native58']
keys=[codec['native58'][t]&((1<<23)-1) for t in range(28)]
assert all(codec['native58'][n]&((1<<23)-1)==keys[n%28] for n in range(M))
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
def rows(ids):
    out=[]
    for d in sorted(ids):
        two=[];s=(ref.START,ref.START,'',())
        for pos,y in enumerate(docs[d]):
            out.append((d,pos,y,tuple(two),s,not bool(s[2])))
            if ref.han(y):two=(two+[y])[-2:]
            s=ref.advance(s,y)
    return out
def source(records,kind):
    out=[]
    for r in records:
        if len(r[3])<2:out.append(-1);continue
        n=r[3][-1]-0xac00
        out.append((perm[n] if kind=='SHUFFLE' else n)%28)
    return np.array(out,dtype=int)
def dataset(records,kind,base=None):
    idx=np.array([i for i,r in enumerate(records) if len(r[3])==2 and ref.han(r[2])],dtype=np.int64);y=np.array([records[i][2]-0xac00 for i in idx],dtype=np.int64)
    ds=sorted({r[0] for r in records});d={'idx':idx,'y':y,'c':y//588,'v':y//28%21,'t':y%28,'src':source(records,kind)[idx],
        'doc':np.array([ds.index(records[i][0]) for i in idx],dtype=np.int64),'docs':ds}
    if base is not None:d['base']=base[idx]
    return d
def memberships(m):return [i for i in range(28) if (m>>i)&1]
def partitions(groups):
    out=np.ones(28,dtype=int)*len(groups)
    for i,m in enumerate(groups):out[memberships(m)]=i
    assert all(not(a&b) for i,a in enumerate(groups) for b in groups[i+1:])
    return out
def doc_table(d):
    lab=(d['doc']*28+d['src'])*M+d['y'];ks,n=np.unique(lab,return_counts=True);out=np.zeros(len(d['docs'])*28*M,dtype=np.int64);out[ks]=n
    return out.reshape(len(d['docs']),28,M)
def other_document_q(d,tab,idx):
    f=len(d['docs']);others=np.stack([np.sum(tab[[j for j in range(f) if j!=i]],axis=0) for i in range(f)])
    c=others.reshape(f,19,21,28).sum(axis=(2,3));v=others.reshape(f,19,21,28).sum(axis=3);n=others.sum(axis=1)
    dd,cc,vv,tt=(d[k][idx] for k in ('doc','c','v','t'));r,h,rc,rcv=d['base'][idx].T
    aa=c[dd,cc];bb=v[dd,cc,vv];zz=others[dd,d['y'][idx]]
    lc=np.log(aa+64*rc/h)-np.log(n[dd]+64)
    lv=np.log(bb+64*rcv/rc)-np.log(aa+64)
    lt=np.log(zz+64*r/rcv)-np.log(bb+64)
    return (r+h*np.exp(lc+lv+lt))/2
def replay(d):
    tab=doc_table(d);seen=sorted(set(map(int,d['src'])));blocks={1<<s:tab[:,s,:].copy() for s in seen};del tab
    ix={1<<s:np.flatnonzero(d['src']==s) for s in seen};logs=np.empty(len(d['y']))
    for k in blocks:logs[ix[k]]=np.log2(other_document_q(d,blocks[k],ix[k]))
    states=[{'groups':sorted(blocks),'doc_excluded_score':float(logs.sum())}];evaluations=[];merges=[];cache={};cachechecks=0
    def calc(a,b,record=True):
        ids=np.concatenate([ix[a],ix[b]]);gain=float((np.log2(other_document_q(d,blocks[a]+blocks[b],ids))-logs[ids]).sum())
        if record:
            cache[(a,b)]=gain;evaluations.append({'left':a,'right':b,'gain_bits':gain,'created_at_merge':len(merges),'events':len(ids)})
        return gain
    ks=sorted(blocks)
    for i,a in enumerate(ks):
        for b in ks[i+1:]:calc(a,b)
    while cache:
        a,b=min(cache,key=lambda k:(-round(cache[k],7),k));gain=cache[a,b]
        if round(gain,7)<=0:break
        m=a|b;ids=np.concatenate([ix[a],ix[b]]);table=blocks[a]+blocks[b];untouched=logs.copy()
        logs[ids]=np.log2(other_document_q(d,table,ids));use=np.ones(len(logs),dtype=bool);use[ids]=False;assert np.array_equal(logs[use],untouched[use])
        del blocks[a],blocks[b],ix[a],ix[b];blocks[m]=table;ix[m]=ids
        cache={k:v for k,v in cache.items() if a not in k and b not in k}
        if cache:
            pair=min(cache);assert abs(calc(*pair,False)-cache[pair])<1e-7;cachechecks+=1
        merges.append({'left':a,'right':b,'merged':m,'gain_bits':gain});states.append({'groups':sorted(blocks),'doc_excluded_score':float(logs.sum())})
        for k in sorted(blocks):
            if k!=m:calc(*sorted((k,m)))
    return states,evaluations,merges,seen,(max(cache.values()) if cache else None),cachechecks
def counter_tables(records,kind,groups):
    m=partitions(groups);src=source(records,kind);out=[Counter() for _ in range(len(groups)+1)]
    for r,s in zip(records,src):
        if len(r[3])==2 and ref.han(r[2]):out[m[s]][r[2]]+=1
    out[-1]=Counter(r[2] for r in records if len(r[3])==2 and ref.han(r[2]))
    return out
def counter_q(records,kind,groups,counters,base):
    stats=[ref.stats(h) for h in counters];m=partitions(groups);src=source(records,kind);out=[]
    for r,s,bb in zip(records,src,base):
        q=bb[0]
        if len(r[3])==2 and ref.han(r[2]):
            k=m[s];k=k if stats[k][1] else len(groups);_,conds=ref.conditional(stats[k],r[2],tuple(bb));q=(q+bb[1]*math.prod(conds))/2
        out.append(q)
    return np.array(out)
def desc(groups):
    if not groups:return 0
    k=len(groups)+int(sum(groups)!=(1<<28)-1)
    from functools import lru_cache
    @lru_cache(None)
    def stirling(n,j):
        if not n:return int(not j)
        if not j:return 0
        return j*stirling(n-1,j)+stirling(n-1,j-1)
    return 5+(stirling(28,k)-1).bit_length()
g=rows(PROP);c=rows(CONF);a=rows(A);b=rows(B)
_,pr,_,_=ref.reconstruct(docs,PROP,codec,load(P/'PERMUTATION.json'));_,full,_,_=ref.reconstruct(docs,A,codec,load(P/'PERMUTATION.json'))
gb=np.array([ref.prior(pr,r[4],r[2]) for r in g]);cb=np.array([ref.prior(pr,r[4],r[2]) for r in c]);bb=np.array([ref.prior(full,r[4],r[2]) for r in b])
births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json');maxerr=0.;pairchecks=0;CONFchecks=0;cachechecks=0
for kind in KINDS:
    gd=dataset(g,kind,gb);states,evaluations,merges,seen,remaining,cc=replay(gd);stored=births[kind]
    assert [x['groups'] for x in states]==[x['groups'] for x in stored['states']] and seen==stored['seen_sources']
    assert len(evaluations)==len(stored['pair_evaluations'])<=729 and len(merges)==len(stored['merges'])<=27
    for expected,actual in zip(evaluations,stored['pair_evaluations']):
        assert all(expected[k]==actual[k] for k in ('left','right','created_at_merge','events'))
        err=abs(expected['gain_bits']-actual['gain_bits']);maxerr=max(maxerr,err);assert err<1e-7
    for expected,actual in zip(merges,stored['merges']):
        assert all(expected[k]==actual[k] for k in ('left','right','merged'));assert abs(expected['gain_bits']-actual['gain_bits'])<1e-7
    for expected,actual in zip(states,stored['states']):assert abs(expected['doc_excluded_score']-actual['doc_excluded_score'])<1e-7
    assert (remaining is None)==(stored['remaining_best_gain_bits'] is None)
    if remaining is not None:assert abs(remaining-stored['remaining_best_gain_bits'])<1e-7
    pairchecks+=len(evaluations);cachechecks+=cc
    bank=[[]]+[s['groups'] for s in states];unique=[]
    for p in bank:
        if p not in unique:unique.append(p)
    assert [r['groups'] for r in checks[kind]]==unique
    q0=counter_q(c,kind,[],counter_tables(g,kind,[]),cb);good=[]
    for groups,check in zip(unique,checks[kind]):
        gains=np.log2(counter_q(c,kind,groups,counter_tables(g,kind,groups),cb)/q0);mapping=partitions(groups)
        cs=source(c,kind);gs=source(g,kind)
        sg=[sum(len(r[3])==2 and ref.han(r[2]) and mapping[s]==i for r,s in zip(g,gs)) for i in range(len(groups))]
        sc=[sum(len(r[3])==2 and ref.han(r[2]) and mapping[s]==i for r,s in zip(c,cs)) for i in range(len(groups))]
        db=[float(gains[[r[0]==d for r in c]].sum()) for d in sorted(CONF)]
        penalty=desc(groups)+math.log2(len(unique)+1);total=float(gains.sum());accepted=bool(groups and min(sg+sc)>=16 and total>penalty and sum(x>0 for x in db)>=4)
        assert sg==check['support_propose'] and sc==check['support_confirm'] and accepted==check['accepted']
        assert desc(groups)==check['description_bits'] and abs(penalty-check['penalty_bits'])<1e-12
        assert abs(total-check['gain_bits'])<1e-7 and max(abs(x-y) for x,y in zip(db,check['doc_gain_bits']))<1e-7
        if accepted:good.append({'groups':groups,'score':total-penalty})
        CONFchecks+=1
    selected=min(good,key=lambda r:(-round(r['score'],7),r['groups']))['groups'] if good else []
    assert selected==models['MERGE_'+kind]['groups']
    changed=[(r[0],r[1],46,r[3],r[4],r[5]) for r in b[:128]];assert np.array_equal(source(changed,kind),source(b[:128],kind))
names=load(H/'RESULT.json')['models'];pred=[]
with np.load(ROOT/'_glim_doc_excluded_growth_b124_20261007'/'PREDICTIONS.npz') as z:previous=z['probability'];oldmeta=z['rows']
pred=[previous[:,i] for i in [0,1,2,3,4,6]];tables={};shardvalues=0
for name in names[6:]:
    model=models[name];kind=model['kind'];groups=model['groups'];ct=counter_tables(a,kind,groups);tables[name]=ct
    for stored,actual in zip(model['hist'],ct):assert dict(stored)==actual;shardvalues+=len(actual)
    first=[r for r in a if r[0] in sorted(A)[:6]];second=[r for r in a if r[0] in sorted(A)[6:]]
    for l,r,total in zip(counter_tables(first,kind,groups),counter_tables(second,kind,groups),ct):assert l+r==total
    blob=(H/(name+'_ADDRESS.bin')).read_bytes();magic,n,k=struct.unpack('<4sHH',blob[:8]);assert (magic,n,k)==(b'B125',28,len(groups)) and len(blob)==260+4*k
    outkeys=keys if kind!='JAMO' else list(range(28));mapping=partitions(groups)
    for i,code in enumerate(outkeys):assert struct.unpack('<QB',blob[8+9*i:17+9*i])==(code,int(mapping[i]))
    assert [struct.unpack('<I',blob[260+4*i:264+4*i])[0] for i in range(k)]==groups
    pred.append(counter_q(b,kind,groups,ct,bb))
pred=np.column_stack(pred)
with np.load(H/'PREDICTIONS.npz') as z:actual=z['probability'];meta=z['rows']
assert np.array_equal(meta,oldmeta) and np.array_equal(meta,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
logerr=float(np.max(np.abs(np.log(actual)-np.log(pred))));assert logerr<1e-10 and np.array_equal(actual[:,7],actual[:,11])
with np.load(H/'DENSE_CHECKS.npz') as z:stored_dense=z['probability'];stored_base=z['base'];snap=z['rows']
masserr=0.;denseerr=0.
for si,row in enumerate([r for r in b if len(r[3])==2 and ref.han(r[2])][:2]):
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)];base=np.array([ref.prior(full,r[4],r[2]) for r in grid])
    assert np.max(np.abs(base-stored_base[si]))<1e-12 and list(snap[si])==[row[0],row[1],*row[3]]
    for mi,name in enumerate(names[6:]):
        m=models[name];q=counter_q(grid,m['kind'],m['groups'],tables[name],base);assert np.all(q>0)
        denseerr=max(denseerr,float(np.max(np.abs(q-stored_dense[si,mi]))));masserr=max(masserr,abs(float(q.sum())-float(base[0,1])))
assert denseerr<1e-12 and masserr<1e-12
fixture=load(H/'FIXTURE.json')
empty=[(0,0,46,(0xac00,0xac00),None,False),(1,0,46,(0xac00,0xac00),None,False)]
empty_states,empty_evals,_,_,_,_=replay(dataset(empty,'TRUE',np.tile([.01,.9,.9/19,.9/399],(2,1))))
assert empty_states==[{'groups':[],'doc_excluded_score':0.}] and not empty_evals and fixture['empty']['groups']==[]
for kind in ('stable','null'):
    records=[];sourcevalues=[]
    for d in range(6):
        for s in range(4):
            for i in range(64):
                y=0xac00 if (s<2 if kind=='stable' else i%2==0) else 0xb098
                records.append((d,len(records),y,(0xac00,0xac00),None,False));sourcevalues.append(s)
    d=dataset(records,'TRUE',np.tile([.9/M,.9,.9/19,.9/399],(len(records),1)));d['src']=np.array(sourcevalues)
    states,evaluations,merges,_,_,_=replay(d);assert states[-1]['groups']==fixture[kind]['groups']==([3,12] if kind=='stable' else [15])
    assert len(evaluations)==fixture[kind]['pair_evaluations']
r=load(H/'RESULT.json');loss=-np.log2(pred);did=np.array([row[0] for row in b]);db=np.array([loss[did==d].sum(axis=0) for d in B]);bpc=loss.sum(axis=0)/len(b)
assert np.max(np.abs(bpc-r['bpc']))<1e-10 and np.max(np.abs(db-np.array(r['doc_bits'])))<1e-7
refs=[i for i in range(12) if i not in (7,11)];assert r['references']==refs and r['equivalent_JAMO_reference_excluded']==11
draw=np.random.default_rng(12501).integers(0,len(B),(2000,len(B)));sample=db[draw].sum(axis=1);ci=np.quantile((sample[:,refs]-sample[:,7,None]).min(axis=1),[.025,.975])
gate=bool(all(bpc[i]-bpc[7]>=.002 for i in refs) and ci[0]>0);assert gate==r['quality_gate'] and np.max(np.abs(ci-r['strongest_doc_ci']))<1e-7
assert r['status']==('LIMITED_DEVELOPMENT_GROUP_GAIN' if gate else 'NO_GAIN_IN_GROUP_MERGE_SCOPE')
assert sha(H/'MODEL.json')==load(H/'MODEL_FREEZE.json')['sha256'] and not load(H/'MODEL_FREEZE.json')['B_scored']
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
out={'status':'PASS','scope':'Independent merge replay, direct other-document count sums, CONF and new Counter model probabilities; inherited strong refs audited in B124',
    'pair_evaluations_checked':pairchecks,'unaffected_cache_gain_checks':cachechecks,'CONF_path_candidates_checked':CONFchecks,'max_merge_gain_error_bits':maxerr,
    'new_development_probabilities_checked':int(pred[:,6:].size),'new_dense_Han_values_checked':int(stored_dense.size),
    'max_logprob_error':logerr,'dense_probability_error':denseerr,'Han_mass_error':masserr,
    'sparse_Counter_values_and_shard_sum_checked':shardvalues,'encoder_codes_checked':M,'target_blind_source_checked':True,
    'TRUE_JAMO_equivalence_checked':True,'synthetic_stable_and_null_checked':True,'new_learner_core_imported':False,
    'independent_final_test':False,'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
