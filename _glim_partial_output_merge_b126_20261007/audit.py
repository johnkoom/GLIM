"""Independent per-stage grouping replay and Unicode/Counter prediction audit."""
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
sp=importlib.util.spec_from_file_location('b126_unicode_parent',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b126_encoder',ROOT/'glim_encoder.py');enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
OLD=ROOT/'_glim_witness_conditions_b119_20261007';P=ROOT/'_glim_conditional_fields_b114_20261006'
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88];A=PROP+CONF;B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
KINDS=['TRUE','SHUFFLE','JAMO'];FIELDS=['C','V','T'];SIZE={'C':19,'V':399,'T':M};FI={f:i for i,f in enumerate(FIELDS)}
codec=load(OLD/'CODEC.json');perm=load(OLD/'PERMUTATION.json')
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(M)]==codec['native58']
keys=[codec['native58'][t]&((1<<23)-1) for t in range(28)]
assert len(set(keys))==28 and all(codec['native58'][i]&((1<<23)-1)==keys[i%28] for i in range(M))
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

def memberships(m):return [i for i in range(28) if (m>>i)&1]

def partitions(groups):
    out=np.ones(28,dtype=int)*len(groups)
    for i,m in enumerate(groups):out[memberships(m)]=i
    assert all(not(a&b) for i,a in enumerate(groups) for b in groups[i+1:])
    return out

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

def dataset(records,kind,base,field=None,pool=None):
    idx=np.array([i for i,r in enumerate(records) if len(r[3])==2 and ref.han(r[2])],dtype=np.int64);y=np.array([records[i][2]-0xac00 for i in idx],dtype=np.int64)
    ds=sorted({r[0] for r in records});d={'idx':idx,'y':y,'c':y//588,'cv':y//28,'src':source(records,kind)[idx],
        'doc':np.array([ds.index(records[i][0]) for i in idx],dtype=np.int64),'docs':ds,'base':base[idx]}
    if field is not None:d.update(field=field,out=(y//588 if field=='C' else y//28 if field=='V' else y),pooled=pool)
    return d

def pooled_loo(d):
    out=np.zeros((len(d['docs']),M),dtype=np.int64)
    for doc,y in zip(d['doc'],d['y']):out[doc,y]+=1
    others=np.array([out[[j for j in range(len(out)) if j!=i]].sum(axis=0) for i in range(len(out))])
    dc=others.reshape(len(out),19,21,28).sum(axis=(2,3));dv=others.reshape(len(out),399,28).sum(axis=2)
    r,h,rc,rcv=d['base'].T;doc=d['doc'];a=dc[doc,d['c']];v=dv[doc,d['cv']];z=others[doc,d['y']];n=others.sum(axis=1)[doc]
    return np.column_stack(((a+64*rc/h)/(n+64),(v+64*rcv/rc)/(a+64),(z+64*r/rcv)/(v+64)))

def doc_table(d):
    k=SIZE[d['field']];lab=(d['doc']*28+d['src'])*k+d['out'];ks,n=np.unique(lab,return_counts=True)
    out=np.zeros(len(d['docs'])*28*k,dtype=np.int64);out[ks]=n;return out.reshape(len(d['docs']),28,k)

def other_document_q(d,tab,idx):
    f=d['field'];n=len(tab);other=np.stack([tab[[j for j in range(n) if j!=i]].sum(axis=0) for i in range(n)])
    dd=d['doc'][idx];num=other[dd,d['out'][idx]]
    if f=='C':den=other.sum(axis=1)[dd]
    else:
        prefix=d['c'][idx] if f=='V' else d['cv'][idx];den=other.reshape(n,-1,21 if f=='V' else 28).sum(axis=2)[dd,prefix]
    r,h,rc,rcv=d['base'][idx].T;prior=(rc/h,rcv/rc,r/rcv)[FI[f]];p=d['pooled'][idx].copy();p[:,FI[f]]=(num+64*prior)/(den+64)
    return (r+h*np.exp(np.log(p).sum(axis=1)))/2

def counter_tables(records,kind,groups,field):
    m=partitions(groups);src=source(records,kind);out=[Counter() for _ in range(len(groups)+1)]
    for r,s in zip(records,src):
        if len(r[3])==2 and ref.han(r[2]):
            y=r[2]-0xac00;index=y//588 if field=='C' else y//28 if field=='V' else y
            out[m[s]][index]+=1
    out[-1]=Counter()
    for r in records:
        if len(r[3])==2 and ref.han(r[2]):
            y=r[2]-0xac00;out[-1][y//588 if field=='C' else y//28 if field=='V' else y]+=1
    return out

def pooled_counter(records):return ref.stats(Counter(r[2] for r in records if len(r[3])==2 and ref.han(r[2])))

def counter_q(records,kind,field,groups,tables,pool,base):
    m=partitions(groups);src=source(records,kind);out=[]
    if field is not None:
        total=[sum(t.values()) for t in tables];prefix=[]
        for t in tables:
            p=Counter()
            for i,n in t.items():p[i//(21 if field=='V' else 28)]+=n
            prefix.append(p)
    for row,s,bb in zip(records,src,base):
        q=bb[0]
        if len(row[3])==2 and ref.han(row[2]):
            _,parts=ref.conditional(pool,row[2],tuple(bb));parts=list(parts)
            if field is not None:
                k=m[s];k=k if total[k] else len(groups);y=row[2]-0xac00;i=y//588 if field=='C' else y//28 if field=='V' else y
                den=total[k] if field=='C' else prefix[k][i//(21 if field=='V' else 28)]
                prior=(bb[2]/bb[1],bb[3]/bb[2],bb[0]/bb[3])[FI[field]];parts[FI[field]]=(tables[k][i]+64*prior)/(den+64)
            q=(q+bb[1]*math.prod(parts))/2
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
births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json');poolg=pooled_counter(g);poola=pooled_counter(a)
assert dict(load(H/'POOLED_GLYPH_COUNTS.json'))=={k-0xac00:v for k,v in poola[0].items()}
maxerr=0.;pairchecks=CONFchecks=cachechecks=0
for kind in KINDS:
    gd=dataset(g,kind,gb);pool=pooled_loo(gd);bank=[{'field':None,'groups':[]}]
    for field in FIELDS:
        d=dataset(g,kind,gb,field,pool);states,ev,merges,seen,remaining,cc=replay(d);stored=births[kind][field]
        assert [x['groups'] for x in states]==[x['groups'] for x in stored['states']] and seen==stored['seen_sources']
        assert len(ev)==len(stored['pair_evaluations'])<=729 and len(merges)==len(stored['merges'])<=27
        for e,t in zip(ev,stored['pair_evaluations']):
            assert all(e[k]==t[k] for k in ('left','right','created_at_merge','events'));err=abs(e['gain_bits']-t['gain_bits']);maxerr=max(maxerr,err);assert err<1e-7
        for e,t in zip(merges,stored['merges']):
            assert all(e[k]==t[k] for k in ('left','right','merged')) and abs(e['gain_bits']-t['gain_bits'])<1e-7
        for e,t in zip(states,stored['states']):assert abs(e['doc_excluded_score']-t['doc_excluded_score'])<1e-7
        assert (remaining is None)==(stored['remaining_best_gain_bits'] is None)
        if remaining is not None:assert abs(remaining-stored['remaining_best_gain_bits'])<1e-7
        pairchecks+=len(ev);cachechecks+=cc
        for s in states:
            candidate={'field':field,'groups':s['groups']}
            if candidate not in bank:bank.append(candidate)
    assert [(r['field'],r['groups']) for r in checks[kind]]==[(r['field'],r['groups']) for r in bank]
    q0=counter_q(c,kind,None,[],None,poolg,cb);good=[]
    for p,t in zip(bank,checks[kind]):
        field,groups=p['field'],p['groups'];gains=np.log2(counter_q(c,kind,field,groups,counter_tables(g,kind,groups,field) if field else None,poolg,cb)/q0)
        mp=partitions(groups);gs=source(g,kind);cs=source(c,kind)
        sg=[sum(len(r[3])==2 and ref.han(r[2]) and mp[s]==i for r,s in zip(g,gs)) for i in range(len(groups))]
        sc=[sum(len(r[3])==2 and ref.han(r[2]) and mp[s]==i for r,s in zip(c,cs)) for i in range(len(groups))]
        db=[float(gains[[r[0]==d for r in c]].sum()) for d in sorted(CONF)];description=2+desc(groups) if field else 0;penalty=description+math.log2(len(bank)+1);total=float(gains.sum())
        accepted=bool(field is not None and groups and min(sg+sc)>=16 and total>penalty and sum(x>0 for x in db)>=4)
        reasons=[]
        if field is None:reasons=['NONE']
        else:
            if not groups:reasons.append('NO_OBSERVED_GROUPS')
            elif min(sg)<16:reasons.append('PROP_GROUP_SUPPORT')
            if groups and min(sc)<16:reasons.append('CONF_GROUP_SUPPORT')
            if total<=penalty:reasons.append('GAIN_BELOW_PENALTY')
            if sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        assert reasons==t['rejection_reasons'] and sg==t['support_propose'] and sc==t['support_confirm'] and accepted==t['accepted']
        assert description==t['description_bits'] and abs(penalty-t['penalty_bits'])<1e-12 and abs(total-t['gain_bits'])<1e-7
        assert max(abs(x-y) for x,y in zip(db,t['doc_gain_bits']))<1e-7
        if accepted:good.append({**p,'score':total-penalty})
        CONFchecks+=1
    selected=min(good,key=lambda r:(-round(r['score'],7),FI[r['field']],r['groups'])) if good else bank[0]
    assert selected['field']==models['MERGE_'+kind]['field'] and selected['groups']==models['MERGE_'+kind]['groups']
    changed=[(r[0],r[1],46,r[3],r[4],r[5]) for r in b[:128]];assert np.array_equal(source(changed,kind),source(b[:128],kind))
names=load(H/'RESULT.json')['models']
with np.load(ROOT/'_glim_relation_group_merge_b125_20261007'/'PREDICTIONS.npz') as z:oldpred=z['probability'];oldmeta=z['rows']
pred=[oldpred[:,i] for i in range(7)];tables={};shardvalues=0
first=[r for r in a if r[0] in sorted(A)[:6]];second=[r for r in a if r[0] in sorted(A)[6:]]
for name in names[7:]:
    m=models[name];kind,field,groups=(m[k] for k in ('kind','field','groups'));ct=counter_tables(a,kind,groups,field) if field else None;tables[name]=ct
    if field:
        assert len(m['hist'])==len(ct)
        for stored,actual in zip(m['hist'],ct):assert dict(stored)==actual;shardvalues+=len(actual)
        for l,r,t in zip(counter_tables(first,kind,groups,field),counter_tables(second,kind,groups,field),ct):assert l+r==t
    else:assert m['hist']==[]
    blob=(H/(name+'_ADDRESS.bin')).read_bytes();magic,n,k,f=struct.unpack('<4sHHB',blob[:9]);assert (magic,n,k,f)==(b'B126',28,len(groups),FI[field] if field else 255) and len(blob)==261+4*k
    outkeys=keys if kind!='JAMO' else list(range(28));mp=partitions(groups)
    for i,code in enumerate(outkeys):assert struct.unpack('<QB',blob[9+9*i:18+9*i])==(code,int(mp[i]))
    assert [struct.unpack('<I',blob[261+4*i:265+4*i])[0] for i in range(k)]==groups
    pred.append(counter_q(b,kind,field,groups,ct,poola,bb))
pred=np.column_stack(pred)
with np.load(H/'PREDICTIONS.npz') as z:actual=z['probability'];meta=z['rows']
assert np.array_equal(meta,oldmeta) and np.array_equal(meta,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
logerr=float(np.max(np.abs(np.log(actual)-np.log(pred))));assert logerr<1e-10 and np.array_equal(actual[:,10],actual[:,18])
with np.load(H/'DENSE_CHECKS.npz') as z:sd=z['probability'];sb=z['base'];snap=z['rows']
masserr=denseerr=0.
for si,row in enumerate([r for r in b if len(r[3])==2 and ref.han(r[2])][:2]):
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)];base=np.array([ref.prior(full,r[4],r[2]) for r in grid])
    assert np.max(np.abs(base-sb[si]))<1e-12 and list(snap[si])==[row[0],row[1],*row[3]]
    for mi,name in enumerate(names[7:]):
        m=models[name];q=counter_q(grid,m['kind'],m['field'],m['groups'],tables[name],poola,base)
        assert np.all(q>0);denseerr=max(denseerr,float(np.max(np.abs(q-sd[si,mi]))));masserr=max(masserr,abs(float(q.sum())-float(base[0,1])))
assert denseerr<1e-12 and masserr<1e-12
fixture=load(H/'FIXTURE.json')
for mode in FIELDS+['NULL']:
    records=[];ss=[]
    for doc in range(6):
        for s in range(4):
            for i in range(128):
                alt=(i%8==0 if s<2 else i%8!=0) if mode!='NULL' else bool(i%2)
                y=0xac00+(588 if mode in ('C','NULL') else 28 if mode=='V' else 1)*alt
                records.append((doc,len(records),y,(0xac00,0xac00),None,False));ss.append(s)
    base=np.tile([.9/M,.9,.9/19,.9/399],(len(records),1));d=dataset(records,'TRUE',base);d['src']=np.array(ss);pool=pooled_loo(d)
    for field in FIELDS if mode=='NULL' else [mode]:
        fd=dict(d);fd.update(field=field,out=(d['c'] if field=='C' else d['cv'] if field=='V' else d['y']),pooled=pool)
        states,ev,merges,_,_,_=replay(fd);assert states[-1]['groups']==fixture[mode+'_'+field]['groups']==([15] if mode=='NULL' else [3,12])
        assert len(ev)==fixture[mode+'_'+field]['pair_evaluations'] and len(merges)==len(fixture[mode+'_'+field]['merges'])
empty=[(0,0,46,(0xac00,0xac00),None,False),(1,0,46,(0xac00,0xac00),None,False)]
de=dataset(empty,'TRUE',np.tile([.01,.9,.9/19,.9/399],(2,1)));de.update(field='C',out=de['c'],pooled=pooled_loo(de))
es,ev,_,_,_,_=replay(de);assert es==[{'groups':[],'doc_excluded_score':0.}] and not ev and fixture['EMPTY']['groups']==[]
r=load(H/'RESULT.json');loss=-np.log2(pred);did=np.array([row[0] for row in b]);db=np.array([loss[did==d].sum(axis=0) for d in B]);bpc=loss.sum(axis=0)/len(b)
assert np.max(np.abs(bpc-r['bpc']))<1e-10 and np.max(np.abs(db-np.array(r['doc_bits'])))<1e-7
refs=[i for i in range(19) if i not in (10,18)];assert r['references']==refs and r['equivalent_JAMO_reference_excluded']==18
draw=np.random.default_rng(12601).integers(0,len(B),(2000,len(B)));sample=db[draw].sum(axis=1);ci=np.quantile((sample[:,refs]-sample[:,10,None]).min(axis=1),[.025,.975])
gate=bool(all(bpc[i]-bpc[10]>=.002 for i in refs) and ci[0]>0);assert gate==r['quality_gate'] and np.max(np.abs(ci-r['strongest_doc_ci']))<1e-7
assert r['status']==('LIMITED_PARTIAL_OUTPUT_GROUP_GAIN' if gate else 'NO_GAIN_IN_PARTIAL_OUTPUT_MERGE_SCOPE')
freeze=load(H/'MODEL_FREEZE.json');assert sha(H/'MODEL.json')==freeze['sha256'] and sha(H/'POOLED_GLYPH_COUNTS.json')==freeze['pooled_sha256'] and not freeze['B_scored']
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
out={'status':'PASS','scope':'Independent nine stage-specific merge replays, CONF and new Counter probabilities; seven strong references inherited from B125 audits',
    'pair_evaluations_checked':pairchecks,'unaffected_cache_gain_checks':cachechecks,'CONF_path_candidates_checked':CONFchecks,'max_merge_gain_error_bits':maxerr,
    'new_development_probabilities_checked':int(pred[:,7:].size),'new_dense_Han_values_checked':int(sd.size),'max_logprob_error':logerr,
    'dense_probability_error':denseerr,'Han_mass_error':masserr,'sparse_Counter_values_and_shard_sum_checked':shardvalues,
    'encoder_codes_checked':M,'target_blind_source_checked':True,'TRUE_JAMO_equivalence_checked':True,
    'stage_specific_stable_null_empty_checked':True,'new_learner_core_imported':False,'independent_final_test':False,'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
