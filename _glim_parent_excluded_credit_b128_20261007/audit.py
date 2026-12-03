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
sp=importlib.util.spec_from_file_location('b128_unicode_parent',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b128_encoder',ROOT/'glim_encoder.py');enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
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

MODES=['M','D']
def description(groups):return 28*len(groups)+7 if groups else 0
def replay(d,mode):
    tab=doc_table(d);seen=sorted(set(map(int,d['src'])));blocks={1<<s:tab[:,s,:].copy() for s in seen};del tab
    ix={1<<s:np.flatnonzero(d['src']==s) for s in seen};r,h,rc,rcv=d['base'].T
    poollog=np.log2((r+h*np.exp(np.log(d['pooled']).sum(axis=1)))/2);logs=poollog.copy()
    for m in blocks:logs[ix[m]]=np.log2(other_document_q(d,blocks[m],ix[m]))
    states=[];events=[];actions=[];cache={};cachechecks=0
    def state():
        groups=sorted(blocks);raw=float(logs.sum());states.append({'groups':groups,'doc_excluded_score':raw,'description_bits':description(groups),'penalized_score':raw-description(groups)})
    def saving(key):return description(list(blocks))-description([0]*(len(blocks)-1))
    def calc(key,record=True):
        op,a,b=key;ids=ix[a] if op else np.concatenate([ix[a],ix[b]])
        new=poollog[ids] if op else np.log2(other_document_q(d,blocks[a]+blocks[b],ids));raw=float((new-logs[ids]).sum())
        if record:
            cache[key]=raw;events.append({'action':'DROP' if op else 'MERGE','left':a,'right':None if op else b,
                'raw_gain_bits':raw,'credit_bits_at_creation':raw+saving(key),'created_at_action':len(actions),'events':len(ids)})
        return raw
    state();ks=sorted(blocks)
    for i,a in enumerate(ks):
        for b in ks[i+1:]:calc((0,a,b))
        if mode=='D':calc((1,a,0))
    while cache:
        key=min(cache,key=lambda k:(-round(cache[k]+saving(k),7),k));raw=cache[key];saved=saving(key);credit=raw+saved
        if round(credit,7)<=0:break
        op,a,b=key;ids=ix[a] if op else np.concatenate([ix[a],ix[b]]);untouched=logs.copy()
        if op:logs[ids]=poollog[ids]
        else:merged=a|b;table=blocks[a]+blocks[b];logs[ids]=np.log2(other_document_q(d,table,ids))
        mask=np.ones(len(logs),dtype=bool);mask[ids]=False;assert np.array_equal(untouched[mask],logs[mask])
        removed={a} if op else {a,b}
        for k in removed:del blocks[k],ix[k]
        cache={k:v for k,v in cache.items() if k[1] not in removed and (k[0] or k[2] not in removed)}
        if not op:blocks[merged]=table;ix[merged]=ids
        if cache:
            check=min(cache);assert abs(calc(check,False)-cache[check])<1e-7;cachechecks+=1
        actions.append({'action':'DROP' if op else 'MERGE','left':a,'right':None if op else b,'merged':None if op else merged,
            'raw_gain_bits':raw,'description_saving_bits':saved,'penalized_gain_bits':credit});state()
        if not op:
            for k in sorted(blocks):
                if k!=merged:calc((0,*sorted((k,merged))))
            if mode=='D':calc((1,merged,0))
    remaining=max((v+saving(k) for k,v in cache.items()),default=None)
    return {'mode':mode,'field':d['field'],'states':states,'evaluations':events,'actions':actions,'seen_sources':seen,'remaining_best_credit_bits':remaining},cachechecks

def check_trace(expected,actual):
    assert expected['mode']==actual['mode'] and expected['field']==actual['field'] and expected['seen_sources']==actual['seen_sources']
    for key in ('states','evaluations','actions'):
        assert len(expected[key])==len(actual[key])
        for e,a in zip(expected[key],actual[key]):
            assert e.keys()==a.keys()
            for k,v in e.items():
                if isinstance(v,float):assert abs(v-a[k])<1e-7,(key,k,v,a[k])
                else:assert v==a[k],(key,k,v,a[k])
    e,a=expected['remaining_best_credit_bits'],actual['remaining_best_credit_bits'];assert (e is None)==(a is None)
    if e is not None:assert abs(e-a)<1e-7

g=rows(PROP);c=rows(CONF);a=rows(A);b=rows(B)
_,pr,_,_=ref.reconstruct(docs,PROP,codec,load(P/'PERMUTATION.json'));_,full,_,_=ref.reconstruct(docs,A,codec,load(P/'PERMUTATION.json'))
gb=np.array([ref.prior(pr,r[4],r[2]) for r in g]);cb=np.array([ref.prior(pr,r[4],r[2]) for r in c]);bb=np.array([ref.prior(full,r[4],r[2]) for r in b])
with np.load(H/'CREDIT_PRIORS.npz') as z:
    included=z['included'];excluded=z['excluded'];confirmed=z['confirm'];meta_g=z['rows_g'];meta_c=z['rows_conf']
assert np.array_equal(meta_g,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in g]))
assert np.array_equal(meta_c,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in c]))
assert np.max(np.abs(np.log(gb)-np.log(included)))<1e-10 and np.max(np.abs(np.log(cb)-np.log(confirmed)))<1e-10
native_chars={code:chr(0xac00+i) for i,code in enumerate(codec['native58'])}
def textword(word):return ''.join(native_chars[v] if t=='G' else chr(v) for t,v in word)
manifest=load(H/'CREDIT_PARENT_FITS.json');assert [m['heldout_doc'] for m in manifest]==PROP
gb_loo=np.empty_like(gb);parentcells=0;parenterr=0.
for m in manifest:
    held=m['heldout_doc'];ids=[d for d in PROP if d!=held]
    assert m['fit_doc_ids']==ids and m['scored_doc_ids']==[held] and held not in ids and not set(ids)&set(CONF+B)
    assert m['fit_symbols']==sum(len(docs[d]) for d in ids) and m['seconds']>0
    p=H/m['parent_file'];assert sha(p)==m['parent_sha256'] and p.stat().st_size==m['parent_json_bytes']
    raw,projected,_,_=ref.reconstruct(docs,ids,codec,load(P/'PERMUTATION.json'));stored=load(p)
    assert set(stored)==set(raw)
    for layer,groups in stored.items():
        normalized={}
        for key,counts,n in groups:
            logical=tuple(key) if layer in ('U','c1','c2') else textword(key) if layer=='u' else tuple(textword(w) for w in key)
            assert logical not in normalized;normalized[logical]=dict(counts);assert sum(normalized[logical].values())==n
        assert set(normalized)==set(raw[layer])
        for key,counts in normalized.items():assert counts==raw[layer][key];parentcells+=len(counts)
    rowids=np.array([i for i,r in enumerate(g) if r[0]==held]);assert len(rowids)==m['scored_rows']
    gb_loo[rowids]=np.array([ref.prior(projected,g[i][4],g[i][2]) for i in rowids])
    parenterr=max(parenterr,float(np.max(np.abs(np.log(gb_loo[rowids])-np.log(excluded[rowids])))))
    del raw,projected,stored
assert parenterr<1e-10;gb=gb_loo

births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json');poolg=pooled_counter(g);poola=pooled_counter(a)
assert dict(load(H/'POOLED_GLYPH_COUNTS.json'))=={k-0xac00:v for k,v in poola[0].items()}
pairchecks=dropchecks=nodechecks=pathchecks=cachechecks=0
for kind in KINDS:
    gd=dataset(g,kind,gb);pool=pooled_loo(gd);gs=source(g,kind);cs=source(c,kind)
    activeg=np.array([len(r[3])==2 and ref.han(r[2]) for r in g]);activec=np.array([len(r[3])==2 and ref.han(r[2]) for r in c])
    gstage={f:counter_tables(g,kind,[1<<i for i in range(28)],f) for f in FIELDS}
    q0=counter_q(c,kind,None,[],None,poolg,cb)
    for mode in MODES:
        bank=[{'field':None,'groups':[]}]
        for field in FIELDS:
            d=dataset(g,kind,gb,field,pool);expected,cc=replay(d,mode);actual=births[kind][mode][field];check_trace(expected,actual);cachechecks+=cc
            pairchecks+=sum(x['action']=='MERGE' for x in expected['evaluations']);dropchecks+=sum(x['action']=='DROP' for x in expected['evaluations'])
            for s in expected['states']:
                p={'field':field,'groups':s['groups']}
                if p['groups'] and p not in bank:bank.append(p)
        nodes=sorted({(p['field'],m) for p in bank for m in p['groups']},key=lambda x:(FI[x[0]],x[1]));check=checks[kind][mode]
        assert len(nodes)==check['node_count'] and len(bank)==check['path_count'];books={}
        assert [(n['field'],n['mask']) for n in check['node_bank']]==nodes
        for (f,m),stored in zip(nodes,check['node_bank']):
            use=activec&np.array([bool(m>>int(s)&1) if s>=0 else False for s in cs]);ids=np.flatnonzero(use)
            sg=int(np.sum(activeg&np.array([bool(m>>int(s)&1) if s>=0 else False for s in gs])));sc=len(ids)
            hist=sum((gstage[f][i] for i in memberships(m)),Counter());ct=[hist,gstage[f][-1]]
            q=counter_q([c[i] for i in ids],kind,f,[m],ct,poolg,cb[ids]);gain=np.log2(q/q0[ids]);db=[float(gain[[c[i][0]==d for i in ids]].sum()) for d in sorted(CONF)]
            total=float(gain.sum());penalty=28+math.log2(len(nodes)+1);reasons=[]
            if sg<16:reasons.append('PROP_GROUP_SUPPORT')
            if sc<16:reasons.append('CONF_GROUP_SUPPORT')
            if total<=penalty:reasons.append('NODE_GAIN_BELOW_PENALTY')
            if sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
            assert stored['support_propose']==sg and stored['support_confirm']==sc and stored['rejection_reasons']==reasons and stored['accepted']==(not reasons)
            assert abs(stored['gain_bits']-total)<1e-7 and max(abs(x-y) for x,y in zip(db,stored['doc_gain_bits']))<1e-7 and abs(stored['penalty_bits']-penalty)<1e-12
            books[f,m]={'gain':total,'db':db,'sg':sg,'sc':sc,'accepted':not reasons};nodechecks+=1
        for policy in ('WHOLE','PARTIAL'):
            actual=check['path_bank'][policy];assert len(actual)==len(bank);good=[]
            for p,t in zip(bank,actual):
                f=p['field'];groups=[m for m in p['groups'] if policy=='WHOLE' or books[f,m]['accepted']]
                if not groups:f=None
                assert p['field']==t['proposed_field'] and p['groups']==t['proposed_groups'] and groups==t['groups'] and f==t['field']
                ns=[books[f,m] for m in groups];total=math.fsum(n['gain'] for n in ns);db=[math.fsum(n['db'][i] for n in ns) for i in range(7)]
                penalty=description(groups)+math.log2(len(bank)+1);reasons=[]
                if not groups:reasons.append('NONE')
                else:
                    if min(n['sg'] for n in ns)<16:reasons.append('PROP_GROUP_SUPPORT')
                    if min(n['sc'] for n in ns)<16:reasons.append('CONF_GROUP_SUPPORT')
                    if total<=penalty:reasons.append('GAIN_BELOW_PENALTY')
                    if sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
                assert t['description_bits']==description(groups) and abs(t['penalty_bits']-penalty)<1e-12 and abs(t['gain_bits']-total)<1e-7
                assert max(abs(x-y) for x,y in zip(db,t['doc_gain_bits']))<1e-7 and t['accepted']==(not reasons) and t['rejection_reasons']==reasons
                if not reasons:good.append({'field':f,'groups':groups,'score':total-penalty})
                pathchecks+=1
            selected=min(good,key=lambda x:(-round(x['score'],7),FI[x['field']],x['groups'])) if good else {'field':None,'groups':[]}
            m=models['RLOO_'+mode+'_'+policy+'_'+kind];assert m['field']==selected['field'] and m['groups']==selected['groups']
    changed=[(r[0],r[1],46,r[3],r[4],r[5]) for r in b[:128]];assert np.array_equal(source(changed,kind),source(b[:128],kind))
names=load(H/'RESULT.json')['models']
with np.load(ROOT/'_glim_sparse_relation_write_b127_20261007'/'PREDICTIONS.npz') as z:oldpred=z['probability'];oldmeta=z['rows']
pred=[oldpred[:,i] for i in range(31)];tables={};shardvalues=0
first=[r for r in a if r[0] in sorted(A)[:6]];second=[r for r in a if r[0] in sorted(A)[6:]]
for name in names[31:]:
    m=models[name];kind,field,groups=(m[k] for k in ('kind','field','groups'));ct=counter_tables(a,kind,groups,field) if field else None;tables[name]=ct
    if field:
        assert len(m['hist'])==len(ct)
        for stored,actual in zip(m['hist'],ct):assert dict(stored)==actual;shardvalues+=len(actual)
        for l,r,t in zip(counter_tables(first,kind,groups,field),counter_tables(second,kind,groups,field),ct):assert l+r==t
    else:assert m['hist']==[]
    blob=(H/(name+'_SELECTOR.bin')).read_bytes();bits=''.join(format(v,'08b')[::-1] for v in blob)
    f=int(bits[:2][::-1],2);k=int(bits[2:7][::-1],2);ms=[int(bits[7+28*i:35+28*i][::-1],2) for i in range(k)]
    assert f==(FI[field] if field else 3) and k==len(groups) and ms==groups and len(blob)==math.ceil((7+28*k)/8) and not any(x=='1' for x in bits[7+28*k:])
    pred.append(counter_q(b,kind,field,groups,ct,poola,bb))
pred=np.column_stack(pred)
with np.load(H/'PREDICTIONS.npz') as z:actual=z['probability'];meta=z['rows']
assert np.array_equal(meta,oldmeta) and np.array_equal(meta,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
logerr=float(np.max(np.abs(np.log(actual)-np.log(pred))));assert logerr<1e-10
for i in range(4):assert np.array_equal(actual[:,31+i],actual[:,39+i])
with np.load(H/'DENSE_CHECKS.npz') as z:sd=z['probability'];sb=z['base'];snap=z['rows']
masserr=denseerr=0.
for si,row in enumerate([r for r in b if len(r[3])==2 and ref.han(r[2])][:2]):
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)];base=np.array([ref.prior(full,r[4],r[2]) for r in grid])
    assert np.max(np.abs(base-sb[si]))<1e-12 and list(snap[si])==[row[0],row[1],*row[3]]
    for mi,name in enumerate(names[31:]):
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
        for search in MODES:
            expected,_=replay(fd,search);check_trace(expected,fixture[mode+'_'+field+'_'+search])
            assert expected['states'][-1]['groups']==([] if mode=='NULL' and search=='D' else [15] if mode=='NULL' else [3,12])
            if mode=='NULL' and search=='D':assert expected['actions'][-1]['description_saving_bits']==35
empty=[(0,0,46,(0xac00,0xac00),None,False),(1,0,46,(0xac00,0xac00),None,False)]
de=dataset(empty,'TRUE',np.tile([.01,.9,.9/19,.9/399],(2,1)));de.update(field='C',out=de['c'],pooled=pooled_loo(de))
expected,_=replay(de,'D');check_trace(expected,fixture['EMPTY']);assert not expected['evaluations'] and expected['states'][0]['groups']==[]
r=load(H/'RESULT.json');loss=-np.log2(pred);did=np.array([row[0] for row in b]);db=np.array([loss[did==d].sum(axis=0) for d in B]);bpc=loss.sum(axis=0)/len(b)
assert np.max(np.abs(bpc-r['bpc']))<1e-10 and np.max(np.abs(db-np.array(r['doc_bits'])))<1e-7
refs=[i for i in range(43) if i not in (34,42)];assert r['references']==refs and r['equivalent_JAMO_reference_excluded']==42
draw=np.random.default_rng(12801).integers(0,len(B),(2000,len(B)));sample=db[draw].sum(axis=1);ci=np.quantile((sample[:,refs]-sample[:,34,None]).min(axis=1),[.025,.975])
gate=bool(all(bpc[i]-bpc[34]>=.002 for i in refs) and ci[0]>0);assert gate==r['quality_gate'] and np.max(np.abs(ci-r['strongest_doc_ci']))<1e-7
assert r['status']==('LIMITED_PARENT_EXCLUDED_CREDIT_GAIN' if gate else 'NO_GAIN_IN_PARENT_EXCLUDED_CREDIT_SCOPE')
freeze=load(H/'MODEL_FREEZE.json');assert sha(H/'MODEL.json')==freeze['sha256'] and sha(H/'POOLED_GLYPH_COUNTS.json')==freeze['pooled_sha256'] and not freeze['B_scored']
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
out={'status':'PASS','scope':'Six independent excluded-parent count and prior reconstructions plus sparse relation replay; inherited31 refs B127 audit chain',
    'credit_parent_fits_checked':6,'parent_count_cells_checked':parentcells,'excluded_prior_values_checked':int(gb.size),'parent_prior_max_logerror':parenterr,'full_OOF':False,'merge_evaluations_checked':pairchecks,'drop_evaluations_checked':dropchecks,'unaffected_cache_gain_checks':cachechecks,
    'CONF_nodes_checked':nodechecks,'CONF_paths_checked':pathchecks,'new_development_probabilities_checked':int(pred[:,31:].size),
    'new_dense_Han_values_checked':int(sd.size),'max_logprob_error':logerr,'dense_probability_error':denseerr,'Han_mass_error':masserr,
    'sparse_Counter_values_and_shard_sum_checked':shardvalues,'encoder_codes_checked':M,'target_blind_source_checked':True,
    'TRUE_JAMO_equivalence_checked':True,'stable_null_empty_and_last_drop35_checked':True,'selector_packing_checked':True,
    'new_learner_core_imported':False,'independent_final_test':False,'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
