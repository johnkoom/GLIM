"""Separate Unicode histories, counts, field chain, gate solution and score audit."""
import core as c
import hashlib,json,math,gc
from collections import Counter,defaultdict
import numpy as np

c.verify();codec=c.initialize();docs=c.chain.documents();saved=c.load(c.H/'MODEL.json');result=c.load(c.H/'RESULT.json')
freeze=c.load(c.H/'MODEL_FREEZE.json')
for name,value in freeze.items():assert c.sha(c.H/(name+'.json'))==value
with np.load(c.H/'INNER_ROWS.npz') as z:inner_saved={k:z[k].copy() for k in z.files}
with np.load(c.H/'NESTED_PREDICTIONS.npz') as z:nested_rows=z['rows'].copy();nested_prob=z['probability'].copy()
with np.load(c.H/'DEVELOPMENT_PREDICTIONS.npz') as z:dev_rows=z['rows'].copy();dev_prob=z['probability'].copy()
records=c.load(c.H/'FIT_RECORDS.json');seen_records=[];max_error=0.;max_gate_error=0.;mass_error=0.;dense_queries=0;gate_checks=[]
LAYERS=[('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]
def han(y):return 0xac00<=y<=0xd7a3
def fields(y):
    cc,x=divmod(y-0xac00,588);vv,tt=divmod(x,28);return cc,vv,tt
def active(s):return bool(s[2]) and han(s[1])
def ractive(s):return len(s[3])>=2 and len(s[2])<=4 and all('가'<=v<='힣' for v in s[2])
def key(s,n):
    if n=='U':return ()
    if n=='c1':return (s[1],)
    if n=='c2':return s[:2]
    if n=='u':return s[2]
    return s[3][-1],s[2]
def advance(s,y):
    if y==c.EOS:return s[1],y,'',s[3]
    ch=chr(y)
    if ch.isspace():return s[1],y,'',s[3][-1:]+(s[2],)
    return s[1],y,s[2]+ch,s[3]
def stat(hist):
    cc=Counter();cv=Counter();nh=0
    for y,n in hist.items():
        if han(y):
            a,v,t=fields(y);cc[a]+=n;cv[a,v]+=n;nh+=n
    return dict(hist),sum(hist.values()),nh,dict(cc),dict(cv)
def fit(ids,label):
    raw={n:defaultdict(Counter) for n,t in LAYERS};sh=defaultdict(Counter);sup=Counter();events=0
    for d in sorted(ids):
        s=(c.START,c.START,'',())
        for y in docs[d]:
            for n,t in LAYERS:
                if n in ('u','RECENT') and not ractive(s):continue
                raw[n][key(s,n)][y]+=1
            if active(s):
                sup[s[2]]+=1
                if han(y):sh[codec['jong_values'][(s[1]-0xac00)%28]][y]+=1;events+=1
            s=advance(s,y)
    rr={}
    for n,groups in raw.items():
        rows=[]
        for k,hist in groups.items():
            kk=k if n=='u' else list(k)
            rows.append([kk,sorted(hist.items()),sum(hist.values())])
        rr[n]=sorted(rows,key=lambda row:json.dumps(row[0],ensure_ascii=False))
    normalized={'R':rr,'S':[[k,sorted(v.items())] for k,v in sorted(sh.items())],'support':sorted(sup.items())}
    digest=hashlib.sha256(json.dumps(normalized,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()
    rec=next(r for r in records if r['label']==label)
    assert rec['fit_doc_ids']==sorted(ids) and rec['digest']==digest and rec['active_han']==events
    assert rec['symbols']==sum(len(docs[d]) for d in ids);seen_records.append(label)
    proj={n:{k:stat(v) for k,v in g.items()} for n,g in raw.items()}
    structured={k:stat(v) for k,v in sh.items()}
    return proj,structured,sup,normalized
def prior(base,s,y):
    a,v,t=fields(y) if han(y) else (0,0,0)
    q=1/(c.EOS-2048+1);mh=11172*q;mc=588*q;mcv=28*q
    for n,tau in LAYERS:
        if n in ('u','RECENT') and not ractive(s):continue
        hist,N,nh,C,CV=base[0][n].get(key(s,n),({},0,0,{},{}))
        q=(hist.get(y,0)+tau*q)/(N+tau);mh=(nh+tau*mh)/(N+tau)
        mc=(C.get(a,0)+tau*mc)/(N+tau);mcv=(CV.get((a,v),0)+tau*mcv)/(N+tau)
    return q,mh,mc,mcv
def predict(base,s,y):
    r,mh,mc,mcv=prior(base,s,y);p=r;n=0
    if active(s):
        n=base[2].get(s[2],0)
        if han(y):
            table=base[1].get(codec['jong_values'][(s[1]-0xac00)%28])
            if table:
                hist,N,nh,C,CV=table;a,v,t=fields(y);nc=C.get(a,0);ncv=CV.get((a,v),0)
                pc=(nc+64*mc/mh)/(N+64);pv=(ncv+64*mcv/mc)/(nc+64)
                pt=(hist.get(y,0)+64*r/mcv)/(ncv+64);p=mh*pc*pv*pt
    return r,p,n
def rows(base,ids):
    out=[];first=None
    for d in sorted(ids):
        s=(c.START,c.START,'',())
        for pos,y in enumerate(docs[d]):
            r,p,n=predict(base,s,y);out.append([d,pos,r,p,n])
            if first is None and active(s):first=(d,pos,s)
            s=advance(s,y)
    return np.asarray(out),first
def bb(row):return 0 if row[4]==0 else 1 if row[4]<4 else 2 if row[4]<16 else 3
def check_rows(expected,stored):
    global max_error
    assert expected.shape==stored.shape and np.array_equal(expected[:,[0,1,4]],stored[:,[0,1,4]])
    error=float(np.max(np.abs(np.log2(expected[:,2:4])-np.log2(stored[:,2:4]))));max_error=max(max_error,error)
    assert error<1e-11
def minimum(data,fallback):
    if len(data)==0 or np.all(data[:,2]==data[:,3]):return float(fallback)
    r=np.asarray(data[:,2],dtype=np.longdouble);s=np.asarray(data[:,3],dtype=np.longdouble)
    def gradient(g):return -np.sum((s-r)/((1-g)*r+g*s))/np.log(np.longdouble(2))
    if gradient(0)>=0:return 0.
    if gradient(1)<=0:return 1.
    lo=np.longdouble(0);hi=np.longdouble(1)
    for _ in range(80):
        x=(lo+hi)/2
        if gradient(x)<0:lo=x
        else:hi=x
    return float((lo+hi)/2)
def gate(data,stored):
    global max_gate_error
    g=minimum(data,.5);ix=np.asarray([bb(r) for r in data]);gs=[minimum(data[ix==i],g) for i in range(4)]
    assert stored['training_symbols']==len(data) and stored['bin_rows']==[int(sum(ix==i)) for i in range(4)]
    error=max(abs(stored['global']-g),max(abs(x-y) for x,y in zip(stored['support'],gs)))
    max_gate_error=max(max_gate_error,error);assert error<1e-10
    for i,a in enumerate([g]+gs):
        subset=data if i==0 else data[ix==i-1]
        if len(subset)==0 or np.all(subset[:,2]==subset[:,3]):continue
        r,s=subset[:,2],subset[:,3];der=float(-np.sum((s-r)/((1-a)*r+a*s))/math.log(2))
        assert (a==0 and der>=-1e-7) or (a==1 and der<=1e-7) or (0<a<1 and abs(der)<1e-7)
        gate_checks.append({'rows':len(subset),'g':a,'derivative':der})
    return {'global':g,'support':gs}
def mix(data,g):
    out=[]
    for row in data:
        r,s=row[2:4];a=g['support'][bb(row)];b=g['global']
        out.append([r]*4 if r==s else [r,.5*r+.5*s,(1-b)*r+b*s,(1-a)*r+a*s])
    return np.asarray(out)
def scores(data,prob,stored):
    bits=-np.log2(prob);tot=bits.sum(axis=0);ds=sorted(set(map(int,data[:,0])))
    db=np.array([bits[data[:,0]==d].sum(axis=0) for d in ds]);rng=np.random.default_rng(11502)
    boot=db[rng.integers(0,len(ds),size=(2000,len(ds)))].sum(axis=1)
    ci=np.quantile(np.min(boot[:,:3],axis=1)-boot[:,3],[.025,.975]);passed=bool(np.all((tot[:3]-tot[3])/len(data)>=.002) and ci[0]>0)
    assert np.allclose(tot,stored['bits'],rtol=0,atol=1e-7) and np.allclose(tot/len(data),stored['bpc'],rtol=0,atol=1e-11)
    assert np.allclose(ci,stored['strongest_doc_ci'],rtol=0,atol=1e-7) and passed==stored['quality_gate']
    assert stored['models']==['R','FIXED','GLOBAL','SUPPORT'] and stored['symbols']==len(data)
    for i,d in enumerate(ds):assert np.allclose(db[i],stored['doc_bits'][str(d)],rtol=0,atol=1e-7)
    for k in range(4):
        ix=np.array([bb(row)==k for row in data]);g=stored['support_bins'][str(k)]
        assert g['symbols']==int(sum(ix)) and np.allclose(bits[ix].sum(axis=0),g['bits'],rtol=0,atol=1e-7)
    return passed

assert json.loads(json.dumps(codec))==c.load(c.H/'CODEC.json')
for i,code in enumerate(codec['native58']):
    assert tuple(codec['legal_fields'][i])==fields(0xac00+i)
    assert c.parent.enc.decode_syllable(format(code,'058b'))==chr(0xac00+i)
outer=[sorted(c.A)[i::3] for i in range(3)];expected_outer=[];expected_prob=[]
for oi,test in enumerate(outer):
    train=sorted(c.A-set(test));inner=[train[i::3] for i in range(3)];m=saved['outer_folds'][oi]
    assert m['outer_test_doc_ids']==test and m['outer_fit_doc_ids']==train and m['inner_folds']==inner
    training=[]
    for ii,itest in enumerate(inner):
        fitting=sorted(set(train)-set(itest));assert not(set(fitting)&(set(test)|set(itest)))
        base=fit(fitting,f'outer{oi}_inner{ii}');rr,_=rows(base,itest);training.append(rr);del base;gc.collect()
    inner_rows=np.concatenate(training);check_rows(inner_rows,inner_saved[f'outer{oi}']);gg=gate(inner_rows,m['gate'])
    base=fit(train,f'outer{oi}_base');rr,first=rows(base,test);expected_outer.append(rr);expected_prob.append(mix(rr,gg))
    d,pos,state=first;dense=[]
    for y in range(0xac00,0xd7a4):
        r,s,n=predict(base,state,y);assert r>0 and s>0;dense.append([d,pos,r,s,n])
    dense=np.asarray(dense);qq=mix(dense,gg);actual=c.mix(dense,m['gate'])
    assert np.max(np.abs(qq-actual))<1e-12
    rh=prior(base,state,0xac00)[1];err=float(np.max(np.abs(qq.sum(axis=0)-rh)))
    mass_error=max(mass_error,err);assert err<1e-10;dense_queries+=11172
    for y in [32,c.EOS]:
        r,s,n=predict(base,state,y);assert r==s
        assert np.all(mix(np.asarray([[d,pos,r,s,n]]),gg)==r)
    del base,dense;gc.collect()
expected_outer=np.concatenate(expected_outer);expected_prob=np.concatenate(expected_prob)
check_rows(expected_outer,nested_rows)
assert np.max(np.abs(np.log2(expected_prob)-np.log2(nested_prob)))<1e-10
np_gate=scores(expected_outer,expected_prob,result['nested']);final_gate=gate(expected_outer,saved['final_gate'])
base=fit(sorted(c.A),'final_base');rr,_=rows(base,sorted(c.B));check_rows(rr,dev_rows);pp=mix(rr,final_gate)
assert np.max(np.abs(np.log2(pp)-np.log2(dev_prob)))<1e-10
dev_gate=scores(rr,pp,result['development'])
# Verify persisted full counts in raw Unicode address space, not just fingerprints.
parents=c.load(c.H/'BASE_PARENT.json');inverse={v:chr(0xac00+i) for i,v in enumerate(codec['native58'])}
def decodeword(word):return ''.join(inverse[v] if t=='G' else chr(v) for t,v in word)
for name,data in parents.items():
    normalized=[]
    for k,hist,n in data:
        kk=decodeword(k) if name=='u' else [decodeword(v) for v in k] if name=='RECENT' else k
        normalized.append([kk,sorted(hist),n])
    assert sorted(normalized,key=lambda row:json.dumps(row[0],ensure_ascii=False))==json.loads(json.dumps(base[3]['R'][name]))
assert c.load(c.H/'BASE_SHARED.json')==json.loads(json.dumps(base[3]['S']))
assert sorted([[decodeword(k),n] for k,n in c.load(c.H/'BASE_SUPPORT.json')])==json.loads(json.dumps(base[3]['support']))
assert len(seen_records)==len(records)==13 and set(seen_records)=={r['label'] for r in records}
assert result['selection_gate']==(np_gate and dev_gate)
# Plateau and empty-bin behavior call the actual implementation on fixed fixtures.
fixture=np.array([[0,0,.25,.25,0.]])
assert c.optimum(fixture)==.5 and c.optimum(fixture,.3)==.3 and c.optimum(np.empty((0,5)),.3)==.3
assert c.fit_gate(fixture)['support']==[.5]*4
c.verify()
for name,value in freeze.items():assert c.sha(c.H/(name+'.json'))==value
c.save('AUDIT.json',{'status':'PASS_FULL_NESTED_AND_DEVELOPMENT_SCOPE','count_models':13,
                     'nested_symbols':len(nested_rows),'development_symbols':len(dev_rows),
                     'max_base_log_error':max_error,'max_gate_error':max_gate_error,
                     'dense_histories':3,'dense_legal_glyph_queries':dense_queries,
                     'max_han_mass_error':mass_error,'gate_kkt_checks':gate_checks,
                     'models_and_inputs_unchanged':True,'author_scope':'Separate implementation by primary author; read-only redteam distinct.'})
print(json.dumps({'audit':'PASS','max_base_log_error':max_error,'max_gate_error':max_gate_error,'mass_error':mass_error}))
