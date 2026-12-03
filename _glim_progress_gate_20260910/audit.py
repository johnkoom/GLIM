"""Independent counts, input-state reconstruction and convex-mixture verification."""
import reference as r
import json,math,hashlib,time
from collections import Counter
from pathlib import Path
np=r.np;HERE=Path(__file__).resolve().parent
SCALES=(8192,16384,32768,65536);NAMES=('STRONG','GLOBAL','RUN','FREQ','HASH')
ETAS=(0.,.0625,.125,.25,.5,1.);ALPHAS=(0.,.25,.5,1.)
CONFIGS=[dict(beta=be,rho=rho,kind=ki) for be in (4,16,64) for rho in ETAS for ki in (('P0',) if rho==0 else ('P0','PHH'))]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def best(loss):
    i=0
    for j in range(1,len(loss)):
        if loss[j]<loss[i]-1e-9:i=j
    return i
def loss(p):return float(-np.log2(p).sum())
def inputstates(rr):
    vals=[]
    for row in rr:
        s=row['text'];hs=97402
        for i in range(len(s)+1):
            run=0
            for c in reversed(s[:i]):
                if not ('가'<=c<='힣'):break
                run+=1
                if run==4:break
            vals.append((min(run,4),hs))
            if i<len(s):hs=((hs^(ord(s[i])+1))*1099511628211)%(2**64)
    return vals
codes=[int(r.encode_syllable(chr(0xac00+i)),2) for i in range(11172)]
def branch(a,b):return 2*((codes[a-0xac00]>>10)&1)+((codes[b-0xac00]>>15)&1)
def fit(ev):
    counts=r.base_counts(ev);p0,ctx=r.priors(counts);pool=Counter();expert=[Counter() for _ in range(4)]
    for a,b,y,_ in ev:
        if r.h(a) and r.h(b):pool[y]+=1;expert[branch(a,b)][y]+=1
    totals=[sum(c.values()) for c in expert];pooled=sum(pool.values())
    def one(a,b,y):
        p,p1,cy,n=ctx(a,b,y);hh=r.h(a) and r.h(b)
        pr=(pool[y]+32*p)/(pooled+32) if hh else p1
        ex=(expert[branch(a,b)][y]+32*p)/(totals[branch(a,b)]+32) if hh else p1
        return (p,p1,cy,n,pr,ex,int(hh))
    return dict(counts=counts,pool=pool,expert=expert,one=one)
def parts(f,ev):return np.array([f['one'](a,b,y) for a,b,y,_ in ev],dtype=np.float64).T
def back(p,cfg):
    prior=p[0] if cfg['kind']=='P0' else p[4]
    return np.where(p[6]>0,(1-cfg['rho'])*p[1]+cfg['rho']*prior,p[1])
def prob(p,cfg,eta=0.):
    bb=back(p,cfg)
    return (p[2]+cfg['beta']*(1-eta)*bb+cfg['beta']*eta*p[5])/(p[3]+cfg['beta'])
def config(grids):
    ll=[sum(loss(prob(p,c)) for p in grids) for c in CONFIGS];return CONFIGS[best(ll)],ll
def groups(ev,p,ss,thresholds):
    # Scalar reconstruction, no training input-state helpers.
    return {name:np.asarray([0 if name=='GLOBAL' else max(0,min(2,run-2)) if name=='RUN' else
             (0 if p[3,i]==0 else 1 if p[3,i]<=3 else 2) if name=='FREQ' else
             int(hs>=thresholds[0])+int(hs>=thresholds[1]) for i,(run,hs) in enumerate(ss)]) for name in NAMES[1:]}
def serial(f):
    g,gr,pv,pa=f['counts']
    return dict(base=dict(n=sum(g.values()),global_counts=sorted(g.items()),groups=[sorted(c.items()) for c in gr],
                         prev=[[p,sorted(c.items())] for p,c in sorted(pv.items())],
                         pair=[[a,b,sorted(c.items())] for (a,b),c in sorted(pa.items())]),pool=sorted(f['pool'].items()))
def canonical(x):return json.loads(json.dumps(x))
def main():
    start=time.perf_counter();manifest=r.load('MANIFEST.json');lock=r.load('MODEL_LOCK.json');res=r.load('RESULT.json');common=r.load('COMMON_COUNTS.json')
    assert sha(HERE/'MODEL_LOCK.json')==res['model_lock_sha256']
    assert np.array_equal(np.fromfile(HERE/'TRUE58_CODEBOOK.bin',dtype=np.uint64),np.array(codes,dtype=np.uint64))
    assert len(set(codes))==11172
    priorids=set();priorparas=set()
    for path,expected in manifest['prior_inputs_sha256'].items():
        p=Path(path);assert sha(p)==expected
        for line in p.read_text(encoding='utf8').splitlines():
            x=json.loads(line);priorids.add(x['document_id'])
            if x['text'].strip():priorparas.add(hashlib.sha256(x['text'].encode()).hexdigest())
    splits={s:r.lines(s+'.jsonl') for s in ('TRAIN','CAL','TEST')};seenids=set();seenparas=set()
    for s,rr in splits.items():
        assert sha(HERE/(s+'.jsonl'))==manifest['splits'][s]['sha256']
        ids={x['document_id'] for x in rr};paras={hashlib.sha256(x['text'].encode()).hexdigest() for x in rr if x['text'].strip()}
        assert not ids&(priorids|seenids) and not paras&(priorparas|seenparas)
        assert sum(len(x['text']) for x in rr)==manifest['splits'][s]['raw_scalars']
        seenids|=ids;seenparas|=paras
    ce=r.events(splits['CAL']);te=r.events(splits['TEST']);cs=inputstates(splits['CAL']);ts=inputstates(splits['TEST'])
    arrays=np.load(HERE/'TEST_PROBABILITIES.npz');maxprob=maxbits=maxnorm=0.;checks=0;selected=0
    docs=list(dict.fromkeys(x[3] for x in te));docidx=np.array([docs.index(x[3]) for x in te]);raw=np.array([x[2]!=r.EOS for x in te]);N=int(raw.sum())
    dc=np.bincount(docidx[raw],minlength=len(docs));draw=np.random.default_rng(97403).integers(0,len(docs),size=(2000,len(docs)))
    assert docs==res['test_documents'] and dc.tolist()==res['test_document_chars']
    for scale in SCALES:
        rr,n=r.prefix(splits['TRAIN'],scale);state=lock['scales'][str(scale)];assert n==state['actual_train_chars']
        ev=r.events(rr);ss=inputstates(rr);counts=Counter(min(2,max(0,run-2)) for (a,b,y,_),(run,hs) in zip(ev,ss) if r.h(a) and r.h(b))
        c=[counts[k] for k in range(3)];thresholds=[sum(c[:i])*(2**64)//sum(c) for i in (1,2)]
        assert c==state['run_train_counts'] and thresholds==state['hash_thresholds']
        dd=list(dict.fromkeys(x['document_id'] for x in rr));sides={d:i%2 for i,d in enumerate(dd)};assert sides==state['folds']
        foldbuf=[];fitmodels=[]
        for side in (0,1):
            tr=[x for x in rr if sides[x['document_id']]!=side];vr=[x for x in rr if sides[x['document_id']]==side]
            assert not {x['document_id'] for x in tr}&{x['document_id'] for x in vr}
            f=fit(r.events(tr));fitmodels.append(f);ve=r.events(vr);p=parts(f,ve)
            foldbuf.append((p,groups(ve,p,inputstates(vr),thresholds)))
        cfg,ll=config([p for p,g in foldbuf]);assert cfg==state['oof_config']['config']
        maxbits=max(maxbits,float(np.max(np.abs(np.array(ll)-state['oof_config']['bits']))))
        for name in NAMES[1:]:
            gate=state['gates'][name]
            for k,eta in enumerate(gate['eta']):
                ll=[sum(loss(prob(p,cfg,value)[(p[6]>0)&(g[name]==k)]) for p,g in foldbuf) for value in ETAS]
                assert eta==ETAS[best(ll)];selected+=1
                assert gate['oof_group_counts'][k]==sum(int(((p[6]>0)&(g[name]==k)).sum()) for p,g in foldbuf)
                maxbits=max(maxbits,float(np.max(np.abs(np.array(ll)-gate['oof_bits_grid'][k]))))
        full=fit(ev);assert canonical(serial(full))==common[str(scale)]
        assert [sorted(c.items()) for c in full['expert']]==[[(y,n) for y,n in c] for c in state['expert']['counts']]
        for k in range(4):assert fitmodels[0]['expert'][k]+fitmodels[1]['expert'][k]==full['expert'][k]
        cp=parts(full,ce);cfg,ll=config([cp]);assert cfg==state['cal_config']['config']
        maxbits=max(maxbits,float(np.max(np.abs(np.array(ll)-state['cal_config']['bits']))))
        cg=groups(ce,cp,cs,thresholds)
        for name in NAMES[1:]:
            gate=state['gates'][name];eta=np.array(gate['eta'])[cg[name]]
            ll=[loss(prob(cp,cfg,alpha*eta)) for alpha in ALPHAS]
            assert gate['alpha']==ALPHAS[best(ll)];selected+=1
            maxbits=max(maxbits,float(np.max(np.abs(np.array(ll)-gate['cal_bits_grid']))))
        tp=parts(full,te);tg=groups(te,tp,ts,thresholds);pp=[prob(tp,cfg)]
        for name in NAMES[1:]:
            gate=state['gates'][name];pp.append(prob(tp,cfg,np.array(gate['eta'])[tg[name]]*gate['alpha']))
        pp=np.array(pp);maxprob=max(maxprob,float(np.max(np.abs(pp-arrays[str(scale)]))));checks+=pp.size
        row=next(x for x in res['scales'] if x['target']==scale);bits=-np.log2(pp)
        for i,name in enumerate(NAMES):
            maxbits=max(maxbits,abs(math.fsum(map(float,bits[i,raw]))-row['scores'][name]['raw_bits']),abs(math.fsum(map(float,bits[i,~raw]))-row['scores'][name]['eos_bits']))
        db=np.array([np.bincount(docidx[raw],weights=v[raw],minlength=len(docs)) for v in bits]);maxbits=max(maxbits,float(np.max(np.abs(db-row['doc_raw_bits']))))
        for other in ('STRONG','GLOBAL','FREQ','HASH'):
            diff=db[NAMES.index(other)]-db[2];gain=float(diff.sum()/N);lo,hi=np.quantile(diff[draw].sum(1)/dc[draw].sum(1),[.025,.975])
            old=row['comparisons'][other];assert abs(gain-old['gain_bpc'])<1e-10 and np.max(np.abs(np.array([lo,hi])-old['ci95']))<1e-10
            assert bool(gain>=.01 and lo>0)==old['pass_gate']
        for k in range(5):
            mask=raw&np.array([run==k for run,hs in ts]);old=row['byrun'][str(k)]
            assert int(mask.sum())==old['chars'];maxbits=max(maxbits,abs(float((bits[1]-bits[2])[mask].sum())-old['run_vs_global_bits']))
        # Aggregate all unobserved Unicode outputs in their two exactly equal prior classes.
        vocabulary=set(full['counts'][0]);uH=next(x for x in range(0xac00,0xd7a4) if x not in vocabulary)
        uO=next(x for x in range(128) if x not in vocabulary);nh=sum(r.h(x) for x in vocabulary)
        weights=[1.]*len(vocabulary)+[11172-nh,r.U-11172-(len(vocabulary)-nh)]
        ys=list(vocabulary)+[uH,uO]
        contexts=list(dict.fromkeys((a,b) for a,b,y,_ in te))[:8]+list(dict.fromkeys((a,b) for a,b,y,_ in te if r.h(a) and r.h(b)))[:8]
        for a,b in contexts:
            cp=parts(full,[(a,b,y,'normalization') for y in ys])
            for eta in (0.,1.):maxnorm=max(maxnorm,abs(float(np.dot(prob(cp,cfg,eta),weights))-1.))
        print(scale,'audit PASS',flush=True)
    assert maxprob<1e-12 and maxbits<1e-7 and maxnorm<1e-12
    assert all(sha(Path(p))==v for p,v in r.load('START.json')['protected'].items())
    out=dict(status='PASS',test_probabilities_checked=checks,selection_checks=selected,max_probability_error=maxprob,
             max_bits_error=maxbits,max_normalization_error=maxnorm,split_exact_overlap=0,fold_document_overlap=0,
             fixed_branch_shard_addition=True,source_unchanged=True,seconds=time.perf_counter()-start)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
    print(json.dumps(out),flush=True)
if __name__=='__main__':main()
