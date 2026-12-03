import independent as z
import json,time,math,hashlib
from pathlib import Path
from collections import Counter
np=z.np;r=z.r;HERE=Path(__file__).resolve().parent
NAMES=('STRONG','PARENT','CHILD_RUN','CHILD_HASH','CHILD_FREQ')
def category(a,b,run,hs,f,thresholds,name):
    if name=='CHILD_RUN':return max(0,min(2,run-2))
    if name=='CHILD_HASH':return int(hs>=thresholds[0])+int(hs>=thresholds[1])
    n=sum(f['counts'][3].get((a,b),{}).values())
    return 0 if n==0 else 1 if n<=3 else 2
def fit(ev,ss,thresholds):
    f=z.fit(ev);children={name:[Counter() for _ in range(12)] for name in NAMES[2:]}
    shard=[{name:[Counter() for _ in range(12)] for name in NAMES[2:]} for _ in range(2)]
    # Each shard uses the SAME full-fit frequency metadata, not independently refitted bins.
    for i,((a,b,y,doc),(run,hs)) in enumerate(zip(ev,ss)):
        if not (r.h(a) and r.h(b)):continue
        for name in children:
            state=4*category(a,b,run,hs,f,thresholds,name)+z.branch(a,b)
            children[name][state][y]+=1;shard[i%2][name][state][y]+=1
    for name in children:
        for k in range(12):assert shard[0][name][k]+shard[1][name][k]==children[name][k]
    f['children']=children;f['thresholds']=thresholds
    f['child_totals']={name:[sum(c.values()) for c in cc] for name,cc in children.items()}
    return f
def parts(f,ev,ss):
    p=z.parts(f,ev);experts={'PARENT':p[5]}
    for name,counts in f['children'].items():
        v=[]
        for i,((a,b,y,doc),(run,hs)) in enumerate(zip(ev,ss)):
            if not (r.h(a) and r.h(b)):v.append(p[1,i]);continue
            k=4*category(a,b,run,hs,f,f['thresholds'],name)+z.branch(a,b)
            v.append((counts[k][y]+32*p[5,i])/(f['child_totals'][name][k]+32))
        experts[name]=np.array(v)
    return p,experts
def prob(p,experts,cfg,name,eta=0.):
    return (p[2]+cfg['beta']*(1-eta)*z.back(p,cfg)+cfg['beta']*eta*experts[name])/(p[3]+cfg['beta'])
def write(n,obj):
    with (HERE/n).open('x',encoding='utf8') as out:json.dump(obj,out,ensure_ascii=False,indent=2)
def main():
    t=time.perf_counter();manifest=r.load('MANIFEST.json');lock=r.load('MODEL_LOCK.json');res=r.load('RESULT.json');common=r.load('COMMON_COUNTS.json')
    assert z.sha(HERE/'MODEL_LOCK.json')==res['model_lock_sha256']
    assert np.array_equal(np.fromfile(HERE/'TRUE58_CODEBOOK.bin',dtype=np.uint64),np.array(z.codes,dtype=np.uint64))
    assert len(set(z.codes))==11172
    oldids=set();oldparas=set()
    for path,digest in manifest['prior_inputs_sha256'].items():
        pth=Path(path);assert z.sha(pth)==digest
        for line in pth.read_text(encoding='utf8').splitlines():
            row=json.loads(line);oldids.add(row['document_id'])
            if row['text'].strip():oldparas.add(hashlib.sha256(row['text'].encode()).hexdigest())
    splits={s:r.lines(s+'.jsonl') for s in ('TRAIN','CAL','TEST')};seenids=set();seenparas=set()
    for name,rr in splits.items():
        ids={x['document_id'] for x in rr};ps={hashlib.sha256(x['text'].encode()).hexdigest() for x in rr if x['text'].strip()}
        assert not ids&(oldids|seenids) and not ps&(oldparas|seenparas);seenids|=ids;seenparas|=ps
        assert z.sha(HERE/(name+'.jsonl'))==manifest['splits'][name]['sha256']
        assert sum(len(x['text']) for x in rr)==manifest['splits'][name]['raw_scalars']
    ce=r.events(splits['CAL']);te=r.events(splits['TEST']);cs=z.inputstates(splits['CAL']);ts=z.inputstates(splits['TEST'])
    docs=list(dict.fromkeys(v[3] for v in te));di=np.array([docs.index(v[3]) for v in te]);raw=np.array([v[2]!=r.EOS for v in te]);N=int(raw.sum())
    dc=np.bincount(di[raw],minlength=len(docs));assert docs==res['test_documents'] and dc.tolist()==res['test_document_chars']
    draws=np.random.default_rng(97503).integers(0,len(docs),size=(2000,len(docs)));arrays=np.load(HERE/'TEST_PROBABILITIES.npz')
    maxbits=maxprob=maxnorm=0.;checks=selected=0;aux={}
    for target in z.SCALES:
        rr,n=r.prefix(splits['TRAIN'],target);state=lock['scales'][str(target)];assert state['actual_train_chars']==n
        ev=r.events(rr);ss=z.inputstates(rr)
        c=Counter(max(0,min(2,run-2)) for (a,b,y,d),(run,hs) in zip(ev,ss) if r.h(a) and r.h(b));counts=[c[i] for i in range(3)]
        thresholds=[sum(counts[:i])*(2**64)//sum(counts) for i in (1,2)];assert thresholds==state['hash_thresholds'] and counts==state['run_train_counts']
        dd=list(dict.fromkeys(v['document_id'] for v in rr));side={d:i%2 for i,d in enumerate(dd)};assert side==state['folds']
        buffers=[]
        for k in (0,1):
            tr=[x for x in rr if side[x['document_id']]!=k];va=[x for x in rr if side[x['document_id']]==k]
            assert not {x['document_id'] for x in tr}&{x['document_id'] for x in va}
            f=fit(r.events(tr),z.inputstates(tr),thresholds);ve=r.events(va);vs=z.inputstates(va);p,ex=parts(f,ve,vs)
            runs=np.array([max(0,min(2,v[0]-2)) for v in vs]);buffers.append((p,ex,runs))
        cfg,ll=z.config([p for p,ex,runs in buffers]);assert cfg==state['oof_config']['config']
        maxbits=max(maxbits,float(np.max(np.abs(np.array(ll)-state['oof_config']['bits']))))
        for name in NAMES[1:]:
            for k in range(3):
                ll=[sum(z.loss(prob(p,ex,cfg,name,value)[(p[6]>0)&(runs==k)]) for p,ex,runs in buffers) for value in z.ETAS]
                assert z.ETAS[z.best(ll)]==state['gates'][name]['eta'][k];selected+=1
                maxbits=max(maxbits,float(np.max(np.abs(np.array(ll)-state['gates'][name]['oof_bits_grid'][k]))))
        f=fit(ev,ss,thresholds);assert z.canonical(z.serial(f))==common[str(target)]
        assert z.canonical([sorted(x.items()) for x in f['expert']])==state['model']['parent']['counts']
        for name,cc in f['children'].items():
            assert z.canonical([sorted(x.items()) for x in cc])==state['model']['children'][name]['counts']
            assert [sum(x.values()) for x in cc]==state['model']['children'][name]['totals']
        cp,cex=parts(f,ce,cs);cfg,ll=z.config([cp]);assert cfg==state['cal_config']['config']
        maxbits=max(maxbits,float(np.max(np.abs(np.array(ll)-state['cal_config']['bits']))))
        cr=np.array([max(0,min(2,v[0]-2)) for v in cs])
        for name in NAMES[1:]:
            gt=state['gates'][name];eta=np.array(gt['eta'])[cr]
            ll=[z.loss(prob(cp,cex,cfg,name,alpha*eta)) for alpha in z.ALPHAS]
            assert z.ALPHAS[z.best(ll)]==gt['alpha'];selected+=1
            maxbits=max(maxbits,float(np.max(np.abs(np.array(ll)-gt['cal_bits_grid']))))
        tp,tex=parts(f,te,ts);run=np.array([max(0,min(2,v[0]-2)) for v in ts]);pp=[z.prob(tp,cfg)]
        for name in NAMES[1:]:
            gt=state['gates'][name];pp.append(prob(tp,tex,cfg,name,np.array(gt['eta'])[run]*gt['alpha']))
        pp=np.stack(pp);maxprob=max(maxprob,float(np.max(np.abs(pp-arrays[str(target)]))));checks+=pp.size;bb=-np.log2(pp)
        row=next(x for x in res['scales'] if x['target']==target)
        for i,name in enumerate(NAMES):
            maxbits=max(maxbits,abs(math.fsum(map(float,bb[i,raw]))-row['scores'][name]['raw_bits']),abs(math.fsum(map(float,bb[i,~raw]))-row['scores'][name]['eos_bits']))
        db=np.stack([np.bincount(di[raw],weights=x[raw],minlength=len(docs)) for x in bb]);maxbits=max(maxbits,float(np.max(np.abs(db-row['doc_raw_bits']))))
        for other in ('STRONG','PARENT','CHILD_HASH','CHILD_FREQ'):
            diff=db[NAMES.index(other)]-db[2];gain=float(diff.sum()/N);lo,hi=np.quantile(diff[draws].sum(1)/dc[draws].sum(1),[.025,.975]);old=row['comparisons'][other]
            assert abs(gain-old['gain_bpc'])<1e-10 and max(abs(lo-old['ci95'][0]),abs(hi-old['ci95'][1]))<1e-10 and bool(gain>=.01 and lo>0)==old['pass_gate']
        for k in range(5):
            mask=raw&np.array([v[0]==k for v in ts]);assert int(mask.sum())==row['byrun'][str(k)]['chars']
            maxbits=max(maxbits,abs(float((bb[1]-bb[2])[mask].sum())-row['byrun'][str(k)]['gain_bits']))
        for k in (0,1):
            mask=raw&((tp[3]>0)==k);old=row['context_seen'][str(k)];assert int(mask.sum())==old['chars']
            maxbits=max(maxbits,abs(float((bb[1]-bb[2])[mask].sum())-old['gain_bits']))
        vocab=set(f['counts'][0]);nh=sum(r.h(y) for y in vocab)
        uH=next(y for y in range(0xac00,0xd7a4) if y not in vocab);uO=next(y for y in range(128) if y not in vocab)
        ys=list(vocab)+[uH,uO];weights=[1.]*len(vocab)+[11172-nh,r.U-11172-(len(vocab)-nh)]
        samples=list(dict.fromkeys((a,b,*s) for (a,b,y,d),s in zip(te,ts) if r.h(a) and r.h(b)))[:16]
        samples+=[(-1,-1,0,97502)]
        for a,b,rrun,hs in samples:
            ep=[(a,b,y,'sum') for y in ys];ps,ex=parts(f,ep,[(rrun,hs)]*len(ys))
            for name in NAMES[1:]:
                for eta in (0.,1.):maxnorm=max(maxnorm,abs(float(np.dot(prob(ps,ex,cfg,name,eta),weights))-1.))
        if target==65536:
            for dist,gtname in (('CHILD_RUN','PARENT'),('PARENT','CHILD_RUN')):
                gt=state['gates'][gtname];newp=prob(tp,tex,cfg,dist,np.array(gt['eta'])[run]*gt['alpha']);bits=-np.log2(newp)
                aux[dist+'_WITH_'+gtname+'_GATE']=dict(bpc=float(bits[raw].sum()/N),eos_bits=float(bits[~raw].sum()),
                     gain_over_parent_bpc=float((bb[1,raw]-bits[raw]).sum()/N),gain_over_child_bpc=float((bb[2,raw]-bits[raw]).sum()/N))
        print(target,'independent PASS',flush=True)
    assert maxprob<1e-12 and maxbits<1e-7 and maxnorm<1e-12
    assert all(z.sha(Path(p))==h for p,h in r.load('START.json')['protected'].items())
    write('POSTHOC_RESULT.json',dict(status='COMPLETE_FIXED_GATE_CROSSOVER',models=aux,contract_sha256=z.sha(HERE/'POSTHOC_CONTRACT.md'),confirmatory=False))
    out=dict(status='PASS',test_probability_checks=checks,selection_checks=selected,max_probability_error=maxprob,max_bits_error=maxbits,max_normalization_error=maxnorm,
             exact_split_overlap=0,fold_document_overlap=0,child_counts_verified=True,fixed_metadata_shard_addition=True,protected_unchanged=True,seconds=time.perf_counter()-t)
    write('INDEPENDENT_AUDIT.json',out);print(json.dumps(out));print(json.dumps(aux))
if __name__=='__main__':main()
