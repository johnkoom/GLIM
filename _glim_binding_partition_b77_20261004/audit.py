import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,math,re
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_natural_transport_b71_20261003';EOS=0x110000
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
lock=read(H/'LOCK.json')
for n,v in lock['inputs'].items():assert sha(ROOT/n)==v
for n,v in lock['code'].items():assert sha(H/n)==v
freeze=read(H/'TRAIN_FREEZE.json')
for n,v in freeze['files'].items():assert sha(H/n)==v
reg=read(OLD/'REGISTRY.json');models=read(H/'MODEL.json');result=read(H/'RESULT.json');boundary={int(k):v for k,v in read(H/'BOUNDARY.json').items()};known=set(read(H/'TRAIN_WORDS.json'))
docs={}
with (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').open(encoding='utf8') as f:
    for i,line in enumerate(f):
        if i in reg['TRAIN_docs'] or i in reg['EVAL_docs']:docs[i]=json.loads(line)

def independent_records(ids,rowdoc,y,p):
    out=[];learned=set();delimiters=Counter()
    for di in sorted(ids):
        text='\n'.join(docs[di]['forms']);where=np.flatnonzero(rowdoc==di)
        assert y[where].tolist()==[ord(x) for x in text]+[EOS]
        pieces=re.split(r'(\s)',text);hist=[];offset=0
        for j in range(0,len(pieces),2):
            w=pieces[j];d=ord(pieces[j+1]) if j+1<len(pieces) else EOS
            sources=hist[-8:][::-1];ordered=sources[::-1];unique=[];pattern=[]
            for x in ordered:
                if x not in unique:unique.append(x)
                pattern.append(unique.index(x))
            counts=[sum(x==v for v in ordered) for x in ordered]
            valid=[True]*len(sources)+[False]*(8-len(sources));hit=[w==x for x in sources]+[False]*(8-len(sources))
            probability=p[where[offset:offset+len(w)+1]];lp=math.fsum(math.log(float(x)) for x in probability)
            out.append(dict(doc=di,pos=offset,w=w,d=d,sources=sources,key=pattern,countkey=counts,lp=lp,valid=valid,hit=hit,unseen_pool=any(x not in known for x in sources),unseen_hit=any(hit) and w not in known))
            delimiters[d]+=1
            if re.fullmatch('[가-힣]+',w):hist.append(w);learned.add(w)
            offset+=len(w)+(1 if d!=EOS else 0)
        assert offset==len(text)
    return out,learned,delimiters

cache={}
for split,ids,probfile,probkey in [('TRAIN',reg['TRAIN_docs'],'TRAIN_CACHE.npz','p'),('EVAL',reg['EVAL_docs'],'EVAL_PROBABILITIES.npz','parent')]:
    with np.load(OLD/(split+'_ROWS.npz')) as z:doc=z['doc'];y=z['y']
    with np.load(OLD/probfile) as z:p=z[probkey]
    assert np.all((p>0)&(p<=1))
    records,words,bc=independent_records(ids,doc,y,p);stored=read(H/(split+'_RECORDS.json'))
    assert len(records)==len(stored)
    for ref,s in zip(records,stored):
        for k in ref:
            if k=='lp':assert math.isclose(ref[k],s[k],rel_tol=1e-13,abs_tol=1e-10)
            elif split=='TRAIN' and k.startswith('unseen_'):assert not s[k]
            else:assert ref[k]==s[k],(k,ref[k],s[k])
    if split=='TRAIN':
        assert words==known
        universe=[i for i in range(EOS) if not 0xd800<=i<=0xdfff and re.fullmatch(r'\s',chr(i))]+[EOS]
        assert set(universe)==set(boundary)
        for d in universe:assert boundary[d]==(bc[d]+1)/(sum(bc.values())+len(universe))
    L=np.zeros((len(records),9))
    for i,r in enumerate(records):
        L[i,0]=r['lp']
        for j in range(8):L[i,j+1]=r['lp'] if not r['valid'][j] else math.log(boundary[r['d']]) if r['hit'][j] else -np.inf
    with np.load(H/(split+'_L.npz')) as z:assert np.allclose(L,z['L'],rtol=1e-13,atol=1e-10)
    cache[split]=(records,L,len(y))

def independent_estep(L,w):
    # Scaling by component likelihood before weights, rather than weighted log max.
    top=np.max(L,axis=1);components=np.exp(L-top[:,None]);raw=components*w;total=raw.sum(axis=1)
    return raw/total[:,None],top+np.log(total)

tr,L,_=cache['TRAIN'];reference={}
for kind in ['GLOBAL','FREQ']:
    w=np.ones(9)/9
    for iteration in range(40):
        response,_=independent_estep(L,w)
        if kind=='GLOBAL':w=(response.sum(axis=0)+1/9)/(len(L)+1)
        else:
            g=(response[:,0].sum()+.5)/(len(L)+1);w=np.array([g]+[(1-g)/8]*8)
    m=next(x for x in models if x['kind']==kind)
    assert np.allclose(w,m['global'],rtol=1e-12,atol=1e-13)
    reference[kind]=w
for kind,field in [('COUNT_ROUTE','countkey'),('RGS','key')]:
    keys=sorted({tuple(r[field]) for r in tr});lookup={k:j for j,k in enumerate(keys)};group=np.array([lookup[tuple(r[field])] for r in tr]);cnt=np.bincount(group);w=np.tile(reference['GLOBAL'],(len(keys),1))
    for iteration in range(40):
        response,_=independent_estep(L,w[group]);sums=np.stack([np.bincount(group,weights=response[:,j],minlength=len(keys)) for j in range(9)],axis=1)
        w=(sums+64*reference['GLOBAL'])/(cnt[:,None]+64)
    m=next(x for x in models if x['kind']==kind)
    assert keys==[tuple(k) for k in m['keys']]
    assert np.allclose(w,m['weights'],rtol=1e-12,atol=1e-13)
    assert np.allclose(w.sum(axis=1),1) and np.all(w>0)
    reference[kind]=(lookup,w)

ev,EL,symbols=cache['EVAL'];scores={};predictions={'BASE':EL[:,0]};docsarr=np.array([r['doc'] for r in ev]);unseen=np.array([r['unseen_pool'] for r in ev]);hits=np.array([any(r['hit']) for r in ev]);log2=math.log(2)
for kind in ['GLOBAL','FREQ','COUNT_ROUTE','RGS']:
    if kind in ['GLOBAL','FREQ']:W=reference[kind]
    else:
        field='key' if kind=='RGS' else 'countkey';lookup,w=reference[kind]
        W=np.array([w[lookup[tuple(r[field])]] if tuple(r[field]) in lookup else reference['GLOBAL'] for r in ev])
    _,predictions[kind]=independent_estep(EL,W)
    assert np.all(np.isfinite(predictions[kind]))
with np.load(H/'PREDICTIONS.npz') as z:
    for k,ll in predictions.items():assert np.allclose(ll,z[k],rtol=1e-12,atol=1e-10)
for name,ll in predictions.items():
    g=(ll-predictions['BASE'])/log2;s=result['scores'][name]
    assert math.isclose(s['loss_bits'],-ll.sum()/log2,rel_tol=1e-12,abs_tol=1e-8)
    assert math.isclose(s['BPC'],-ll.sum()/log2/symbols,rel_tol=1e-12,abs_tol=1e-12)
    for key,mask in [('gain_bits',np.ones(len(ev),dtype=bool)),('unseen_pool_gain_bits',unseen),('negative_gain_bits',~hits),('positive_gain_bits',hits),('EOS_chunk_gain_bits',np.array([r['d']==EOS for r in ev]))]:
        assert math.isclose(s[key],float(g[mask].sum()),rel_tol=1e-10,abs_tol=1e-8)
    assert np.allclose(s['per_doc_gain_bits'],[g[docsarr==d].sum() for d in sorted(reg['EVAL_docs'])],rtol=1e-10,atol=1e-8)
new=[r for r in ev if r['unseen_hit']];nw=sorted({r['w'] for r in new});nd=sorted({r['doc'] for r in new})
assert nw==result['unseen_copied_target_words'] and nd==result['unseen_copied_target_docs']
diff=np.array(result['scores']['RGS']['per_doc_gain_bits'])-np.array(result['scores']['GLOBAL']['per_doc_gain_bits']);rng=np.random.default_rng(7701);ci=np.quantile(diff[rng.integers(0,len(diff),(2000,len(diff)))].sum(axis=1),[.025,.975])
assert np.allclose(ci,result['RGS_GLOBAL_doc_CI_bits'])
gates=dict(sample=len(nw)>=20 and len(nd)>=8,overall=all(result['scores']['RGS']['loss_bits']<result['scores'][n]['loss_bits'] for n in ['BASE','FREQ','GLOBAL','COUNT_ROUTE']),unseen_pool=all(result['scores']['RGS']['unseen_pool_gain_bits']>result['scores'][n]['unseen_pool_gain_bits'] for n in ['BASE','FREQ','GLOBAL','COUNT_ROUTE']),doc_CI=ci[0]>0)
assert gates==result['gates']
assert result['status']==('INCONCLUSIVE_TRANSFER_SAMPLE' if not gates['sample'] else 'LIMITED_GAIN_IN_RGS_COPY_SCOPE' if all(gates.values()) else 'NO_GAIN_IN_RGS_COPY_SCOPE')
report=dict(status='PASS',TRAIN_records=len(tr),EVAL_records=len(ev),latent_components_checked=9*(len(tr)+len(ev)),independent_EM_iterations=40,all_model_fits=True,all_scores=True,raw_causality_boundaries=True,finite_mixture_mass_and_prefix_bayes_smoke=read(H/'SMOKE.json')['status'],result_sha256=sha(H/'RESULT.json'),scope='frozen exposed development copy routing; no GLIM geometry ownership/total-cost claim')
(H/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))
