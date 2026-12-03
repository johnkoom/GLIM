"""Independent source counts, candidate search and complete probability audit."""
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter,defaultdict
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[var]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
EOS=0x110000;NH=11172;U=0x110000-0x800+1


def load(name):return json.loads((HERE/name).read_text(encoding='utf8'))
def lines(name):return [json.loads(x) for x in (HERE/name).read_text(encoding='utf8').splitlines()]
def h(y):return 0xAC00<=y<=0xD7A3
def typ(y):return 0 if y<0 else 1 if chr(y).isspace() else 2 if h(y) else 3


def events(rr):
    out=[]
    for r in rr:
        hist=[-1,-1]
        for y in list(map(ord,r['text']))+[EOS]:
            out.append((hist[0],hist[1],y,r['document_id']))
            hist=[hist[1],y]
    return out


def prefix(rr,n):
    documents={}
    for r in rr:documents.setdefault(r['document_id'],[]).append(r)
    used=[];size=0
    for doc in documents.values():
        if size>=n:break
        used+=doc;size+=sum(len(r['text']) for r in doc)
    return used,size


def base_counts(ev):
    g=Counter();groups=[Counter() for _ in range(16)];prev=defaultdict(Counter);pair=defaultdict(Counter)
    for a,b,y,_ in ev:
        g[y]+=1;groups[4*typ(b)+typ(a)][y]+=1;prev[b][y]+=1;pair[(a,b)][y]+=1
    return g,groups,dict(prev),dict(pair)


def priors(counts):
    g,groups,prev,pair=counts;n=sum(g.values())
    ng=[sum(v.values()) for v in groups];npv={k:sum(v.values()) for k,v in prev.items()};npa={k:sum(v.values()) for k,v in pair.items()}
    def p0(y):return (g.get(y,0)+8*(.5/NH if h(y) else .5/(U-NH)))/(n+8)
    def context(a,b,y):
        group=4*typ(b)+typ(a)
        pc=(groups[group].get(y,0)+32*p0(y))/(ng[group]+32)
        p1=(prev.get(b,{}).get(y,0)+16*pc)/(npv.get(b,0)+16)
        return p0(y),p1,pair.get((a,b),{}).get(y,0),npa.get((a,b),0)
    return p0,context


def unpack_model(m):return [dict(rr) for rr in m['counts']]


def branch(m,a,b,codes):
    k=len(m['bits']);inds=m['indices']
    if m['mode']=='SINGLE':
        index=inds[0];letter=a if index<k else b
        return (int(codes[letter-0xAC00])>>m['bits'][index%k])&1
    return 2*((int(codes[a-0xAC00])>>m['bits'][inds[0]])&1)+((int(codes[b-0xAC00])>>m['bits'][inds[1]])&1)


def evaluate(ev,state,books,context,include_grids):
    names=['TOKEN2']+list(state['models'])
    result=np.empty((len(names),len(ev)),dtype=np.float64)
    cal_grid={name:[0.]*6 for name in names[1:]} if include_grids else None
    beta_grid={b:0. for b in (4,16,64)}
    model_counts={name:unpack_model(m) for name,m in state['models'].items()}
    beta=state['beta']
    for j,(a,b,y,_) in enumerate(ev):
        p0,p1,cy,total=context(a,b,y)
        q=(cy+beta*p1)/(total+beta)
        result[0,j]=q
        if include_grids:
            for bb in beta_grid:beta_grid[bb]-=math.log2((cy+bb*p1)/(total+bb))
        for i,name in enumerate(names[1:],1):
            m=state['models'][name]
            if h(a) and h(b):
                arm=name.rsplit('_',1)[0];s=branch(m,a,b,books[arm])
                r=(model_counts[name][s].get(y,0)+32*p0)/(m['totals'][s]+32)
            else:r=p1
            # Algebraically equivalent mixture, independent of candidate.combine.
            result[i,j]=q+m['lam']*beta/(total+beta)*(r-p1)
            if include_grids:
                for z,lam in enumerate((0.,.0625,.125,.25,.5,1.)):
                    cal_grid[name][z]-=math.log2(q+lam*beta/(total+beta)*(r-p1))
    return result,cal_grid,beta_grid


def search(ev,p0,codes,bits):
    e=np.asarray([[a,b,y] for a,b,y,_ in ev if h(a) and h(b)],dtype=np.int64)
    vocab,y=np.unique(e[:,2],return_inverse=True);v=len(vocab)
    u=np.asarray([[(int(codes[a-0xAC00])>>bit)&1 for bit in bits] for a in e[:,0]],dtype=np.int64)
    w=np.asarray([[(int(codes[b-0xAC00])>>bit)&1 for bit in bits] for b in e[:,1]],dtype=np.int64)
    prior=32*np.array([p0(int(yy)) for yy in vocab]);k=len(bits)
    winners={};cells=0
    for mode in ('SINGLE','PAIR'):
        best=float('inf');chosen=None
        choices=[(i,) for i in range(2*k)] if mode=='SINGLE' else [(i,j) for i in range(k) for j in range(k)]
        for inds in choices:
            states=(u[:,inds[0]] if inds[0]<k else w[:,inds[0]-k]) if mode=='SINGLE' else 2*u[:,inds[0]]+w[:,inds[1]]
            count=np.stack([np.bincount(y[states==s],minlength=v) for s in range(2 if mode=='SINGLE' else 4)])
            totals=count.sum(1)
            loss=float(-(count*np.log2(count+prior)).sum()+(totals*np.log2(totals+32)).sum())
            cells+=count.size
            if loss<best-1e-9:
                best=loss;chosen=dict(indices=list(inds),counts=[[[int(yy),int(cc)] for yy,cc in zip(vocab,row) if cc] for row in count],totals=totals.tolist(),train_bits=loss)
        winners[mode]=chosen
    return winners,cells


def main():
    start=time.perf_counter()
    result,lock,manifest,started,common=[load(n) for n in ('RESULT.json','MODEL_LOCK.json','MANIFEST.json','START.json','COMMON_COUNTS.json')]
    rr={s:lines(s+'.jsonl') for s in ('TRAIN','CAL','TEST')}
    docsets=[];parasets=[]
    for s in rr:
        assert hashlib.sha256((HERE/(s+'.jsonl')).read_bytes()).hexdigest()==manifest['splits'][s]['sha256']
        docsets.append({r['document_id'] for r in rr[s]})
        parasets.append({r['text'] for r in rr[s] if r['text'].strip()})
    for i in range(3):
        for j in range(i):assert not docsets[i]&docsets[j] and not parasets[i]&parasets[j]
    olddocs=set();oldparas=set()
    for path,digest in manifest['prior_inputs_sha256'].items():
        source=Path(path);assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
        for line in source.read_text(encoding='utf8').splitlines():
            row=json.loads(line);olddocs.add(row['document_id'])
            if row['text'].strip():oldparas.add(row['text'])
    assert not olddocs&set.union(*docsets) and not oldparas&set.union(*parasets)
    canonical=np.asarray([int(encode_syllable(chr(0xAC00+i)),2) for i in range(NH)],dtype=np.uint64)
    ids=np.arange(NH,dtype=np.uint64);perm=list(range(NH));random.Random(97202).shuffle(perm)
    expected=dict(TRUE58=canonical,JAMO15=((ids//588)<<10)|(((ids//28)%21)<<5)|(ids%28),ID14=ids,SHUFFLE58=canonical[perm])
    with np.load(HERE/'CODEBOOKS.npz') as z:books={name:z[name] for name in expected}
    for name,codes in books.items():
        assert np.array_equal(codes,expected[name]) and len(set(map(int,codes)))==NH
        columns=[];seen=set()
        for bit in range(14 if name=='ID14' else 15 if name=='JAMO15' else 58):
            seq=bytes((int(code)>>bit)&1 for code in codes)
            if len(set(seq))==1 or seq in seen:continue
            seen.add(seq);columns.append(bit)
        assert columns==lock['columns'][name]
    ce,te=events(rr['CAL']),events(rr['TEST'])
    raw=np.array([y!=EOS for a,b,y,doc in te]);docnames=result['test_documents']
    dix=np.array([docnames.index(row[3]) for row in te]);nraw=int(raw.sum())
    rng=np.random.default_rng(97203);resamples=rng.integers(0,len(docnames),size=(2000,len(docnames)))
    docchars=np.bincount(dix[raw],minlength=len(docnames))
    cells=probchecked=0;maxprob=maxbits=maxnorm=0.
    with np.load(HERE/'TEST_PROBABILITIES.npz') as saved:
        for row in result['scales']:
            target=row['target'];used,size=prefix(rr['TRAIN'],target);ev=events(used)
            state=lock['scales'][str(target)]
            assert size==state['actual_train_chars']
            counts=base_counts(ev);g,groups,prev,pair=counts;p0,context=priors(counts)
            obj=dict(n=len(ev),global_counts=sorted(g.items()),groups=[sorted(x.items()) for x in groups],
                     prev=[[p,sorted(x.items())] for p,x in sorted(prev.items())],
                     pair=[[a,b,sorted(x.items())] for (a,b),x in sorted(pair.items())])
            assert json.loads(json.dumps(obj))==common[str(target)]
            for arm in books:
                winners,nn=search(ev,p0,books[arm],lock['columns'][arm]);cells+=nn
                for mode,winner in winners.items():
                    m=state['models'][arm+'_'+mode]
                    assert winner['indices']==m['indices'] and winner['counts']==m['counts'] and winner['totals']==m['totals']
                    assert abs(winner['train_bits']-m['train_bits'])<1e-7
                    # Fixed selected condition: two shards add to the same complete-character counts.
                    shard=[Counter() for _ in m['totals']]
                    for half in (ev[:len(ev)//2],ev[len(ev)//2:]):
                        part=[Counter() for _ in m['totals']]
                        for a,b,y,_ in half:
                            if h(a) and h(b):part[branch(m,a,b,books[arm])][y]+=1
                        for s,pp in enumerate(part):shard[s].update(pp)
                    assert [dict(x) for x in shard]==[dict(x) for x in m['counts']]
            cp,grids,beta_grid=evaluate(ce,state,books,context,True)
            assert min(beta_grid,key=beta_grid.get)==state['beta']
            for name,values in grids.items():
                m=state['models'][name]
                assert (0.,.0625,.125,.25,.5,1.)[min(range(6),key=lambda i:values[i])]==m['lam']
                maxbits=max(maxbits,max(abs(x-y) for x,y in zip(values,m['cal_bits'])))
            tp,_,_=evaluate(te,state,books,context,False)
            maxprob=max(maxprob,float(np.max(np.abs(tp-saved[str(target)]))))
            probchecked+=cp.size+tp.size
            bb=-np.log2(tp)
            for i,name in enumerate(result['names']):
                maxbits=max(maxbits,abs(float(bb[i,raw].sum())-row['scores'][name]['raw_bits']),
                            abs(float(bb[i,~raw].sum())-row['scores'][name]['eos_bits']))
            db=np.stack([np.bincount(dix[raw],weights=x[raw],minlength=len(docnames)) for x in bb])
            maxbits=max(maxbits,float(np.max(np.abs(db-np.array(row['doc_raw_bits'])))))
            ti=result['names'].index('TRUE58_PAIR')
            for other,cmp in row['true_pair_comparisons'].items():
                diff=db[result['names'].index(other)]-db[ti]
                boot=diff[resamples].sum(1)/docchars[resamples].sum(1)
                assert abs(float(diff.sum()/nraw)-cmp['gain_bpc'])<1e-10
                assert np.max(np.abs(np.quantile(boot,[.025,.975])-cmp['ci95']))<1e-10
            # Full Unicode normalization: explicitly sum observed outputs and add two unseen classes.
            observed=list(g);uh=next(y for y in range(0xAC00,0xD7A4) if y not in g)
            uo=next(y for y in range(128) if y not in g)
            contexts=list(dict.fromkeys((a,b) for a,b,y,doc in te))[:4]
            contexts+=list(dict.fromkeys((a,b) for a,b,y,doc in te if h(a) and h(b)))[:4]
            for a,b in contexts:
                checks=[(a,b,y,'norm') for y in observed+[uh,uo]]
                pp,_,_=evaluate(checks,state,books,context,False)
                unseenh=NH-sum(h(y) for y in observed);unseeno=U-NH-sum(not h(y) for y in observed)
                mass=pp[:,:-2].sum(1)+unseenh*pp[:,-2]+unseeno*pp[:,-1]
                maxnorm=max(maxnorm,float(np.max(np.abs(mass-1))))
    assert maxprob<1e-12 and maxbits<1e-7 and maxnorm<1e-12
    for path,digest in started['protected'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    for name,digest in started['code'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((HERE/'MODEL_LOCK.json').read_bytes()).hexdigest()==result['model_lock_sha256']
    out=dict(status='PASS',candidate_histogram_cells_recomputed=cells,probability_values_checked=probchecked,
             max_probability_error=maxprob,max_total_bits_error=maxbits,max_full_unicode_mass_error=maxnorm,
             protected_hashes_unchanged=True,training_module_imported=False,exact_split_and_previous_overlap=0,
             elapsed_internal_seconds=time.perf_counter()-start)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
    print(json.dumps(out))


if __name__=='__main__':main()
