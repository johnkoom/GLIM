"""Independent two-fold loss search and complete prediction audit.

Uses only copied independent Counter/probability helpers from the prior audit.
Never imports base.py, learner.py or run.py from this experiment.
"""
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
import reference as r
np=r.np
HERE=Path(__file__).resolve().parent
CONFIGS=[dict(beta=b,rho=p,kind=k) for b in (4,16,64) for p in (0.,.0625,.125,.25,.5,1.) for k in (('P0',) if p==0 else ('P0','PHH'))]
ETAS=(0.,.0625,.125,.25,.5,1.)


def arrays(ev,counts):
    p0,context=r.priors(counts)
    parts=np.asarray([context(a,b,y) for a,b,y,d in ev],dtype=np.float64).T
    mask=np.array([r.h(a) and r.h(b) for a,b,y,d in ev])
    return parts,mask


def bg(ev,parts,mask,pool,cfg):
    bb=parts[1].copy()
    if cfg['rho']:
        extra=parts[0] if cfg['kind']=='P0' else (np.array([pool.get(y,0) for a,b,y,d in ev])+32*parts[0])/(sum(pool.values())+32)
        bb[mask]=(1-cfg['rho'])*parts[1,mask]+cfg['rho']*extra[mask]
    return bb


def config_scores(sets):
    out=[]
    for cfg in CONFIGS:
        loss=0.
        for ev,parts,mask,pool in sets:
            bb=bg(ev,parts,mask,pool,cfg)
            pp=(parts[2]+cfg['beta']*bb)/(parts[3]+cfg['beta'])
            loss-=float(np.log2(pp).sum())
        out.append(loss)
    return out


def minimum(values,indices=None):
    choices=range(len(values)) if indices is None else indices
    winner=None
    for i in choices:
        if winner is None or values[i]<values[winner]-1e-9:winner=i
    return winner


def candidate_search(folds,cfg,codes,bits):
    data=[];k=len(bits)
    for fe,ve,counts,parts,mask,pool in folds:
        fit=[(a,b,y) for a,b,y,d in fe if r.h(a) and r.h(b)]
        val=[(a,b,y) for a,b,y,d in ve if r.h(a) and r.h(b)]
        vocabulary=sorted({row[2] for row in fit+val});vid={y:i for i,y in enumerate(vocabulary)}
        labels=np.array([vid[y] for a,b,y in fit]);queries=np.array([vid[y] for a,b,y in val]);V=len(vid)
        def features(rows,pos):
            return np.array([[(int(codes[row[pos]-0xAC00])>>bit)&1 for bit in bits] for row in rows],dtype=np.int64)
        u,v,qu,qv=features(fit,0),features(fit,1),features(val,0),features(val,1)
        bb=bg(ve,parts,mask,pool,cfg)[mask]
        data.append((u,v,qu,qv,labels,queries,V,parts[:,mask],bb))
    result={};cells=0
    for mode in ('SINGLE','PAIR'):
        best={'RESIDUAL':float('inf'),'EXPERT':float('inf')};winners={}
        options=[(i,) for i in range(2*k)] if mode=='SINGLE' else [(i,j) for i in range(k) for j in range(k)]
        for inds in options:
            vals={'RESIDUAL':0.,'EXPERT':0.}
            for u,v,qu,qv,y,qy,V,pp,bb in data:
                if mode=='SINGLE':
                    i=inds[0];s=u[:,i] if i<k else v[:,i-k];qs=qu[:,i] if i<k else qv[:,i-k];nc=2
                else:
                    i,j=inds;s=u[:,i]*2+v[:,j];qs=qu[:,i]*2+qv[:,j];nc=4
                hist=np.stack([np.bincount(y[s==state],minlength=V) for state in range(nc)])
                cells+=hist.size
                rp=(hist[qs,qy]+32*pp[0])/(hist.sum(1)[qs]+32)
                final=(pp[2]+cfg['beta']*(.75*bb+.25*rp))/(pp[3]+cfg['beta'])
                vals['RESIDUAL']-=float(np.log2(final).sum());vals['EXPERT']-=float(np.log2(rp).sum())
            for objective in vals:
                if vals[objective]<best[objective]-1e-9:best[objective]=vals[objective];winners[objective]=list(inds)
        result[mode]={obj:dict(indices=winners[obj],oof_bits=best[obj]) for obj in best}
    return result,cells


def score_models(ev,counts,pool,state,books):
    parts,mask=arrays(ev,counts);cfg=state['final_baseline']['config'];beta=cfg['beta']
    bb=bg(ev,parts,mask,pool,cfg);strong=(parts[2]+beta*bb)/(parts[3]+beta)
    weakbeta=state['final_baseline']['weak_config']['beta'];weak=(parts[2]+weakbeta*parts[1])/(parts[3]+weakbeta)
    outputs=[weak,strong];grids={}
    for name,m in state['models'].items():
        cc=[dict(x) for x in m['counts']];rp=parts[1].copy()
        for i,(a,b,y,doc) in enumerate(ev):
            if mask[i]:
                s=r.branch(m,a,b,books[m['arm']]);rp[i]=(cc[s].get(y,0)+32*parts[0,i])/(m['totals'][s]+32)
        expert_final=(parts[2]+beta*rp)/(parts[3]+beta)
        choices=[(1-eta)*strong+eta*expert_final for eta in ETAS]
        grids[name]=[-float(np.log2(p).sum()) for p in choices]
        outputs.append(choices[ETAS.index(m['eta'])])
    return np.stack(outputs),grids,(parts,mask)


def main():
    start=time.perf_counter();lock=r.load('MODEL_LOCK.json');result=r.load('RESULT.json');manifest=r.load('MANIFEST.json');started=r.load('START.json');common=r.load('COMMON_COUNTS.json')
    rows={s:r.lines(s+'.jsonl') for s in ('TRAIN','CAL','TEST')};docsets=[];parasets=[]
    for split,rr in rows.items():
        assert hashlib.sha256((HERE/(split+'.jsonl')).read_bytes()).hexdigest()==manifest['splits'][split]['sha256']
        docsets.append({x['document_id'] for x in rr});parasets.append({x['text'] for x in rr if x['text'].strip()})
    for i in range(3):
        for j in range(i):assert not docsets[i]&docsets[j] and not parasets[i]&parasets[j]
    olddocs=set();oldparas=set()
    for path,digest in manifest['prior_inputs_sha256'].items():
        p=Path(path);assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        for line in p.read_text(encoding='utf8').splitlines():
            row=json.loads(line);olddocs.add(row['document_id'])
            if row['text'].strip():oldparas.add(row['text'])
    assert not olddocs&set.union(*docsets) and not oldparas&set.union(*parasets)
    canonical=np.asarray([int(r.encode_syllable(chr(0xAC00+i)),2) for i in range(r.NH)],dtype=np.uint64)
    ids=np.arange(r.NH,dtype=np.uint64);perm=list(range(r.NH));random.Random(97302).shuffle(perm)
    expected=dict(TRUE58=canonical,SHUFFLE58=canonical[perm],JAMO15=((ids//588)<<10)|(((ids//28)%21)<<5)|(ids%28),ID14=ids)
    with np.load(HERE/'CODEBOOKS.npz') as z:books={name:z[name] for name in lock['columns']}
    for name,codes in books.items():
        assert np.array_equal(codes,expected[name]) and len(set(map(int,codes)))==r.NH
        cols=[];seen=set()
        for bit in range(14 if name=='ID14' else 15 if name=='JAMO15' else 58):
            sig=bytes((int(code)>>bit)&1 for code in codes)
            if len(set(sig))==1 or sig in seen:continue
            cols.append(bit);seen.add(sig)
        assert cols==lock['columns'][name]
    ce,te=r.events(rows['CAL']),r.events(rows['TEST']);raw=np.array([y!=r.EOS for a,b,y,d in te]);docs=result['test_documents'];di=np.array([docs.index(d) for a,b,y,d in te]);docchars=np.bincount(di[raw],minlength=len(docs))
    samples=np.random.default_rng(97303).integers(0,len(docs),size=(2000,len(docs)))
    cells=probs_checked=0;maxprob=maxbits=maxmass=0.
    with np.load(HERE/'TEST_PROBABILITIES.npz') as stored:
        for row in result['scales']:
            target=row['target'];state=lock['scales'][str(target)];rr,size=r.prefix(rows['TRAIN'],target);ev=r.events(rr)
            order=list(dict.fromkeys(x['document_id'] for x in rr));sides={doc:i%2 for i,doc in enumerate(order)}
            assert sides==state['folds'] and size==state['actual_train_chars']
            foldsets=[]
            for val_side in (0,1):
                fr=[x for x in rr if sides[x['document_id']]!=val_side];vr=[x for x in rr if sides[x['document_id']]==val_side]
                assert not {x['document_id'] for x in fr}&{x['document_id'] for x in vr}
                fe,ve=r.events(fr),r.events(vr);cnt=r.base_counts(fe);parts,mask=arrays(ve,cnt)
                pool=Counter(y for a,b,y,d in fe if r.h(a) and r.h(b));foldsets.append((fe,ve,cnt,parts,mask,pool))
            cs=config_scores([(ve,p,m,pool) for fe,ve,cnt,p,m,pool in foldsets]);sel=minimum(cs)
            assert sel==state['oof_baseline']['index'] and CONFIGS[sel]==state['oof_baseline']['config']
            maxbits=max(maxbits,max(abs(x-y) for x,y in zip(cs,state['oof_baseline']['bits'])))
            for arm in books:
                winners,nn=candidate_search(foldsets,CONFIGS[sel],books[arm],lock['columns'][arm]);cells+=nn
                for mode in winners:
                    for obj,w in winners[mode].items():
                        other=state['proposals'][arm][mode][obj]
                        assert w['indices']==other['indices'], (target,arm,mode,obj,w,other)
                        maxbits=max(maxbits,abs(w['oof_bits']-other['oof_bits']))
            del foldsets
            counts=r.base_counts(ev);g,groups,prev,pair=counts;pool=Counter(y for a,b,y,d in ev if r.h(a) and r.h(b))
            obj=dict(n=len(ev),global_counts=sorted(g.items()),groups=[sorted(x.items()) for x in groups],prev=[[p,sorted(x.items())] for p,x in sorted(prev.items())],pair=[[a,b,sorted(x.items())] for (a,b),x in sorted(pair.items())])
            assert json.loads(json.dumps(dict(base=obj,pool=sorted(pool.items()))))==common[str(target)]
            for name,m in state['models'].items():
                branch_counts=[Counter() for _ in m['totals']]
                for half in (ev[:len(ev)//2],ev[len(ev)//2:]):
                    local=[Counter() for _ in m['totals']]
                    for a,b,y,doc in half:
                        if r.h(a) and r.h(b):local[r.branch(m,a,b,books[m['arm']])][y]+=1
                    for i,cnt in enumerate(local):branch_counts[i].update(cnt)
                assert [dict(x) for x in branch_counts]==[dict(x) for x in m['counts']]
                assert [sum(x.values()) for x in branch_counts]==m['totals']
            cp,grids,(parts,mask)=score_models(ce,counts,pool,state,books)
            cs=config_scores([(ce,parts,mask,pool)]);sel=minimum(cs)
            assert sel==state['final_baseline']['index']
            assert CONFIGS[minimum(cs,[i for i,cfg in enumerate(CONFIGS) if cfg['rho']==0])]==state['final_baseline']['weak_config']
            maxbits=max(maxbits,max(abs(x-y) for x,y in zip(cs,state['final_baseline']['bits'])))
            for name,losses in grids.items():
                m=state['models'][name];assert ETAS[minimum(losses)]==m['eta']
                maxbits=max(maxbits,max(abs(x-y) for x,y in zip(losses,m['cal_bits'])))
            tp,_,_=score_models(te,counts,pool,state,books);probs_checked+=tp.size+cp.size
            maxprob=max(maxprob,float(np.max(np.abs(tp-stored[str(target)]))))
            bb=-np.log2(tp);db=np.stack([np.bincount(di[raw],weights=x[raw],minlength=len(docs)) for x in bb])
            for i,name in enumerate(result['names']):
                maxbits=max(maxbits,abs(float(bb[i,raw].sum())-row['scores'][name]['raw_bits']),abs(float(bb[i,~raw].sum())-row['scores'][name]['eos_bits']))
            maxbits=max(maxbits,float(np.max(np.abs(db-np.array(row['doc_raw_bits'])))))
            ti=result['names'].index('TRUE58_RESIDUAL_PAIR')
            for other,cmp in row['comparisons'].items():
                diff=db[result['names'].index(other)]-db[ti];boot=diff[samples].sum(1)/docchars[samples].sum(1)
                assert abs(float(diff.sum()/raw.sum())-cmp['gain_bpc'])<1e-10
                assert np.max(np.abs(np.quantile(boot,[.025,.975])-cmp['ci95']))<1e-10
            observed=list(g);uh=next(y for y in range(0xAC00,0xD7A4) if y not in g);uo=next(y for y in range(128) if y not in g)
            contexts=list(dict.fromkeys((a,b) for a,b,y,d in te))[:3]+list(dict.fromkeys((a,b) for a,b,y,d in te if r.h(a) and r.h(b)))[:3]
            for a,b in contexts:
                q,_,_=score_models([(a,b,y,'norm') for y in observed+[uh,uo]],counts,pool,state,books)
                nh=r.NH-sum(r.h(y) for y in observed);no=r.U-r.NH-sum(not r.h(y) for y in observed)
                mass=q[:,:-2].sum(1)+nh*q[:,-2]+no*q[:,-1];maxmass=max(maxmass,float(np.max(np.abs(mass-1))))
            print(target,'independent audit passed',flush=True)
    assert maxprob<1e-12 and maxbits<1e-7 and maxmass<1e-12
    for path,digest in started['protected'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    for name,digest in started['code'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((HERE/'MODEL_LOCK.json').read_bytes()).hexdigest()==result['model_lock_sha256']
    out=dict(status='PASS',candidate_histogram_cells_recomputed=cells,probability_values_checked=probs_checked,
             max_probability_error=maxprob,max_total_bits_error=maxbits,max_full_unicode_mass_error=maxmass,
             fold_document_overlap=0,exact_split_and_specified_prior_overlap=0,training_modules_imported=False,
             protected_hashes_unchanged=True,elapsed_internal_seconds=time.perf_counter()-start)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
    print(json.dumps(out))


if __name__=='__main__':main()
