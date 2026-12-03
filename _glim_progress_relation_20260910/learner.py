"""Two-fold selection by final predictive loss above a smoothed baseline."""
from collections import Counter
import base as b
np=b.np
CONFIGS=[dict(beta=beta,rho=rho,kind=kind) for beta in (4,16,64) for rho in b.LAMBDAS
         for kind in (('P0',) if rho==0 else ('P0','PHH'))]


def pooled(ev):return Counter(map(int,ev[b.eligible(ev),2]))


def backoff(ev,parts,pool,cfg):
    bb=parts[2].copy();mask=b.eligible(ev)
    if cfg['rho']==0:return bb
    rr=parts[0].copy()
    if cfg['kind']=='PHH':
        cy=np.asarray([pool.get(int(y),0) for y in ev[:,2]],dtype=np.float64)
        rr=(cy+32*parts[0])/(sum(pool.values())+32)
    bb[mask]=(1-cfg['rho'])*parts[2,mask]+cfg['rho']*rr[mask]
    return bb


def probability(parts,bb,cfg):return (parts[3]+cfg['beta']*bb)/(parts[4]+cfg['beta'])


def choose_config(sets):
    losses=[];best=float('inf');winner=0
    for i,cfg in enumerate(CONFIGS):
        loss=sum(b.bits_loss(probability(parts,backoff(ev,parts,pool,cfg),cfg)) for ev,parts,pool in sets)
        losses.append(loss)
        if loss<best-1e-9:best=loss;winner=i
    weak=[i for i,cfg in enumerate(CONFIGS) if cfg['rho']==0]
    wi=weak[0]
    for i in weak[1:]:
        if losses[i]<losses[wi]-1e-9:wi=i
    return dict(config=CONFIGS[winner],index=winner,bits=losses,weak_config=CONFIGS[wi])


def folds(rr):
    docs=list(dict.fromkeys(row['document_id'] for row in rr))
    assert len(docs)>=2
    side={doc:i%2 for i,doc in enumerate(docs)}
    out=[]
    for validation_side in (0,1):
        fit=[row for row in rr if side[row['document_id']]!=validation_side]
        val=[row for row in rr if side[row['document_id']]==validation_side]
        fe,_,_=b.events(fit);ve,_,_=b.events(val)
        assert b.eligible(fe).any() and b.eligible(ve).any()
        model=b.Base(fe)
        out.append(dict(fit=fe,val=ve,base=model,parts=model.parts(ve),pool=pooled(fe)))
    return out,side


def proposal(foldsets,cfg,codes,bits):
    buffers=[];k=len(bits);shift=np.asarray(bits,dtype=np.uint64)
    baseline_bits=0.
    for f in foldsets:
        fe=f['fit'][b.eligible(f['fit'])];mask=b.eligible(f['val']);ve=f['val'][mask]
        vocab,labels=np.unique(fe[:,2],return_inverse=True)
        vi=np.searchsorted(vocab,ve[:,2]);bounded=np.minimum(vi,len(vocab)-1)
        known=(vi<len(vocab))&(vocab[bounded]==ve[:,2])
        u=((codes[fe[:,0]-0xAC00,None]>>shift)&1).astype(np.int64)
        v=((codes[fe[:,1]-0xAC00,None]>>shift)&1).astype(np.int64)
        vu=((codes[ve[:,0]-0xAC00,None]>>shift)&1).astype(np.int64)
        vv=((codes[ve[:,1]-0xAC00,None]>>shift)&1).astype(np.int64)
        parts=f['parts'][:,mask]
        bb=backoff(f['val'],f['parts'],f['pool'],cfg)[mask]
        q=probability(parts,bb,cfg);baseline_bits+=b.bits_loss(q)
        buffers.append((u,v,vu,vv,labels,bounded,known,len(vocab),parts,bb,q))
    winners={}
    for mode in ('SINGLE','PAIR'):
        best={'RESIDUAL':float('inf'),'EXPERT':float('inf')};chosen={}
        options=((i,) for i in range(2*k)) if mode=='SINGLE' else ((i,j) for i in range(k) for j in range(k))
        for inds in options:
            residual=expert=0.
            for u,v,vu,vv,labels,vi,known,V,parts,bb,q in buffers:
                if mode=='SINGLE':
                    i=inds[0];state=u[:,i] if i<k else v[:,i-k];query=vu[:,i] if i<k else vv[:,i-k]
                    branches=2
                else:
                    i,j=inds;state=2*u[:,i]+v[:,j];query=2*vu[:,i]+vv[:,j];branches=4
                counts=np.bincount(state*V+labels,minlength=branches*V).reshape(branches,V)
                cy=counts[query,vi]*known
                r=(cy+32*parts[0])/(counts.sum(1)[query]+32)
                p=q+.25*cfg['beta']/(parts[4]+cfg['beta'])*(r-bb)
                residual+=b.bits_loss(p);expert+=b.bits_loss(r)
            for name,score in (('RESIDUAL',residual),('EXPERT',expert)):
                if score<best[name]-1e-9:best[name]=score;chosen[name]=list(inds)
        winners[mode]={name:dict(indices=chosen[name],oof_bits=best[name],
                                 oof_baseline_eligible_bits=baseline_bits,
                                 candidates=2*k if mode=='SINGLE' else k*k) for name in best}
    return winners


def refit(ev,codes,bits,mode,choice):
    ee=ev[b.eligible(ev)];inds=choice['indices'];k=len(bits)
    if mode=='SINGLE':
        i=inds[0];position=0 if i<k else 1
        states=((codes[ee[:,position]-0xAC00]>>bits[i%k])&1).astype(np.int64);branches=2
    else:
        states=(2*((codes[ee[:,0]-0xAC00]>>bits[inds[0]])&1)+((codes[ee[:,1]-0xAC00]>>bits[inds[1]])&1)).astype(np.int64);branches=4
    counts=[Counter(map(int,ee[states==s,2])) for s in range(branches)]
    return dict(mode=mode,indices=inds,bits=bits,counts=[sorted(x.items()) for x in counts],
                totals=[sum(x.values()) for x in counts],selection=choice)


def predict(ev,parts,pool,cfg,model,codes,eta):
    bb=backoff(ev,parts,pool,cfg);q=probability(parts,bb,cfg)
    r=b.expert(model,ev,codes,parts[0],parts[2])
    # Both r and bb equal P1 outside HH, so the modification is confined to HH contexts.
    return q+eta*cfg['beta']/(parts[4]+cfg['beta'])*(r-bb)
