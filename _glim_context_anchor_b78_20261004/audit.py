"""Independent raw chunk chronology, sparse feature compilation and TRAIN replay."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,re
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_binding_partition_b77_20261004'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(H/'LOCK.json')
for n,v in lock['inputs'].items():assert sha(ROOT/n)==v
for n,v in lock['code'].items():assert sha(H/n)==v
freeze=read(H/'TRAIN_FREEZE.json')
for n,v in freeze['files'].items():assert sha(H/n)==v
assert freeze['EVAL_semantic_content_not_used'] and freeze['TRAIN_source_records_sha256']==sha(OLD/'TRAIN_RECORDS.json')
oldclose=read(OLD/'CLOSURE.json')
# The reused baseline's independent audit itself must still be the frozen one.
assert read(OLD/'AUDIT.json')['status']=='PASS'
reg=read(ROOT/'_glim_natural_transport_b71_20261003/REGISTRY.json');raw={}
with (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').open(encoding='utf8') as f:
    for i,line in enumerate(f):
        if i in reg['TRAIN_docs'] or i in reg['EVAL_docs']:raw[i]=json.loads(line)
def raw_anchors(ids,stored):
    out=[];rows=[];symbols=0
    for doc in sorted(ids):
        text='\n'.join(raw[doc]['forms']);symbols+=len(text)+1;pieces=re.split(r'(\s)',text);chunks=pieces[::2];source_indices=[];pos=0
        for k,word in enumerate(chunks):
            inds=source_indices[-8:][::-1];sources=[chunks[j] for j in inds]
            anchors=[chunks[j+1] if j+1<k else None for j in inds]
            out.append(dict(doc=doc,pos=pos,query=chunks[k-1] if k else None,anchors=anchors,source_words=sources))
            rows.append((doc,pos,word,sources));pos+=len(word)+(1 if k+1<len(chunks) else 0)
            if re.fullmatch('[가-힣]+',word):source_indices.append(k)
        assert pos==len(text)
    assert len(rows)==len(stored)
    for (doc,pos,w,sources),s in zip(rows,stored):assert (doc,pos,w,sources)==(s['doc'],s['pos'],s['w'],s['sources'])
    return out,symbols
tr=read(OLD/'TRAIN_RECORDS.json');ev=read(OLD/'EVAL_RECORDS.json')
counts=Counter(r['w'] for r in tr if re.fullmatch('[가-힣]+',r['w']));lex=sorted(counts,key=lambda w:(-counts[w],w))[:64];savedlex=read(H/'LEXICON.json')
assert lex==savedlex['words'] and {w:counts[w] for w in lex}==savedlex['counts']
lookup={w:i+1 for i,w in enumerate(lex)}
def descriptors(rows,records):
    code=lambda w:66 if w is None else 65 if w=='' else lookup.get(w,0)
    q=np.array([code(r['query']) for r in rows]);a=np.zeros((len(rows),8),dtype=np.int32);valid=np.array([r['valid'] for r in records])
    for i,r in enumerate(rows):a[i,:len(r['anchors'])]=[code(w) for w in r['anchors']]
    return q,a,valid
train_anchor,train_symbols=raw_anchors(reg['TRAIN_docs'],tr);eval_anchor,eval_symbols=raw_anchors(reg['EVAL_docs'],ev)
assert train_anchor==read(H/'TRAIN_ANCHORS.json') and eval_anchor==read(H/'EVAL_ANCHORS.json') and eval_symbols==40088
q,a,v=descriptors(train_anchor,tr);eq,ea,evv=descriptors(eval_anchor,ev)
def reverse_anchors(a,v):
    out=a.copy()
    for i in range(len(a)):
        n=int(v[i].sum());out[i,:n]=a[i,np.arange(n-1,-1,-1)]
    return out
N=67;QS=603;AS=603;JS=670;SIZE=5159
def features(q,a,v,kind):
    if kind=='SHUFFLE_BIND':a=reverse_anchors(a,v);kind='BOUND'
    terms=1 if kind in ('QUERY_ONLY','ANCHOR_ONLY') else 2 if kind=='ADDITIVE' else 17 if kind=='UNBOUND' else 3
    ix=np.zeros((len(q),9,terms),dtype=np.int32);val=np.zeros_like(ix,dtype=float)
    if kind!='ANCHOR_ONLY':ix[:,:,0]=q[:,None]*9+np.arange(9);val[:,:,0]=1
    if kind=='QUERY_ONLY':return ix,val
    slot=0 if kind=='ANCHOR_ONLY' else 1
    if kind!='UNBOUND':
        ix[:,1:,slot]=AS+a;val[:,1:,slot]=v
        if kind=='BOUND':ix[:,1:,2]=JS+q[:,None]*N+a;val[:,1:,2]=v
    else:
        n=np.maximum(v.sum(axis=1),1)
        for j in range(8):
            ix[:,1:,1+j]=(AS+a[:,j])[:,None];val[:,1:,1+j]=v*v[:,j,None]/n[:,None]
            ix[:,1:,9+j]=(JS+q*N+a[:,j])[:,None];val[:,1:,9+j]=v*v[:,j,None]/n[:,None]
    return ix,val
def estep(beta,F,prior,L):
    ix,val=F;z=(beta[ix]*val).sum(axis=2)+np.log(prior);z-=z.max(axis=1,keepdims=True);theta=np.exp(z);theta/=theta.sum(axis=1,keepdims=True)
    top=L.max(axis=1);like=np.exp(L-top[:,None]);weighted=like*theta;total=weighted.sum(axis=1)
    return theta,weighted/total[:,None],top+np.log(total)
def ref_fit(F,prior,L):
    beta=np.zeros(SIZE);traces=[];ix,val=F
    for it in range(40):
        theta,post,ll=estep(beta,F,prior,L);obj=float(ll.sum()-2*np.dot(beta,beta))
        g=np.bincount(ix.ravel(),weights=((post-theta)[:,:,None]*val).ravel(),minlength=SIZE)-4*beta
        h=np.bincount(ix.ravel(),weights=((theta*(1-theta))[:,:,None]*val).ravel(),minlength=SIZE)
        move=np.clip(g/(h+4),-.5,.5);ok=False
        for exponent in range(8):
            trial=beta+move/(2**exponent);matrix=trial[JS:].reshape(N,N)
            # Independent projection via an explicit centering matrix.
            center=np.eye(N)-np.ones((N,N))/N;trial[JS:]=(center@matrix@center).ravel()
            _,_,nl=estep(trial,F,prior,L);new=float(nl.sum()-2*np.dot(trial,trial))
            if new>=obj-1e-9:beta=trial;ok=True;break
        traces.append((obj,new if ok else obj,ok,2**(-exponent) if ok else 0))
    return beta,traces
with np.load(H/'MODELS.npz') as z:models={k:z[k] for k in z.files}
prior=np.array(next(x['global'] for x in read(OLD/'MODEL.json') if x['kind']=='GLOBAL'));assert np.array_equal(prior,models['prior'])
with np.load(OLD/'TRAIN_L.npz') as z:L=z['L']
with np.load(OLD/'EVAL_L.npz') as z:EL=z['L']
trace=read(H/'FIT_TRACES.json');fit_max={};pred={};theta={}
with np.load(OLD/'PREDICTIONS.npz') as z:
    for kind in ['BASE','GLOBAL','COUNT_ROUTE']:pred[kind]=z[kind]
for kind in ['QUERY_ONLY','ANCHOR_ONLY','ADDITIVE','UNBOUND','BOUND','SHUFFLE_BIND']:
    F=features(q,a,v,kind);beta,replayed=ref_fit(F,prior,L);fit_max[kind]=float(np.max(np.abs(beta-models[kind])))
    assert np.allclose(beta,models[kind],rtol=1e-8,atol=1e-8),(kind,fit_max[kind])
    for r,s in zip(replayed,trace[kind]):
        assert np.allclose(r[:2],[s['objective'],s['new_objective']],rtol=1e-11,atol=1e-7) and r[2:]==(s['accepted'],s['step_scale'])
    F=features(eq,ea,evv,kind);theta[kind],_,pred[kind]=estep(models[kind],F,prior,EL)
theta['BOUND_SWAP'],_,pred['BOUND_SWAP']=estep(models['BOUND'],features(eq,reverse_anchors(ea,evv),evv,'BOUND'),prior,EL)
def mixdiagnostic(total,within):
    mass=(total[:,1:]*evv).sum(axis=1);weights=within[:,1:]*evv;den=weights.sum(axis=1)
    out=np.zeros_like(total);out[:,0]=total[:,0]+(total[:,1:]*(~evv)).sum(axis=1)
    out[:,1:]=weights*np.divide(mass,den,out=np.zeros_like(mass),where=den>0)[:,None]
    assert np.allclose(out.sum(axis=1),1)
    top=EL.max(axis=1);ll=top+np.log((np.exp(EL-top[:,None])*out).sum(axis=1));return out,ll
theta['SELECT_ONLY'],pred['SELECT_ONLY']=mixdiagnostic(theta['ADDITIVE'],theta['BOUND']);theta['GATE_ONLY'],pred['GATE_ONLY']=mixdiagnostic(theta['BOUND'],theta['ADDITIVE'])
with np.load(H/'PREDICTIONS.npz') as z:
    for k,ll in pred.items():assert np.allclose(ll,z[k],rtol=1e-12,atol=1e-10),k
with np.load(H/'EVAL_THETA.npz') as z:
    for k,t in theta.items():assert np.allclose(t,z[k],rtol=1e-12,atol=1e-12),k
result=read(H/'RESULT.json');d=np.array([r['doc'] for r in ev]);docs=sorted(set(d));hits=np.array([any(r['hit']) for r in ev]);unseen=np.array([r['unseen_pool'] for r in ev]);newhit=np.array([r['unseen_hit'] for r in ev]);log2=math.log(2)
for k,ll in pred.items():
    s=result['scores'][k];gain=(ll-pred['GLOBAL'])/log2
    values=dict(loss_bits=-ll.sum()/log2,BPC=-ll.sum()/log2/eval_symbols,gain_bits_vs_GLOBAL=gain.sum(),unseen_pool_gain_bits_vs_GLOBAL=gain[unseen].sum(),positive_gain_bits_vs_GLOBAL=gain[hits].sum(),negative_gain_bits_vs_GLOBAL=gain[~hits].sum(),unseen_hit_gain_bits_vs_GLOBAL=gain[newhit].sum())
    for key,value in values.items():assert math.isclose(float(value),s[key],rel_tol=1e-9,abs_tol=1e-8),(k,key)
    assert np.allclose(s['per_doc_gain_bits_vs_GLOBAL'],[gain[d==di].sum() for di in docs],rtol=1e-9,atol=1e-8)
gain=(pred['BOUND']-pred['ADDITIVE'])/log2;docgain=np.array([gain[d==di].sum() for di in docs]);rng=np.random.default_rng(7801);ci=np.quantile(docgain[rng.integers(0,len(docs),(2000,len(docs)))].sum(axis=1),[.025,.975]);assert np.allclose(ci,result['BOUND_ADDITIVE_doc_CI_bits'],rtol=1e-9,atol=1e-8)
newwords={r['w'] for r in ev if r['unseen_hit']};newdocs={r['doc'] for r in ev if r['unseen_hit']};assert len(newwords)==result['unseen_copy_word_types'] and len(newdocs)==result['unseen_copy_docs']
compare=['GLOBAL','COUNT_ROUTE','QUERY_ONLY','ANCHOR_ONLY','ADDITIVE','UNBOUND','SHUFFLE_BIND','BOUND_SWAP'];s=result['scores']
gates=dict(sample=len(newwords)>=20 and len(newdocs)>=8,whole=all(s['BOUND']['loss_bits']<s[k]['loss_bits'] for k in compare),unseen_pool=all(s['BOUND']['unseen_pool_gain_bits_vs_GLOBAL']>s[k]['unseen_pool_gain_bits_vs_GLOBAL'] for k in compare),doc_CI=ci[0]>0,source_choice=s['SELECT_ONLY']['loss_bits']<s['ADDITIVE']['loss_bits'])
assert gates==result['gates'];assert result['status']==('INCONCLUSIVE_SAMPLE' if not gates['sample'] else 'LIMITED_BOUND_GAIN' if all(gates.values()) else 'NO_GAIN_IN_RAW_ANCHOR_BINDING_SCOPE')
assert np.max(np.abs((pred['SELECT_ONLY']-pred['ADDITIVE'])[~hits]))<1e-11
support=result['support']
for prefix,query,anchor,valid in [('TRAIN',q,a,v),('EVAL',eq,ea,evv)]:
    assert support[prefix+'_swapped_address_chunks']==int(np.any((anchor!=reverse_anchors(anchor,valid))&valid,axis=1).sum())
    assert support[prefix+'_query_lexical']==int(((query>0)&(query<=64)).sum())
    assert support[prefix+'_anchor_lexical']==int((valid&(anchor>0)&(anchor<=64)).sum())
    assert support[prefix+'_anchor_NULL']==int((valid&(anchor==66)).sum())
    assert support[prefix+'_query_anchor_pair_addresses']==len(set(zip(np.broadcast_to(query[:,None],anchor.shape)[valid].tolist(),anchor[valid].tolist())))
report=dict(status='PASS',raw_causal_anchor_snapshots=len(tr)+len(ev),independent_sparse_feature_fits=6,iterations_each=40,fit_max_coefficient_error=fit_max,all_predictions_and_scores=True,all_gates_and_doc_CI=True,causal_source_swap_counts=True,SELECT_ONLY_negative_identity=True,smoke_status=read(H/'SMOKE.json')['status'],reused_B77_audit_sha256=sha(OLD/'AUDIT.json'),result_sha256=sha(H/'RESULT.json'))
(H/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))
