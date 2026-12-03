"""Raw Unicode field predicates and explicit latent-expert EM; no core import."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,math,re,sys,itertools
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_binding_partition_b77_20261004'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(H/'LOCK.json')
for n,v in lock['code'].items():assert sha(H/n)==v
for n,v in lock['inputs'].items():assert sha(ROOT/n)==v
freeze=read(H/'TRAIN_FREEZE.json')
for n,v in freeze['files'].items():assert sha(H/n)==v
assert freeze['EVAL_semantic_content_not_used'] and read(OLD/'AUDIT.json')['status']=='PASS'
reg=read(ROOT/'_glim_natural_transport_b71_20261003/REGISTRY.json');raw={}
with (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').open(encoding='utf8') as f:
    for i,line in enumerate(f):
        if i in reg['TRAIN_docs'] or i in reg['EVAL_docs']:raw[i]=json.loads(line)
def reconstruct(ids,stored):
    out=[];cursor=0;symbols=0
    for doc in sorted(ids):
        text='\n'.join(raw[doc]['forms']);symbols+=len(text)+1;words=re.split(r'(\s)',text)[::2];pure=[];pos=0
        for k,w in enumerate(words):
            src=pure[-8:][::-1];source_words=[words[j] for j in src];s=stored[cursor]
            assert (doc,pos,w,source_words)==(s['doc'],s['pos'],s['w'],s['sources'])
            out.append(dict(doc=doc,pos=pos,query_words=[words[k-lag] if k>=lag else None for lag in (1,2,3)],query_chunks=[k-lag if k>=lag else -1 for lag in (1,2,3)],source_words=source_words,source_chunks=src))
            if re.fullmatch('[가-힣]+',w):pure.append(k)
            pos+=len(w)+(1 if k+1<len(words) else 0);cursor+=1
        assert pos==len(text)
    assert cursor==len(stored);return out,symbols
with np.load(H/'CODEBOOK.npz') as z:books={k:z[k] for k in z.files}
perm=np.random.default_rng(7901).permutation(11172);assert np.array_equal(perm,books['permutation']) and np.array_equal(books['TRUE'][perm],books['SHUFFLE'])
sys.path.insert(0,str(ROOT));from glim_encoder import encode_syllable
true=np.array([int(encode_syllable(chr(0xac00+i)),2) for i in range(11172)],dtype=np.uint64);assert np.array_equal(true,books['TRUE'])
ids=np.arange(11172);jamo=((ids//588)<<10)|(((ids%588)//28)<<5)|(ids%28);assert np.array_equal(jamo,books['JAMO'])
for shift,width,field in [(37,21,ids//588),(23,14,(ids%588)//28),(0,23,ids%28)]:
    native=(true>>np.uint64(shift))&np.uint64((1<<width)-1)
    assert len(np.unique(native))==len(np.unique(field))
    for value in np.unique(field):assert len(np.unique(native[field==value]))==1
def glyph_frames(rows):
    q=np.full((len(rows),3,3),-1,dtype=np.int16);s=np.full((len(rows),8,3),-1,dtype=np.int16);before=np.zeros((len(rows),3,8),bool)
    def get(w):
        if w is None or not re.fullmatch('[가-힣]+',w):return [-1]*3
        return [ord(w[0])-0xac00,ord(w[-1])-0xac00,ord(w[-2])-0xac00 if len(w)>=3 else -1]
    for i,row in enumerate(rows):
        for lag,w in enumerate(row['query_words']):q[i,lag]=get(w)
        for j,w in enumerate(row['source_words']):
            s[i,j]=get(w)
            before[i,:,j]=np.array(row['query_chunks'])>row['source_chunks'][j]
    return q,s,before
def ps(kind):return list(itertools.product(range(3),range(3),range(3),[1,2,4] if kind=='SINGLE_FIELD' else range(1,8)))
def reference_matches(rows,kind):
    q,s,before=glyph_frames(rows);eligible=[];matches=[]
    qvalue=perm[np.maximum(q,0)] if kind=='SHUFFLE' else np.maximum(q,0);svalue=perm[np.maximum(s,0)] if kind=='SHUFFLE' else np.maximum(s,0)
    qfield=[qvalue//588,(qvalue%588)//28,qvalue%28];sfield=[svalue//588,(svalue%588)//28,svalue%28]
    for lag,cf,sf,mask in ps(kind):
        e=(q[:,lag,cf]>=0)[:,None]&(s[:,:,sf]>=0)&before[:,lag,:];eligible.append(e)
        m=e.copy()
        if kind!='TIME_ONLY':
            wanted=7 if kind=='GLYPH' else mask
            for axis in range(3):
                if wanted&(1<<axis):m&=qfield[axis][:,lag,cf,None]==sfield[axis][:,:,sf]
        matches.append(m)
    return np.stack(matches,axis=1),np.stack(eligible,axis=1)
def independent_swap(M,E):
    out=np.zeros_like(M)
    for r in range(M.shape[1]):
        count=E[:,r,:].sum(axis=1)
        for size in range(1,9):
            rows=np.flatnonzero(count==size);e=E[rows,r,:];value=M[rows,r,:][e].reshape(-1,size)[:,::-1];target=out[rows,r,:];target[e]=value.ravel();out[rows,r,:]=target
    assert not np.any(out&~E) and np.array_equal(M.sum(axis=2),out.sum(axis=2));return out
oldmodel=next(m for m in read(OLD/'MODEL.json') if m['kind']=='COUNT_ROUTE');countlookup={tuple(k):np.array(w) for k,w in zip(oldmodel['keys'],oldmodel['weights'])}
def common(rows):
    out=[]
    for r in rows:
        w=countlookup.get(tuple(r['countkey']),np.array(oldmodel['global'])).copy();valid=np.array(r['valid']);w[0]+=w[1:][~valid].sum();w[1:][~valid]=0;out.append(w)
    return np.array(out)
def expert_matrix(M,p,L):
    top=L.max(axis=1);T=np.exp(L-top[:,None]);root=(p*T).sum(axis=1);b=p[:,0]*T[:,0];c=p[:,1:].sum(axis=1)
    bound=b[:,None]+c[:,None]*T[:,1:]
    matrix=np.where(M,bound[:,None,:],root[:,None,None]).reshape(len(M),-1)
    return np.column_stack([root,matrix]),top
tr=read(OLD/'TRAIN_RECORDS.json');ev=read(OLD/'EVAL_RECORDS.json');trreads,ns=reconstruct(reg['TRAIN_docs'],tr);ereads,es=reconstruct(reg['EVAL_docs'],ev)
assert trreads==read(H/'TRAIN_READS.json') and ereads==read(H/'EVAL_READS.json') and es==40088
tp=common(tr);ep=common(ev);positive=np.array([any(r['hit']) for r in tr]);hit=np.array([any(r['hit']) for r in ev]);unseen=np.array([r['unseen_pool'] for r in ev]);newhit=np.array([r['unseen_hit'] for r in ev]);doc=np.array([r['doc'] for r in ev]);docs=sorted(set(doc));kinds=['TRUE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','JAMO']
with np.load(OLD/'TRAIN_L.npz') as z:L=z['L']
with np.load(OLD/'EVAL_L.npz') as z:EL=z['L']
with np.load(H/'MODELS.npz') as z:models={k:z[k] for k in z.files}
storedprog=read(H/'PROGRAMMES.json');traces=read(H/'FIT_TRACES.json');result=read(H/'RESULT.json');support=result['support'];fit_error={};pred={};qtheta={};swap_changed=None
with np.load(OLD/'PREDICTIONS.npz') as z:pred['COUNT_ROUTE']=z['COUNT_ROUTE']
with np.load(H/'TRAIN_MATCHES.npz') as TM,np.load(H/'EVAL_MATCHES.npz') as EM:
    for kind in kinds:
        assert [list(x) for x in ps(kind)]==storedprog[kind]
        M,E=reference_matches(trreads,kind);assert np.array_equal(M,TM[kind]),kind
        F,top=expert_matrix(M[positive],tp[positive],L[positive]);prior=np.r_[.5,np.full(M.shape[1]*8,.5/(M.shape[1]*8))];pi=prior.copy()
        # Negative likelihood is parameter-independent, not a full-EM trajectory.
        nt=L[~positive].max(axis=1);constant=float((nt+np.log((tp[~positive]*np.exp(L[~positive]-nt[:,None])).sum(axis=1))).sum())
        for it in range(40):
            post=F*pi[None,:];post/=post.sum(axis=1,keepdims=True);pi=(post.sum(axis=0)+prior)/(len(F)+1)
            objective=float(np.log(F@pi).sum()+top.sum()+constant+np.dot(prior,np.log(pi)))
            assert math.isclose(objective,traces[kind][it]['objective'],rel_tol=1e-12,abs_tol=1e-7)
        fit_error[kind]=float(np.max(np.abs(pi-models[kind])));assert np.allclose(pi,models[kind],rtol=1e-10,atol=1e-12)
        ss=support[kind];assert ss['TRAIN_match_incidence']==int(M.sum()) and ss['TRAIN_chunks_matched']==int(M.any(axis=(1,2)).sum()) and ss['TRAIN_positive_chunks_matched']==int(M[positive].any(axis=(1,2)).sum()) and ss['TRAIN_nonzero_program_distance_cells']==int(M[positive].any(axis=0).sum())
        M,E=reference_matches(ereads,kind);assert np.array_equal(M,EM[kind])
        F,top=expert_matrix(M,ep,EL);pred[kind]=top+np.log(F@models[kind]);assert np.max(np.abs(pred[kind][~hit]-pred['COUNT_ROUTE'][~hit]))<1e-10
        W=models[kind][1:].reshape(M.shape[1],8);binding=np.einsum('npj,pj->nj',M,W);theta=ep.copy();theta[:,1:]=ep[:,1:]*(1-binding.sum(axis=1))[:,None]+ep[:,1:].sum(axis=1)[:,None]*binding;qtheta[kind]=theta
        assert ss['EVAL_match_incidence']==int(M.sum()) and ss['EVAL_chunks_matched']==int(M.any(axis=(1,2)).sum()) and np.array_equal(theta[:,0],ep[:,0])
        assert np.allclose(theta[:,1:].sum(axis=1),ep[:,1:].sum(axis=1))
        if kind=='TRUE':
            swapped=independent_swap(M,E);assert np.array_equal(swapped,EM['TRUE_SWAP']);swap_changed=int(np.any(M!=swapped,axis=2).sum());SF,st=expert_matrix(swapped,ep,EL);pred['TRUE_SWAP']=st+np.log(SF@models[kind]);sb=np.einsum('npj,pj->nj',swapped,W);swth=ep.copy();swth[:,1:]=ep[:,1:]*(1-sb.sum(axis=1))[:,None]+ep[:,1:].sum(axis=1)[:,None]*sb;qtheta['TRUE_SWAP']=swth
with np.load(H/'PREDICTIONS.npz') as z:
    for k,ll in pred.items():assert np.allclose(ll,z[k],rtol=1e-12,atol=1e-10),k
with np.load(H/'EVAL_THETA.npz') as z:
    for k,t in qtheta.items():assert np.allclose(t,z[k],rtol=1e-12,atol=1e-13),k
assert np.array_equal(models['TRUE'],models['JAMO']) and np.allclose(pred['TRUE'],pred['JAMO'])
scores=result['scores'];lg=math.log(2)
for k,ll in pred.items():
    gain=(ll-pred['COUNT_ROUTE'])/lg;s=scores[k]
    expected=dict(loss_bits=-ll.sum()/lg,BPC=-ll.sum()/lg/es,gain_bits_vs_COUNT=gain.sum(),unseen_pool_gain_bits_vs_COUNT=gain[unseen].sum(),positive_gain_bits_vs_COUNT=gain[hit].sum(),negative_gain_bits_vs_COUNT=gain[~hit].sum(),unseen_hit_gain_bits_vs_COUNT=gain[newhit].sum())
    for key,value in expected.items():assert math.isclose(s[key],float(value),rel_tol=1e-9,abs_tol=1e-8),(k,key)
    assert np.allclose(s['per_doc_gain_bits_vs_COUNT'],[gain[doc==d].sum() for d in docs],rtol=1e-9,atol=1e-8)
controls=['COUNT_ROUTE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','TRUE_SWAP'];gtrue=np.array(scores['TRUE']['per_doc_gain_bits_vs_COUNT']);gcontrols=np.array([scores[k]['per_doc_gain_bits_vs_COUNT'] for k in controls]);indices=np.random.default_rng(7901).integers(0,len(docs),(2000,len(docs)));true_draw=gtrue[indices].sum(axis=1);control_draw=gcontrols[:,indices].sum(axis=2);ci_count=np.quantile(true_draw,[.025,.975]);ci_best=np.quantile(true_draw-control_draw.max(axis=0),[.025,.975])
assert np.allclose(ci_count,result['TRUE_COUNT_doc_CI_bits']) and np.allclose(ci_best,result['TRUE_best_control_doc_CI_bits'])
nw={r['w'] for r in ev if r['unseen_hit']};nd={r['doc'] for r in ev if r['unseen_hit']};assert len(nw)==result['unseen_copy_word_types'] and len(nd)==result['unseen_copy_docs']
gates=dict(sample=len(nw)>=20 and len(nd)>=8,whole=all(scores['TRUE']['loss_bits']<scores[k]['loss_bits'] for k in controls),unseen_pool=all(scores['TRUE']['unseen_pool_gain_bits_vs_COUNT']>scores[k]['unseen_pool_gain_bits_vs_COUNT'] for k in controls),doc_COUNT_CI=ci_count[0]>0,doc_best_control_CI=ci_best[0]>0)
assert gates==result['gates'] and swap_changed==result['TRUE_SWAP_changed_chunk_programmes'];assert result['status']==('INCONCLUSIVE_SAMPLE' if not gates['sample'] else 'LIMITED_JOINT_BINDING_GAIN' if all(gates.values()) else 'NO_GAIN_IN_JOINT_BINDING_SCOPE')
report=dict(status='PASS',raw_records=len(tr)+len(ev),canonical_codebook_checked=11172,program_context_source_matching_models=6,independent_dense_joint_EM_replays=6,iterations_each=40,fit_max_probability_error=fit_error,COPY_mass_and_constant_negative_identity=True,reduced_full_objective_constant_difference=True,eligible_only_SWAP=True,all_scores_and_gates_and_best_control_bootstrap=True,representation_smoke=read(H/'SMOKE.json')['status'],result_sha256=sha(H/'RESULT.json'))
(H/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))
