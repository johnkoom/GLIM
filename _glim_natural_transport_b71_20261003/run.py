import core as c
import hashlib,json,math,time
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent
def write(name,value):
    (H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save_cache(name,ca):
    np.savez_compressed(H/name,p=ca['p'],roles=ca['roles'],han=ca['han'],**{'field'+str(k):v for k,v in ca['fields'].items()})
def support(model,ca,active,glyph,books,docs):
    if model['identity']:return dict(identity=True,active_N=int(active.sum()),affected_N=0,changed_N=0)
    mask=c.affected(ca,active,model['field'],model['triple']);leaf=np.zeros(len(active),dtype=int) if model['feature']<0 else books[model['family']][glyph,model['feature']]
    p=c.probability(model,ca,active,glyph,books,TRIPLES);changed=np.abs(np.log(p/ca['p']))>1e-12
    return dict(active_N=int(active.sum()),affected_N=int(mask.sum()),changed_N=int(changed.sum()),leaves=[dict(leaf=j,active_N=int(np.sum(active&(leaf==j))),active_docs=len(np.unique(docs[active&(leaf==j)])),affected_N=int(np.sum(mask&(leaf==j))),affected_docs=len(np.unique(docs[mask&(leaf==j)])),changed_N=int(np.sum(changed&(leaf==j)))) for j in range(len(model['grid_indices']))])

start=time.perf_counter()
lock=json.loads((H/'LOCK.json').read_text(encoding='utf8'))
for item in lock['files']:assert sha(Path(item['path']))==item['sha256'],item
data,words,meta=c.o.dataset()
pool=json.loads((c.R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text(encoding='utf8'))['inner_fit_doc_indices']
fold=json.loads((c.R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text(encoding='utf8'))['document_folds']
train=sorted(d for d in pool if fold[str(d)]==0);evaluation=sorted(d for d in pool if fold[str(d)]==1)
assert len(train)==26 and len(evaluation)==25 and not set(train)&set(evaluation)
sub=[train[::2],train[1::2]];parents=[c.parent(data,np.flatnonzero(np.isin(data['doc'],d))) for d in sub]
parent_arrays={}
for i,tables in enumerate(parents):
    for name,table in tables.items():table.save(parent_arrays,f'parent{i}_{name}')
np.savez_compressed(H/'PARENTS.npz',**parent_arrays)
rows=np.flatnonzero(np.isin(data['doc'],train));active,glyph=c.source(data,words,rows)
y=data['y'][rows];han=(y>=0xac00)&(y<=0xd7a3);g=np.where(han,y-0xac00,0).astype(int);roles=np.stack((g//588,g//28%21,g%28),axis=1)
TRIPLES={};frequencies={}
for field,n in enumerate((19,21,28)):
    counts=np.bincount(roles[active&han,field],minlength=n);labels=sorted(range(n),key=lambda j:(-int(counts[j]),j))[:3]
    assert min(counts[labels])>=64,'INPUT_INVALID role support'
    TRIPLES[field]=labels;frequencies[field]=counts.tolist()
source_counts=np.bincount(glyph[active],minlength=11172);tokens=sorted(range(11172),key=lambda j:(-int(source_counts[j]),j))[:58]
book=np.asarray(c.o.codebooks()['TRUE'],dtype=np.uint64);books,permutations=c.feature_book(book,tokens)
np.savez_compressed(H/'FEATURES.npz',canonical=book,**books)
registry=dict(TRAIN_docs=train,EVAL_docs=evaluation,parent_docs=sub,triples=TRIPLES,role_counts=frequencies,token_labels=tokens,source_counts=source_counts.tolist(),role_shuffle=permutations,parent_rule='OOF opposite13 TRAIN; SAME two13 mixture EVAL',source_rule='q>=0 previous completed B.LAST',wholetext=True,lock_sha256=sha(H/'LOCK.json'))
write('REGISTRY.json',registry)
ca=dict(p=np.empty(len(rows)),fields={k:np.empty((len(rows),3)) for k in TRIPLES},han=han,roles=roles)
for i in (0,1):
    take=np.isin(data['doc'][rows],sub[i]);other=c.cache(data,rows[take],parents[1-i],TRIPLES);ca['p'][take]=other['p']
    for field in TRIPLES:ca['fields'][field][take]=other['fields'][field]
save_cache('TRAIN_CACHE.npz',ca)
np.savez_compressed(H/'TRAIN_ROWS.npz',rows=rows,active=active,source=glyph,doc=data['doc'][rows],y=y)
models,candidates,eligibility=c.fit(data,rows,active,glyph,books,ca,TRIPLES)
write('TRAIN_CANDIDATES.json',candidates);write('SOURCE_ELIGIBILITY.json',eligibility);write('MODEL.json',models)
write('TRAIN_SUPPORT.json',{m['family']+'/'+m['method']:support(m,ca,active,glyph,books,data['doc'][rows]) for m in models})
payload=b'';manifest=[]
for m in models:
    b=c.packet(m,tokens);manifest.append(dict(name=m['family']+'/'+m['method'],offset=len(payload),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()));payload+=b
(H/'PACKETS.bin').write_bytes(payload);write('PACKET_MANIFEST.json',manifest)
frozen={name:sha(H/name) for name in ('REGISTRY.json','MODEL.json','TRAIN_CANDIDATES.json','SOURCE_ELIGIBILITY.json','FEATURES.npz','PACKETS.bin','PARENTS.npz')}
write('TRAIN_FREEZE.json',dict(files=frozen,seconds_before_EVAL=time.perf_counter()-start))

# EVAL begins only after the chosen descriptors, rates and parents are on disk.
erows=np.flatnonzero(np.isin(data['doc'],evaluation));ea,eg=c.source(data,words,erows)
ec=[c.cache(data,erows,p,TRIPLES) for p in parents];mean=c.combine(ec)
for i,value in enumerate(ec):save_cache(f'EVAL_CACHE_{i}.npz',value)
np.savez_compressed(H/'EVAL_ROWS.npz',rows=erows,active=ea,source=eg,doc=data['doc'][erows],y=data['y'][erows],q=data['q'][erows])
predictions={'parent':mean['p']};scores={};support_eval={};baseline=-np.log2(mean['p']);N=len(erows);chars=int(np.sum(data['y'][erows]!=c.o.EOS))
for m in models:
    name=m['family']+'/'+m['method']
    p=sum(c.probability(m,x,ea,eg,books,TRIPLES) for x in ec)/2 if m.get('kind')=='TILT' else c.probability(m,mean,ea,eg,books,TRIPLES)
    assert np.all(p>0) and np.all(p<=1+1e-12)
    predictions[name]=p;gain=np.log2(p/mean['p']);mask=ea&mean['han'];q0=mask&(data['q'][erows]==0)
    previous=data['c1'][erows];first=mean['han']&~((previous>=0xac00)&(previous<=0xd7a3))
    scores[name]=dict(gain_bits=float(gain.sum()),delta_BPC=float(gain.sum()/N),BPC=float((baseline.sum()-gain.sum())/N),gain_bits_per_text_character=float(gain.sum()/chars),TRAIN_raw_bits=m['raw_gain_nats']/math.log(2),TRAIN_net_bits=m['score_nats']/math.log(2),packet_bytes=0 if m['identity'] else m['packet_bytes'],per_doc=[dict(doc=d,gain_bits=float(gain[data['doc'][erows]==d].sum())) for d in evaluation],q0_gain_bits=float(gain[q0].sum()),q0_N=int(q0.sum()),first_Han_run_gain_bits=float(gain[first].sum()),first_Han_run_N=int(first.sum()),active_Han_gain_bits=float(gain[mask].sum()))
    support_eval[name]=support(m,mean,ea,eg,books,data['doc'][erows])
np.savez_compressed(H/'EVAL_PROBABILITIES.npz',**predictions)
write('EVAL_SUPPORT.json',support_eval)
primary=scores['TRUE/DIRECTED']['gain_bits'];chosen=next(m for m in models if m['family']=='TRUE' and m['method']=='DIRECTED')
chain=not chosen['identity'] and chosen['feature']>=0 and any(np.all(c.PAIRS[ix]>0) for ix in chosen['grid_indices'])
gates=dict(positive_wholetext=primary>0,above_ROOT=primary>scores['ROOT/DIRECTED']['gain_bits'],above_SINGLE=primary>scores['TRUE/SINGLE']['gain_bits'],above_SWAP=primary>scores['TRUE/SWAP']['gain_bits'],above_TILT=primary>scores['TRUE/TILT']['gain_bits'],selected_chain=bool(chain))
for name,value in frozen.items():assert sha(H/name)==value
result=dict(status='LIMITED_NATURAL_DIRECTED_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_NATURAL_DIRECTED_SCOPE',gates=gates,scores=scores,TRAIN_symbols=len(rows),EVAL_symbols=N,EVAL_characters=chars,EVAL_EOS=N-chars,parent_loss_bits=float(baseline.sum()),parent_BPC=float(baseline.mean()),candidate_count=len(candidates),eligible_features={k:sum(v['eligible'] for v in values) for k,values in eligibility.items()},runtime_seconds=time.perf_counter()-start,archives_bytes={p.name:p.stat().st_size for p in H.glob('*.npz')},packet_storage_bytes=len(payload),parent_array_bytes=sum(a.nbytes for a in parent_arrays.values()),feature_array_bytes=book.nbytes+sum(a.nbytes for a in books.values()),TRAIN_model_frozen_before_EVAL=True,stage2_checklist_percent=83,goal_percent=0,natural_training=True,interpretation_scope='exposed development; source language only; TRAIN OOF vs EVAL two-parent mixture; no Transformer or total-cost win')
write('RESULT.json',result)
print(json.dumps({k:result[k] for k in ('status','gates','candidate_count','runtime_seconds','parent_BPC')},ensure_ascii=False))
print(json.dumps({k:dict(gain_bits=v['gain_bits'],delta_BPC=v['delta_BPC'],TRAIN_net_bits=v['TRAIN_net_bits']) for k,v in scores.items()},ensure_ascii=False))
