from support import verify
verify()
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'_glim_natural_transport_b71_20261003'))
import core as c
import hashlib,json,math,time,itertools
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent.parent/'_glim_natural_transport_b71_20261003'
OUT=Path(__file__).resolve().parent
def load(name):return json.loads((H/name).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ca(name):
    z=np.load(H/name);return dict(p=z['p'],roles=z['roles'],han=z['han'],fields={i:z['field'+str(i)] for i in range(3)})
def independent_q(model,cache,active,source,books,triples,grid=None):
    out=cache['p'].copy()
    if model['identity']:return out
    f=model['field'];triple=model['triple'];P=cache['fields'][f][:,[triples[f].index(j) for j in triple]].copy();leaf=np.zeros(len(active),int) if model['feature']<0 else books[model['family']][source,model['feature']]
    for l,ix in enumerate(model['grid_indices'] if grid is None else grid):
        use=active&(leaf==l)&cache['han']&np.isin(cache['roles'][:,f],triple);rates=c.PAIRS[ix];eta=c.GRID[rates];q=P.copy();kind=model['kind']
        if kind=='TILT':
            q*=np.exp(np.asarray([0.,*c.TGRID[rates]]));q*=P.sum(axis=1)[:,None]/q.sum(axis=1)[:,None]
        else:
            steps=[(0,1,eta[0]),(1,2,eta[1])]
            if model['order']:steps.reverse()
            for a,b,e in steps:
                if kind=='SWAP':
                    delta=e*(q[:,a]-q[:,b]);q[:,a]-=delta;q[:,b]+=delta
                else:
                    delta=e*q[:,a].copy();q[:,a]-=delta;q[:,b]+=delta
        for j,role in enumerate(triple):
            mask=use&(cache['roles'][:,f]==role);out[mask]=q[mask,j]
    return out

start=time.perf_counter();lock=load('LOCK.json')
for item in lock['files']:assert sha(Path(item['path']))==item['sha256']
assert sha(H/'audit_cached2.py')==load('CACHED2_LOCK.json')['audit_cached2_sha256']
freeze=load('TRAIN_FREEZE.json')
for name,h in freeze['files'].items():assert sha(H/name)==h
reg=load('REGISTRY.json');models=load('MODEL.json');result=load('RESULT.json');triples={int(k):v for k,v in reg['triples'].items()}
data,words,meta=c.o.dataset();train=dict(np.load(H/'TRAIN_ROWS.npz'));ev=dict(np.load(H/'EVAL_ROWS.npz'));tc=ca('TRAIN_CACHE.npz');ec=[ca('EVAL_CACHE_0.npz'),ca('EVAL_CACHE_1.npz')];parentmean=sum(x['p'] for x in ec)/2;pred=dict(np.load(H/'EVAL_PROBABILITIES.npz'));fb=dict(np.load(H/'FEATURES.npz'));books={k:fb[k] for k in c.FAMILIES};N=len(ev['rows']);assert N==result['EVAL_symbols']
assert set(reg['TRAIN_docs']).isdisjoint(reg['EVAL_docs']) and sum(map(len,reg['parent_docs']))==26
# Independently reconstruct raw target, previous character and completed-word cue.
raw=[json.loads(s) for s in (c.R/'_glim_natural_source_b25_20261001/FIT.jsonl').read_text(encoding='utf8').splitlines()];checked=0
for archive in (train,ev):
    bydoc={int(d):np.flatnonzero(archive['doc']==d) for d in np.unique(archive['doc'])}
    for d,positions in bydoc.items():
        text='\n'.join(raw[d]['forms']);assert len(positions)==len(text)+1;history=[];token=[];previous=c.o.START
        for offset,pos in enumerate(positions):
            y=ord(text[offset]) if offset<len(text) else c.o.EOS;active=len(history)>=2 and len(token)<=4 and all('가'<=ch<='힣' for ch in token)
            assert y==archive['y'][pos] and previous==data['c1'][archive['rows'][pos]] and active==bool(archive['active'][pos])
            if active:assert archive['source'][pos]==ord(history[-1][-1])-0xac00
            if offset<len(text):
                value=text[offset]
                if value.isspace():
                    end=len(token)
                    while end and not '가'<=token[end-1]<='힣':end-=1
                    word=''.join(token[:end])
                    if word and all('가'<=ch<='힣' for ch in word):history.append(word);history=history[-8:]
                    token=[]
                else:token.append(value)
                previous=y
            checked+=1
print('raw input reconstruction PASS',flush=True)
# Independent Counter parents and vector probabilities; PAIR archive counted but unused.
tables=[];npz=np.load(H/'PARENTS.npz');table_entries=0
for i,docs in enumerate(reg['parent_docs']):
    rows=np.flatnonzero(np.isin(data['doc'],docs));pd={}
    for name in ('U','c1','c2','u','RECENT','PAIR'):
        rr=rows[data['q'][rows]>=0] if name in ('u','RECENT','PAIR') else rows
        address=np.zeros(len(rr),dtype=np.uint64) if name=='U' else c.o.addresses(data,name)[rr]
        counts=Counter((int(a),int(y)) for a,y in zip(address,data['y'][rr]));totals=Counter(map(int,address));prefix=f'parent{i}_{name}_';a=npz[prefix+'address'];t=npz[prefix+'total'];key=npz[prefix+'key'];cnt=npz[prefix+'count']
        assert dict(zip(map(int,a),map(int,t)))==totals
        restored={(int(a[int(k)//c.o.RADIX]),int(k)%c.o.RADIX):int(v) for k,v in zip(key,cnt)};assert restored==counts;table_entries+=len(counts);pd[name]=(counts,totals)
    tables.append(pd)
fast=[]
for pd in tables:
    entries={}
    for name,(counts,totals) in pd.items():
        if name=='PAIR':continue  # Count archive verified above; not a parent probability layer.
        keys=sorted((a*c.o.RADIX+y,v) for (a,y),v in counts.items());addresses=sorted(totals.items())
        entries[name]=(np.asarray([k for k,v in keys],dtype=np.uint64),np.asarray([v for k,v in keys],float),np.asarray([a for a,v in addresses],dtype=np.uint64),np.asarray([v for a,v in addresses],float))
    fast.append(entries)
fixed_addresses={name:c.o.addresses(data,name) for name in ('c1','c2','u','RECENT')}
def lookup(key,values,query):
    ix=np.searchsorted(key,query);safe=np.minimum(ix,len(key)-1);return np.where((ix<len(key))&(key[safe]==query),values[safe],0.)
def prob(rows,target,parent):
    p=np.full(len(rows),c.o.UNIFORM);active=data['q'][rows]>=0
    index=0 if parent is tables[0] else 1
    for name,alpha in (('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)):
        key,values,addresses,totals=fast[index][name];addr=np.zeros(len(rows),dtype=np.uint64) if name=='U' else fixed_addresses[name][rows];n=lookup(addresses,totals,addr);v=lookup(key,values,addr*np.uint64(c.o.RADIX)+np.asarray(target,dtype=np.uint64));update=(v+alpha*p)/(n+alpha)
        p=np.where(active,update,p) if name in ('u','RECENT') else update
    return p
def compare_cache(archive,cache,mask,parent):
    rows=archive['rows'][mask];y=data['y'][rows];p=prob(rows,y,parent);assert np.allclose(p,cache['p'][mask],rtol=1e-12,atol=1e-16);han=(y>=0xac00)&(y<=0xd7a3);glyph=np.where(han,y-0xac00,0).astype(int);roles=(glyph//588,glyph//28%21,glyph%28)
    for f,labels in triples.items():
        for j,label in enumerate(labels):
            target=y.copy();target[han]=0xac00+glyph[han]+(label-roles[f][han])*(588,28,1)[f];assert np.allclose(prob(rows,target,parent),cache['fields'][f][mask,j],rtol=1e-12,atol=1e-16)
for i in (0,1):
    compare_cache(train,tc,np.isin(train['doc'],reg['parent_docs'][i]),tables[1-i]);compare_cache(ev,ec[i],np.ones(N,bool),tables[i])
print('independent Counter parents and all probability caches PASS',flush=True)
# Registry/source eligibility derived from TRAIN, without any held targets.
for f,n in enumerate((19,21,28)):
    counts=np.bincount(tc['roles'][train['active']&tc['han'],f],minlength=n);assert triples[f]==sorted(range(n),key=lambda j:(-int(counts[j]),j))[:3] and min(counts[triples[f]])>=64
freq=np.bincount(train['source'][train['active']],minlength=11172);assert reg['token_labels']==sorted(range(11172),key=lambda j:(-int(freq[j]),j))[:58]
newbooks,perms=c.feature_book(fb['canonical'],reg['token_labels']);assert perms==reg['role_shuffle'] and all(np.array_equal(books[k],newbooks[k]) for k in books)
eligibility=load('SOURCE_ELIGIBILITY.json')
for family,entries in eligibility.items():
    for e in entries:
        vals=books[family][train['source'],e['feature']];counts=[int(np.sum(train['active']&(vals==j))) for j in (0,1)];docs=[len(np.unique(train['doc'][train['active']&(vals==j)])) for j in (0,1)]
        assert e['N']==counts and e['docs']==docs and e['eligible']==(min(counts)>=128 and min(docs)>=8)
candidate=load('TRAIN_CANDIDATES.json');ranking={}
for r in candidate:
    m=dict(r,identity=False);pair=(r['family'],r['method'])
    assert abs(r['score_nats']-(r['raw_gain_nats']-c.fee(r['kind'],r['feature'])*8*math.log(2)))<1e-9
    if pair not in ranking or c.key(m)>c.key(ranking[pair]):ranking[pair]=m
packet=(H/'PACKETS.bin').read_bytes();manifest=load('PACKET_MANIFEST.json');grid_checks=0;max_point_error=0.
for m,record in zip(models,manifest):
    name=m['family']+'/'+m['method'];b=c.packet(m,reg['token_labels']);assert packet[record['offset']:record['offset']+record['bytes']]==b and hashlib.sha256(b).hexdigest()==record['sha256']
    winner=ranking.get((m['family'],m['method']));expected=c.key(c.initial(m['family'],m['method']))
    if winner is not None:expected=max(expected,c.key(winner))
    assert c.key(m)==expected
    if not m['identity']:
        leaf=np.zeros(len(train['rows']),int) if m['feature']<0 else books[m['family']][train['source'],m['feature']];allowed=np.arange(25) if not m['kind'].startswith('SINGLE') else np.flatnonzero(c.PAIRS[:,1 if m['kind']=='SINGLE_E' else 0]==0)
        for l,ix in enumerate(m['grid_indices']):
            gains=[]
            for index in allowed:
                q=independent_q(m,tc,train['active'],train['source'],books,triples,[int(index)]*len(m['grid_indices']));gains.append(float(np.log(q/tc['p'])[leaf==l].sum()));grid_checks+=1
            assert ix==allowed[np.argmax(gains)]
        q=independent_q(m,tc,train['active'],train['source'],books,triples);assert abs(np.log(q/tc['p']).sum()-m['raw_gain_nats'])<1e-8
    outputs=[independent_q(m,value,ev['active'],ev['source'],books,triples) for value in ec];q=sum(outputs)/2
    # Linear methods equal transform(mean parent); nonlinear tilt must mix separate Qs.
    error=float(np.max(np.abs(q-pred[name])));max_point_error=max(max_point_error,error);assert error<1e-12
    gain=np.log2(q/parentmean);score=result['scores'][name];assert abs(gain.sum()-score['gain_bits'])<1e-8 and abs(gain.sum()/N-score['delta_BPC'])<1e-12
    for d in score['per_doc']:assert abs(gain[ev['doc']==d['doc']].sum()-d['gain_bits'])<1e-8
    assert np.array_equal(q[~ev['active']],parentmean[~ev['active']]);nonhan=~ec[0]['han'];assert np.allclose(q[nonhan],parentmean[nonhan],rtol=0,atol=1e-15)

print('selected TRAIN maxima and all EVAL scores PASS',flush=True)
# Full legal Han distributions for every chosen nonidentity model and each leaf.
# All non-Han/tail coordinates are identity; analytic parent mass includes uniform tail.
dense_checks=0;max_mass_error=0.;coords=np.arange(11172);rolecols=(coords//588,coords//28%21,coords%28)
for m in models:
    if m['identity']:continue
    f=m['field'];a,b,cc=m['triple'];stride=(588,28,1)[f]
    bases=coords[rolecols[f]==a];ib=bases+(b-a)*stride;ic=bases+(cc-a)*stride
    for l,ix in enumerate(m['grid_indices']):
        source_mask=np.ones(N,bool) if m['feature']<0 else books[m['family']][ev['source'],m['feature']]==l
        choices=np.flatnonzero(ev['active']&source_mask);assert len(choices)>0;row=int(ev['rows'][choices[0]])
        rr=np.full(11172,row);p=prob(rr,0xac00+coords,tables[0]);q=p.copy();eta=c.GRID[c.PAIRS[ix]];kind=m['kind']
        if kind=='TILT':
            mass=p[bases]+p[ib]+p[ic];values=np.stack((p[bases],p[ib],p[ic]),axis=1)*np.exp(np.asarray([0.,*c.TGRID[c.PAIRS[ix]]]));values*=mass[:,None]/values.sum(axis=1)[:,None];q[bases],q[ib],q[ic]=values.T
        else:
            steps=[(bases,ib,eta[0]),(ib,ic,eta[1])]
            if m['order']:steps.reverse()
            for aa,bb,e in steps:
                amount=e*(q[aa]-q[bb]) if kind=='SWAP' else e*q[aa].copy();q[aa]-=amount;q[bb]+=amount
        assert np.min(q)>0;err=abs(q.sum()-p.sum());max_mass_error=max(max_mass_error,float(err));assert err<1e-12
        pca=dict(p=p,roles=np.stack(rolecols,axis=1),han=np.ones(11172,bool),fields={j:np.stack([prob(rr,0xac00+coords+(label-rolecols[j])*(588,28,1)[j],tables[0]) for label in triples[j]],axis=1) for j in range(3)})
        src=np.full(11172,int(ev['source'][choices[0]]));point=c.probability(m,pca,np.ones(11172,bool),src,books,triples);assert np.allclose(q,point,rtol=1e-11,atol=1e-15);dense_checks+=1
assert int(np.sum(ev['y']!=c.o.EOS))==result['EVAL_characters'] and int(np.sum(ev['y']==c.o.EOS))==25
out=dict(status='PASS',raw_symbols_checked=checked,parent_counter_entries=table_entries,selected_leaf_grid_checks=grid_checks,selected_models=len(models),all_EVAL_point_error=max_point_error,full_Han_dense_checks=dense_checks,max_mass_error=max_mass_error,TRAIN_rank='all stored candidate scores/fees checked; selected leaf maxima independent; unselected raw scores not independently recomputed',held_selection_isolation='TRAIN-only rows/source/parents/registry passed; on-disk TRAIN_FREEZE unchanged; EVAL code has no fit/write counts; not a separate EVAL label-permutation rerun',nonHan_tail_identity='analytic coordinate identity plus all natural nonHan point probabilities; no full Unicode dense allocation',runtime_seconds=time.perf_counter()-start,result_sha256=sha(H/'RESULT.json'))
(OUT/'AUDIT_B71.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out))
