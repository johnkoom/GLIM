"""Independent raw Unicode reconstruction of the synthetic read-alias certificate."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,hashlib,math,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
verify();tick=time.perf_counter();assert not(H/'AUDIT.json').exists()
sp=importlib.util.spec_from_file_location('b133_independent_unicode',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
input=load(H/'INPUT.json');codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json');result=load(H/'RESULT.json')
inverse={w:chr(0xac00+i) for i,w in enumerate(codec['native58'])}
def word(value):return ''.join(inverse[v] if tag=='G' else chr(v) for tag,v in value)
def address(w):return tuple(('G',codec['native58'][ord(ch)-0xac00]) if ref.han(ord(ch)) else ('U',ord(ch)) for ch in w)
def reconstruct(docs):
    raw={name:defaultdict(Counter) for name,tau in ref.LAYERS};by=np.zeros((6,28,19),dtype=np.int64)
    glyph=np.zeros((6,11172),dtype=np.int64);triple=Counter();projected={}
    for doc,ys in sorted(docs.items()):
        s=(ref.START,ref.START,'',());last=[]
        for y in ys:
            for name,tau in ref.LAYERS:
                if name in ('u','RECENT') and not ref.enabled(s):continue
                raw[name][ref.key(s,name)][y]+=1
            if ref.han(y) and len(last)==2:
                by[doc,(last[-1]-0xac00)%28,(y-0xac00)//588]+=1;glyph[doc,y-0xac00]+=1
            if ref.han(y) and not s[2] and len(s[3])>=2:triple[s[3][0],s[3][1],(y-0xac00)//588]+=1
            if ref.han(y):last=(last+[y])[-2:]
            s=ref.advance(s,y)
    for name,groups in raw.items():
        projected[name]={}
        for key,h in groups.items():
            hh={y:n for y,n in h.items() if ref.han(y)};_,nh,C,CV=ref.stats(hh)
            projected[name][key]=(dict(h),sum(h.values()),nh,C,CV)
    return raw,projected,by,glyph,triple
def query(prefix):
    s=(ref.START,ref.START,'',());last=[]
    for ch in prefix:
        y=ord(ch)
        if ref.han(y):last=(last+[y])[-2:]
        s=ref.advance(s,y)
    return s,last
states=[query(p) for p in input['query_prefixes']];assert states[0][0][3]!=states[1][0][3]
assert all(ref.key(states[0][0],name)==ref.key(states[1][0],name) for name,tau in ref.LAYERS)
recorded=load(H/'QUERY_KEYS.json');assert recorded['used_keys_equal'] and recorded['canonical_pair_addresses_different']
assert [[list(address(w)) for w in s[3]] for s,last in states]==[[[tuple(t) for t in w] for w in pair] for pair in recorded['addresses']]
with np.load(H/'PREDICTIONS.npz') as z:actual=z['probability'];stored_base=z['base']
assert actual.shape==(2,2,11172);allraw=[];allsource=[];allpool=[];triples=[];maxerr=masserr=0.;cells=0
for wi,name in enumerate(('W1','W2')):
    docs={int(d):ys for d,ys in input['world_documents'][name].items()}
    assert all(ys==[*map(ord,' '.join(input['world_words'][name])),ref.EOS] for ys in docs.values())
    raw,projected,source,pool,triple=reconstruct(docs);state=load(H/(name+'_STATE.json'))
    allraw.append(raw);allsource.append(source);allpool.append(pool);triples.append(triple)
    for layer,tau in ref.LAYERS:
        decoded={}
        for key,counts,N in state['parent'][layer]:
            logical=tuple(key) if layer in ('U','c1','c2') else word(key) if layer=='u' else tuple(word(w) for w in key)
            assert sum(n for y,n in counts)==N;decoded[logical]=dict(counts)
        assert decoded=={k:dict(v) for k,v in raw[layer].items()}
        cells+=sum(len(v) for v in decoded.values())
    assert [dict(v) for v in state['doc_source_C']]==[{c:int(n) for c,n in enumerate(row) if n} for row in source.reshape(-1,19)]
    assert [dict(v) for v in state['pooled_glyph']]==[{y:int(n) for y,n in enumerate(row) if n} for row in pool]
    binding={(word(p),word(q),c):n for (p,q,c),n in state['binding_counts']};assert binding==triple
    literal=Counter()
    w=input['world_words'][name]
    for i in range(2,len(w)):literal[w[i-2],w[i-1],(ord(w[i])-0xac00)//588]+=6
    assert literal==triple
    saved=load(H/(name+'_TRIPLES.json'));assert Counter({tuple(k):n for k,n in saved})==Counter({k:v*6 for k,v in Counter(zip(w,w[1:],w[2:])).items()})
    stats=ref.stats({0xac00+i:int(n) for i,n in enumerate(pool.sum(axis=0)) if n});total=source.sum(axis=0)
    for qi,(s,last) in enumerate(states):
        base=np.array([ref.prior(projected,s,y) for y in range(0xac00,0xd7a4)])
        assert np.max(np.abs(np.log2(base/stored_base[wi,qi])))<1e-12
        probs=[];src=(last[-1]-0xac00)%28;count=total[src];N=int(count.sum())
        for y,b in zip(range(0xac00,0xd7a4),base):
            c,v,t=ref.fields(y);_,parts=ref.conditional(stats,y,tuple(b))
            pc=(int(count[c])+64*b[2]/b[1])/(N+64) if N else parts[0]
            probs.append((b[0]+b[1]*pc*parts[1]*parts[2])/2)
        probs=np.array(probs);assert np.all(probs>0)
        maxerr=max(maxerr,float(np.max(np.abs(np.log2(probs/actual[wi,qi])))))
        masserr=max(masserr,abs(math.fsum(map(float,probs))-base[0,1]))
        hist=[triple.get((s[3][0],s[3][1],c),0) for c in range(19)]
        assert hist==result['counterfactual_word_binding_counts'][name][qi]['count_C']
assert allraw[0]==allraw[1] and np.array_equal(allsource[0],allsource[1]) and np.array_equal(allpool[0],allpool[1])
assert triples[0]!=triples[1] and np.array_equal(actual[0],actual[1]) and np.array_equal(actual[:,0],actual[:,1])
words=input['world_words'];assert Counter(words['W1'])==Counter(words['W2'])
assert Counter(zip(words['W1'],words['W1'][1:]))==Counter(zip(words['W2'],words['W2'][1:]))
assert maxerr<1e-12 and masserr<1e-12
assert result['status']=='MECHANISM_REFUTED_READ_SUFFICIENCY_IN_SYNTHETIC_SCOPE' and result['probabilities_computed']==actual.size
assert input['synthetic_symbols']==sum(len(ys) for docs in input['world_documents'].values() for ys in docs.values())==216
verify();out={'status':'PASS','new_run_imported':False,'natural_rows_read':0,'synthetic_parent_models_reconstructed':2,
    'used_layers':[name for name,tau in ref.LAYERS],'raw_parent_histogram_slots_checked':cells,
    'doc_source_C_cells_checked':int(allsource[0].size*2),'active_pooled_glyph_counts_checked':True,
    'all_registered_query_probabilities_checked':int(actual.size),'max_prediction_log2_error':maxerr,'max_Han_mass_error':masserr,
    'source_and_parent_Read_alias_verified':True,'native_pair_addresses_separate':True,'two_word_successor_count_difference_verified':True,
    'natural_failure_cause_proven':False,'new_predictive_algorithm_proven':False,'seconds_internal':time.perf_counter()-tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
