"""B26: learned shared bit predicates, frozen author-separated natural prediction."""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import hashlib,json,math,random,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable

EOS=0x110000
START=EOS+1
RADIX=1<<21
UNIFORM=1/(0x110000-2048+1)
VARIANTS=('CURRENT','TRUE','SHUFFLE','TOKEN','JAMO','UNDIR')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dataset():
    source=ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl'
    docs=[json.loads(x) for x in source.read_text(encoding='utf8').splitlines()]
    authors=sorted({d['author_key_sha256'] for d in docs})
    parts={}
    for ai,actor in enumerate(authors):
        members=sorted((i for i,d in enumerate(docs) if d['author_key_sha256']==actor),key=lambda i:docs[i]['id'])
        grow=max(1,int(.8*len(members)))
        for j,i in enumerate(members):
            parts[i]=2 if ai<2 else 0 if j<grow else 1
    words=['']; word_map={'':0}
    prefixes=['']; prefix_map={'':0}
    cols=defaultdict(list); seen_by_doc=[]
    def intern(value,values,mapping):
        if value not in mapping:
            mapping[value]=len(values); values.append(value)
        return mapping[value]
    for di,d in enumerate(docs):
        history=[]; token=[]; prev=prev2=START; seen=set()
        text='\n'.join(d['forms'])
        for offset in range(len(text)+1):
            value=text[offset] if offset<len(text) else None
            y=EOS if value is None else ord(value)
            assert not 0xd800<=y<=0xdfff
            active=len(history)>=2 and len(token)<=4 and all('가'<=c<='힣' for c in token)
            a=b=u=0; q=-1
            if active:
                a,b=history[-2:]
                u=intern(''.join(token),prefixes,prefix_map); q=len(token)
            for name,v in (('doc',di),('part',parts[di]),('y',y),('a',a),('b',b),('u',u),('q',q),
                           ('c1',prev),('c2',prev2*RADIX+prev)):
                cols[name].append(v)
            if value is not None:
                if value.isspace():
                    end=len(token)
                    while end and not '가'<=token[end-1]<='힣': end-=1
                    complete=''.join(token[:end])
                    if complete and all('가'<=c<='힣' for c in complete):
                        wid=intern(complete,words,word_map)
                        seen.add(wid); history.append(wid); history=history[-8:]
                    token=[]
                else: token.append(value)
                prev2,prev=prev,y
        seen_by_doc.append(sorted(seen))
    assert len(docs)==106 and len(cols['y'])==197846
    assert len(words)<=65535 and len(prefixes)<=65535 and len(set(cols['c2']))<=65535
    data={k:np.asarray(v,dtype=np.int64 if k=='q' else np.uint64) for k,v in cols.items()}
    metadata={'documents':[{'id':d['id'],'author':d['author_key_sha256'],'part':parts[i],
                           'completed_word_ids':seen_by_doc[i]} for i,d in enumerate(docs)],
              'authors':authors,'words':len(words),'prefixes':len(prefixes),'contexts':len(set(cols['c2']))}
    return data,words,metadata

class Table:
    def __init__(self,address,target):
        self.address,self.total,inv=np.array([]),np.array([]),None
        self.address,inv,self.total=np.unique(address,return_inverse=True,return_counts=True)
        self.key,self.count=np.unique(inv.astype(np.uint64)*RADIX+target,return_counts=True)
    def lookup(self,address,target):
        i=np.searchsorted(self.address,address)
        safe=np.minimum(i,len(self.address)-1)
        valid=(i<len(self.address)) & (self.address[safe]==address)
        key=safe.astype(np.uint64)*RADIX+target
        j=np.searchsorted(self.key,key); sj=np.minimum(j,len(self.key)-1)
        good=valid & (j<len(self.key)) & (self.key[sj]==key)
        return np.where(good,self.count[sj],0),np.where(valid,self.total[safe],0)
    def p(self,address,target,parent,alpha):
        c,n=self.lookup(address,target)
        return (c+alpha*parent)/(n+alpha)
    def save(self,out,prefix):
        for name in ('address','total','key','count'): out[prefix+'_'+name]=getattr(self,name)

def addresses(data,name):
    if name=='RECENT': return data['b']*65536+data['u']
    if name=='PAIR': return (data['a']*65536+data['b'])*65536+data['u']
    return data[name]

def base_model(data,grow):
    g=grow; y=data['y'][g]; active=data['q'][g]>=0
    return {'U':Table(np.zeros(len(y),dtype=np.uint64),y),
            'c1':Table(data['c1'][g],y),'c2':Table(data['c2'][g],y),
            'u':Table(data['u'][g][active],y[active]),
            'RECENT':Table(addresses(data,'RECENT')[g][active],y[active]),
            'PAIR':Table(addresses(data,'PAIR')[g][active],y[active])}

def base_predictions(data,indices,tables):
    y=data['y'][indices]; act=data['q'][indices]>=0
    p=tables['U'].p(np.zeros(len(y),dtype=np.uint64),y,UNIFORM,1)
    for name in ('c1','c2'): p=tables[name].p(data[name][indices],y,p,16)
    p[act]=tables['u'].p(data['u'][indices][act],y[act],p[act],32)
    recent=p.copy(); pair=p.copy()
    recent[act]=tables['RECENT'].p(addresses(data,'RECENT')[indices][act],y[act],p[act],32)
    pair[act]=tables['PAIR'].p(addresses(data,'PAIR')[indices][act],y[act],recent[act],32)
    return {'BASE':p,'RECENT':recent,'PAIR':pair}

def codebooks():
    canonical=[int(encode_syllable(chr(0xac00+i)),2) for i in range(11172)]
    perm=list(range(11172)); random.Random(2601).shuffle(perm)
    shuffled=[canonical[i] for i in perm]
    rng=random.Random(2602); tokens=[]; used=set()
    while len(tokens)<11172:
        value=rng.getrandbits(58)
        if value not in used: used.add(value); tokens.append(value)
    jamo=[]
    for i in range(11172):
        c=i//588; v=i%588//28; t=i%28
        jamo.append((1<<c)|(1<<(19+v))|(1<<(40+t)))
    assert all(len(set(x))==11172 for x in (canonical,shuffled,tokens,jamo))
    return {'TRUE':canonical,'SHUFFLE':shuffled,'TOKEN':tokens,'JAMO':jamo}

def word_codes(words,book):
    values=[]
    for word in words:
        value=0
        for c in word: value|=book[ord(c)-0xac00]
        values.append(value)
    return np.asarray([v&((1<<64)-1) for v in values],dtype=np.uint64),np.asarray([v>>64 for v in values],dtype=np.uint64)

def features(data,indices,words,variant,books,swap=False):
    book=books[variant if variant in books else 'TRUE']
    lo,hi=word_codes(words,book)
    a=data['b' if swap else 'a'][indices]; b=data['a' if swap else 'b'][indices]
    al,bl,ah,bh=lo[a],lo[b],hi[a],hi[b]
    lens=np.asarray([len(w) for w in words],dtype=np.uint32); la,lb=lens[a],lens[b]
    width=68 if variant=='JAMO' else 58
    columns=[]; defs=[]
    kinds=('B',) if variant=='CURRENT' else ('OR','AND','XOR') if variant=='UNDIR' else ('B','A','UP','DOWN')
    for kind in kinds:
        if kind=='B': l,h=bl,bh
        elif kind=='A': l,h=al,ah
        elif kind=='UP': l,h=al&~bl,ah&~bh
        elif kind=='DOWN': l,h=bl&~al,bh&~ah
        elif kind=='OR': l,h=al|bl,ah|bh
        elif kind=='AND': l,h=al&bl,ah&bh
        else: l,h=al^bl,ah^bh
        for bit in range(width):
            columns.append(((l if bit<64 else h)>>(bit if bit<64 else bit-64))&1)
            defs.append([kind,bit])
    length_kinds=('LB',) if variant=='CURRENT' else ('MIN','MAX') if variant=='UNDIR' else ('LB','LA')
    for kind in length_kinds:
        value=lb if kind=='LB' else la if kind=='LA' else np.minimum(la,lb) if kind=='MIN' else np.maximum(la,lb)
        for threshold in (1,2,3,4):
            columns.append(value<=threshold); defs.append([kind,threshold])
    return np.asarray(columns,dtype=np.uint8).T.copy(),defs

def nlogn(values):
    v=values[values>0]
    return float(np.sum(v*np.log2(v)))

def grow_tree(X,u,y):
    nodes=[]; tables={}
    def build(rows,depth):
        ni=len(nodes); node={'id':ni,'depth':depth,'n':len(rows),'feature':None}; nodes.append(node)
        if ni: tables[ni]=Table(u[rows],y[rows])
        if depth==3 or len(rows)<1024: return ni
        _,inv=np.unique(u[rows]*RADIX+y[rows],return_inverse=True)
        total=np.bincount(inv).astype(float)
        parents=np.bincount(u[rows].astype(np.int64)).astype(float)
        parent_score=nlogn(total)-nlogn(parents)
        best_gain=0.; best=None
        for feature in range(X.shape[1]):
            flag=X[rows,feature].astype(float); size=int(flag.sum())
            if min(size,len(rows)-size)<512: continue
            right=np.bincount(inv,weights=flag,minlength=len(total))
            rn=np.bincount(u[rows].astype(np.int64),weights=flag,minlength=len(parents))
            gain=nlogn(right)+nlogn(total-right)-nlogn(rn)-nlogn(parents-rn)-parent_score
            if gain>best_gain+1e-9: best_gain,best=gain,feature
        penalty=math.log2(X.shape[1])+math.log2(len(rows))+1
        node.update(best_gain_bits=best_gain,split_penalty_bits=penalty)
        if best is not None and best_gain>penalty:
            node['feature']=best
            flag=X[rows,best].astype(bool)
            node['left']=build(rows[~flag],depth+1); node['right']=build(rows[flag],depth+1)
        return ni
    build(np.arange(len(y)),0)
    assert len(nodes)<=15 and sum(n['feature'] is not None for n in nodes)<=7
    return nodes,tables

def tree_prediction(X,u,y,base,nodes,tables):
    output=base.copy()
    def walk(ni,rows):
        if ni: output[rows]=tables[ni].p(u[rows],y[rows],output[rows],32)
        node=nodes[ni]
        if node['feature'] is not None:
            flag=X[rows,node['feature']].astype(bool)
            walk(node['left'],rows[~flag]); walk(node['right'],rows[flag])
    walk(0,np.arange(len(y)))
    return output

def gamma_from_evidence(evidence):
    return 1/(1+np.exp2(np.clip(10-np.asarray(evidence),-1023,1023)))

def summarize(loss,data,dev,newword):
    result={}; q=data['q'][dev]; active=q>=0
    for name,v in loss.items():
        result[name]={'bpc':float(v.mean()),'bits':float(v.sum()),
                      'active_bits_per_position':float(v[active].mean()),
                      'nonempty_bits_per_position':float(v[q>0].mean()),
                      'new_word_bits_per_position':float(v[newword].mean()),
                      'new_word_nonempty_bits_per_position':float(v[newword & (q>0)].mean())}
    return result

def decide(metrics,ci,input_pass):
    baselines=('BASE','RECENT','PAIR','CURRENT','UNDIR')
    best=min(baselines,key=lambda k:metrics[k]['bpc'])
    gains={k:metrics[k]['bpc']-metrics['TRUE']['bpc'] for k in (*baselines,'SHUFFLE','TOKEN','JAMO','SWAP')}
    layers={k:metrics['CURRENT'][k]-metrics['TRUE'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}
    passed=(gains[best]>=.002 and ci['lower']>0 and all(x>=.005 for x in layers.values())
            and all(gains[k]>=.002 for k in ('SHUFFLE','TOKEN','SWAP')))
    signal=gains['CURRENT']>0 and any(x>0 for x in layers.values())
    status='INCONCLUSIVE_INPUT_SAMPLE' if not input_pass else 'RELATION_SHARING_SIGNAL_DEV' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'
    return status,{'best_comparator':best,'full_bpc_gains':gains,'layer_current_gains':layers,'all_gates_pass':passed}

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    for item in lock['files']: assert sha(Path(item['path']))==item['sha256']
    assert json.loads((ROOT/'_glim_natural_source_b25_20261001/AUDIT.json').read_text())['status']=='PASS'
    data,words,metadata=dataset(); grow=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ga=grow[data['q'][grow]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]
    tables=base_model(data,grow)
    bp_cal=base_predictions(data,cal,tables); bp_dev=base_predictions(data,dev,tables)
    poscal=np.flatnonzero(data['q'][cal]>=0); posdev=np.flatnonzero(data['q'][dev]>=0)
    predictions=dict(bp_dev); rawmetrics={}; models={}; arrays={}; books=codebooks()
    for name,t in tables.items(): t.save(arrays,'BASE_'+name)
    gate={}; stats={}
    for variant in VARIANTS:
        X,defs=features(data,ga,words,variant,books)
        nodes,nt=grow_tree(X,data['u'][ga],data['y'][ga]); del X
        models[variant]={'nodes':nodes,'features':defs}
        for ni,t in nt.items(): t.save(arrays,variant+'_'+str(ni))
        xc,_=features(data,ca,words,variant,books)
        pc=tree_prediction(xc,data['u'][ca],data['y'][ca],bp_cal['BASE'][poscal],nodes,nt); del xc
        q=data['q'][ca]; evidence=[float(np.log2(pc[q==i]/bp_cal['BASE'][poscal][q==i]).sum()) for i in range(5)]
        gamma=gamma_from_evidence(evidence)
        gate[variant]={'evidence_bits':evidence,'gamma':gamma.tolist(),'local_cal_positions_by_q':[int((q==i).sum()) for i in range(5)]}
        xd,_=features(data,da,words,variant,books)
        pd=tree_prediction(xd,data['u'][da],data['y'][da],bp_dev['BASE'][posdev],nodes,nt); del xd
        full=bp_dev['BASE'].copy(); qd=data['q'][da]
        full[posdev]=(1-gamma[qd])*full[posdev]+gamma[qd]*pd
        predictions[variant]=full
        raw=bp_dev['BASE'].copy(); raw[posdev]=pd; rawmetrics[variant]=float((-np.log2(raw)).mean())
        if variant in ('TRUE','UNDIR'):
            sx,_=features(data,da,words,variant,books,swap=True)
            sp=tree_prediction(sx,data['u'][da],data['y'][da],bp_dev['BASE'][posdev],nodes,nt); del sx
            swapped=bp_dev['BASE'].copy(); swapped[posdev]=(1-gamma[qd])*swapped[posdev]+gamma[qd]*sp
            if variant=='TRUE': predictions['SWAP']=swapped
            else: assert np.array_equal(full,swapped)
        stats[variant]={'feature_candidates':len(defs),'internal_nodes':sum(n['feature'] is not None for n in nodes),
                        'stored_output_entries':sum(len(t.key) for t in nt.values()),
                        'logical_array_bytes':sum(sum(getattr(t,k).nbytes for k in ('address','total','key','count')) for t in nt.values())}
    for value in predictions.values(): assert np.all((value>0)&(value<=1)&np.isfinite(value))
    trainwords=set().union(*(set(d['completed_word_ids']) for d in metadata['documents'] if d['part']==0))
    newword=np.array([q>=0 and (a not in trainwords or b not in trainwords) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])])
    newids=(set(data['a'][dev][newword])|set(data['b'][dev][newword]))-trainwords
    counts={'grow_symbols':len(grow),'local_cal_symbols':len(cal),'dev_symbols':len(dev),
            'grow_documents':len(set(data['doc'][grow])),'local_cal_documents':len(set(data['doc'][cal])),
            'dev_documents':len(set(data['doc'][dev])),'dev_author_keys':2,'dev_active_positions':len(da),
            'new_word_positions':int(newword.sum()),'new_word_documents':len(set(data['doc'][dev][newword])),
            'new_word_values':len(newids),'new_word_nonempty_positions':int((newword&(data['q'][dev]>0)).sum())}
    input_pass=(counts['dev_documents']>=20 and len(dev)>=30000 and counts['new_word_positions']>=500
                and counts['new_word_documents']>=8 and len(newids)>=20 and counts['new_word_nonempty_positions']>=200)
    loss={k:-np.log2(v) for k,v in predictions.items()}; metrics=summarize(loss,data,dev,newword)
    comparator=min(('BASE','RECENT','PAIR','CURRENT','UNDIR'),key=lambda k:metrics[k]['bpc'])
    rows=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di
        rows.append({'doc_index':int(di),'n':int(mask.sum()),'bits':{k:float(v[mask].sum()) for k,v in loss.items()}})
    den=np.array([r['n'] for r in rows]); gains=np.array([r['bits'][comparator]-r['bits']['TRUE'] for r in rows])
    picks=np.random.default_rng(2603).integers(0,len(rows),size=(1000,len(rows)))
    estimates=gains[picks].sum(axis=1)/den[picks].sum(axis=1)
    ci={'lower':float(np.quantile(estimates,.025)),'upper':float(np.quantile(estimates,.975)),
        'positive_documents':int((gains>0).sum()),'negative_documents':int((gains<0).sum()),'comparator':comparator}
    status,gates=decide(metrics,ci,input_pass)
    result={'status':status,'claim_boundary':'B25 FIT internal author-separated development; no final LM/GLIM exclusivity claim',
            'counts':counts,'input_pass':input_pass,'metrics':metrics,'raw_tree_bpc':rawmetrics,'gate':gate,
            'tree_storage':stats,'base_storage':{k:{'output_entries':len(t.key),'address_entries':len(t.address),
            'logical_array_bytes':sum(getattr(t,f).nbytes for f in ('address','total','key','count'))} for k,t in tables.items()},
            'document_ci':ci,'gates':gates,'documents':rows,'metadata':metadata,'UNDIR_swap_exact':True}
    (HERE/'MODEL.json').write_text(json.dumps(models,indent=2),encoding='utf8')
    np.savez(HERE/'TABLES.npz',**arrays)
    result['model_sha256']=sha(HERE/'MODEL.json'); result['tables_sha256']=sha(HERE/'TABLES.npz')
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('status','counts','raw_tree_bpc','document_ci','gates','tree_storage')}))

if __name__=='__main__': main()
