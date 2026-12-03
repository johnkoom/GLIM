"""Independent string-state, Counter-ledger and conditional-KL audit for B26."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import hashlib,json,math,random,re,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
R=1<<21; EOS=0x110000; START=EOS+1; UNIFORM=1/(0x110000-2048+1)

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def reconstruct():
    docs=[json.loads(line) for line in (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').read_text(encoding='utf8').splitlines()]
    actors=sorted({d['author_key_sha256'] for d in docs}); assignment={}
    for i,actor in enumerate(actors):
        group=sorted([(d['id'],j) for j,d in enumerate(docs) if d['author_key_sha256']==actor])
        for order,(_,j) in enumerate(group): assignment[j]=2 if i<2 else 0 if order<max(1,math.floor(.8*len(group))) else 1
    words=['']; wordids={'':0}; prefixes=['']; prefixids={'':0}; events=[]; details=[]
    def number(s,vals,index):
        if s not in index: index[s]=len(vals); vals.append(s)
        return index[s]
    for di,d in enumerate(docs):
        history=[]; current=''; past=[START,START]; seen=set()
        for c in list('\n'.join(d['forms']))+[None]:
            target=EOS if c is None else ord(c)
            assert not 0xd800<=target<=0xdfff
            eligible=(len(history)>=2 and len(current)<=4 and (not current or re.fullmatch('[가-힣]+',current)))
            if eligible: a,b=history[-2:]; u=number(current,prefixes,prefixids); q=len(current)
            else: a=b=u=0; q=-1
            events.append((di,assignment[di],target,a,b,u,q,past[-1],past[-2]*R+past[-1]))
            if c is not None:
                if c.isspace():
                    clean=re.sub('[^가-힣]+$','',current)
                    if re.fullmatch('[가-힣]+',clean):
                        wid=number(clean,words,wordids); seen.add(wid); history=(history+[wid])[-8:]
                    current=''
                else: current+=c
                past=[past[-1],target]
        details.append({'id':d['id'],'author':d['author_key_sha256'],'part':assignment[di],'completed_word_ids':sorted(seen)})
    matrix=np.asarray(events,dtype=np.int64)
    data={k:matrix[:,i] for i,k in enumerate(('doc','part','y','a','b','u','q','c1','c2'))}
    meta={'documents':details,'authors':actors,'words':len(words),'prefixes':len(prefixes),'contexts':len(set(data['c2']))}
    return data,words,meta

def books():
    canonical=[encode_syllable(chr(0xac00+i)) for i in range(11172)]
    order=list(range(11172)); random.Random(2601).shuffle(order)
    rng=random.Random(2602); token=[]; used=set()
    while len(token)<11172:
        x=rng.getrandbits(58)
        if x not in used: used.add(x); token.append(format(x,'058b'))
    jamo=[]
    for i in range(11172):
        bits=['0']*68
        for p in (i//588,19+i%588//28,40+i%28): bits[p]='1'
        jamo.append(''.join(reversed(bits)))
    assert all(len(set(v))==11172 for v in (canonical,token,jamo))
    return {'TRUE':canonical,'SHUFFLE':[canonical[i] for i in order],'TOKEN':token,'JAMO':jamo}

def feature_matrix(data,indices,words,variant,cb,swap=False):
    codes=cb[variant if variant in cb else 'TRUE']; width=68 if variant=='JAMO' else 58
    memberships=np.zeros((len(words),width),dtype=np.uint8)
    for wi,word in enumerate(words):
        for c in word:
            membership=[int(b) for b in reversed(codes[ord(c)-0xac00])]
            memberships[wi]|=np.asarray(membership,dtype=np.uint8)
    a=memberships[data['b' if swap else 'a'][indices]]; b=memberships[data['a' if swap else 'b'][indices]]
    feature=[]; descriptions=[]
    kinds=('B',) if variant=='CURRENT' else ('OR','AND','XOR') if variant=='UNDIR' else ('B','A','UP','DOWN')
    for kind in kinds:
        values=b if kind=='B' else a if kind=='A' else a*(1-b) if kind=='UP' else b*(1-a) if kind=='DOWN' else np.maximum(a,b) if kind=='OR' else np.minimum(a,b) if kind=='AND' else (a!=b).astype(np.uint8)
        for bit in range(width): feature.append(values[:,bit]); descriptions.append([kind,bit])
    sizes=np.asarray([len(word) for word in words]); la=sizes[data['b' if swap else 'a'][indices]]; lb=sizes[data['a' if swap else 'b'][indices]]
    for kind in (('LB',) if variant=='CURRENT' else ('MIN','MAX') if variant=='UNDIR' else ('LB','LA')):
        length=lb if kind=='LB' else la if kind=='LA' else np.minimum(la,lb) if kind=='MIN' else np.maximum(la,lb)
        for t in (1,2,3,4): feature.append(length<=t); descriptions.append([kind,t])
    return np.column_stack(feature).astype(np.uint8),descriptions

def ledger(address,target): return Counter((int(a),int(y)) for a,y in zip(address,target))

def verify_table(counts,archive,label):
    totals=Counter()
    for (address,y),n in counts.items(): totals[address]+=n
    addresses=sorted(totals); ids={a:i for i,a in enumerate(addresses)}
    pairs=sorted((ids[a]*R+y,n) for (a,y),n in counts.items())
    expected={'address':addresses,'total':[totals[a] for a in addresses],
              'key':[k for k,n in pairs],'count':[n for k,n in pairs]}
    for key,values in expected.items(): assert np.array_equal(archive[label+'_'+key],np.asarray(values)),label+'_'+key
    return totals

def probability(counts,totals,address,target,parent,alpha):
    ps=np.full(len(target),parent) if np.isscalar(parent) else parent
    return np.asarray([(counts.get((int(a),int(y)),0)+alpha*p)/(totals.get(int(a),0)+alpha) for a,y,p in zip(address,target,ps)])

def address(data,name):
    if name=='RECENT': return data['b']*65536+data['u']
    if name=='PAIR': return data['a']*(65536**2)+data['b']*65536+data['u']
    return data[name]

def check_tree(X,u,y,nodes,archive,variant):
    tables={}; totals={}; seen=set()
    def inspect(ni,rows,depth):
        assert ni not in seen; seen.add(ni)
        node=nodes[ni]
        assert node['id']==ni and node['depth']==depth and node['n']==len(rows)
        if ni:
            counts=ledger(u[rows],y[rows]); tables[ni]=counts
            totals[ni]=verify_table(counts,archive,variant+'_'+str(ni))
        if depth<3 and len(rows)>=1024:
            keys,inv=np.unique(u[rows]*R+y[rows],return_inverse=True)
            contexts,qi=np.unique(u[rows],return_inverse=True)
            key_context=np.searchsorted(contexts,keys//R)
            all_y=np.bincount(inv).astype(float); all_u=np.bincount(qi).astype(float)
            gains=[]
            for fi in range(X.shape[1]):
                flags=X[rows,fi]; amount=int(flags.sum())
                if min(amount,len(rows)-amount)<512: gains.append(0.); continue
                right_y=np.bincount(inv,weights=flags,minlength=len(all_y)); right_u=np.bincount(qi,weights=flags,minlength=len(all_u))
                gain=0.
                for child_y,child_u in ((right_y,right_u),(all_y-right_y,all_u-right_u)):
                    keep=child_y>0
                    ratio=(child_y[keep]/child_u[key_context[keep]])/(all_y[keep]/all_u[key_context[keep]])
                    gain+=float(np.sum(child_y[keep]*np.log2(ratio)))
                gains.append(gain)
            best=max([0.]+gains); penalty=math.log2(X.shape[1])+math.log2(len(rows))+1
            assert abs(node['best_gain_bits']-best)<1e-7
            assert abs(node['split_penalty_bits']-penalty)<1e-10
            if node['feature'] is None: assert best<=penalty+1e-7
            else: assert gains[node['feature']]>=best-1e-7 and gains[node['feature']]>penalty
        else: assert node['feature'] is None
        if node['feature'] is not None:
            f=X[rows,node['feature']].astype(bool)
            assert min(int(f.sum()),int((~f).sum()))>=512
            inspect(node['left'],rows[~f],depth+1); inspect(node['right'],rows[f],depth+1)
            assert nodes[node['left']]['n']+nodes[node['right']]['n']==node['n']
    inspect(0,np.arange(len(y)),0)
    assert seen==set(range(len(nodes))) and len(nodes)<=15 and sum(n['feature'] is not None for n in nodes)<=7
    return tables,totals

def tree_p(X,u,y,parent,nodes,tables,totals):
    p=parent.copy()
    def travel(i,selected):
        if i: p[selected]=probability(tables[i],totals[i],u[selected],y[selected],p[selected],32)
        node=nodes[i]
        if node['feature'] is not None:
            f=X[selected,node['feature']].astype(bool)
            travel(node['left'],selected[~f]); travel(node['right'],selected[f])
    travel(0,np.arange(len(y)))
    return p

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); models=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    assert sha(HERE/'MODEL.json')==result['model_sha256'] and sha(HERE/'TABLES.npz')==result['tables_sha256']
    data,words,meta=reconstruct(); assert meta==result['metadata']
    assert len(data['y'])==197846
    g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]
    pc=np.flatnonzero(data['q'][cal]>=0); pd=np.flatnonzero(data['q'][dev]>=0)
    archive=np.load(HERE/'TABLES.npz',allow_pickle=False); tables={}; totals={}
    for name in ('U','c1','c2','u','RECENT','PAIR'):
        rows=g if name in ('U','c1','c2') else ga
        addr=np.zeros(len(rows),dtype=np.int64) if name=='U' else address(data,name)[rows]
        tables[name]=ledger(addr,data['y'][rows]); totals[name]=verify_table(tables[name],archive,'BASE_'+name)
    def baseline(indices):
        target=data['y'][indices]; p=probability(tables['U'],totals['U'],np.zeros(len(indices)),target,UNIFORM,1)
        for name in ('c1','c2'): p=probability(tables[name],totals[name],data[name][indices],target,p,16)
        act=np.flatnonzero(data['q'][indices]>=0)
        p[act]=probability(tables['u'],totals['u'],data['u'][indices][act],target[act],p[act],32)
        recent=p.copy(); pair=p.copy()
        recent[act]=probability(tables['RECENT'],totals['RECENT'],address(data,'RECENT')[indices][act],target[act],p[act],32)
        pair[act]=probability(tables['PAIR'],totals['PAIR'],address(data,'PAIR')[indices][act],target[act],recent[act],32)
        return {'BASE':p,'RECENT':recent,'PAIR':pair}
    bc=baseline(cal); bd=baseline(dev); predictions=dict(bd); cb=books()
    checked={}
    for variant,model in models.items():
        X,defs=feature_matrix(data,ga,words,variant,cb); assert defs==model['features']
        nt,ns=check_tree(X,data['u'][ga],data['y'][ga],model['nodes'],archive,variant); del X
        X,_=feature_matrix(data,ca,words,variant,cb)
        cp=tree_p(X,data['u'][ca],data['y'][ca],bc['BASE'][pc],model['nodes'],nt,ns); del X
        qc=data['q'][ca]; evidence=np.asarray([np.log2(cp[qc==i]/bc['BASE'][pc][qc==i]).sum() for i in range(5)])
        assert np.allclose(evidence,result['gate'][variant]['evidence_bits'],rtol=0,atol=1e-8)
        gamma=1/(1+np.exp2(np.clip(10-evidence,-1023,1023)))
        assert np.allclose(gamma,result['gate'][variant]['gamma'],rtol=0,atol=1e-10)
        assert [(qc==i).sum() for i in range(5)]==result['gate'][variant]['local_cal_positions_by_q']
        X,_=feature_matrix(data,da,words,variant,cb)
        dp=tree_p(X,data['u'][da],data['y'][da],bd['BASE'][pd],model['nodes'],nt,ns); del X
        raw=bd['BASE'].copy(); raw[pd]=dp
        assert abs((-np.log2(raw)).mean()-result['raw_tree_bpc'][variant])<1e-10
        final=bd['BASE'].copy(); qd=data['q'][da]; final[pd]=(1-gamma[qd])*final[pd]+gamma[qd]*dp
        predictions[variant]=final
        if variant in ('TRUE','UNDIR'):
            X,_=feature_matrix(data,da,words,variant,cb,True)
            sp=tree_p(X,data['u'][da],data['y'][da],bd['BASE'][pd],model['nodes'],nt,ns); del X
            sf=bd['BASE'].copy(); sf[pd]=(1-gamma[qd])*sf[pd]+gamma[qd]*sp
            if variant=='TRUE': predictions['SWAP']=sf
            else: assert np.array_equal(final,sf)
        checked[variant]={'nodes':len(model['nodes']),'best_splits_and_counter_ledgers':'PASS'}
        del nt,ns
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])])
    novelids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    counts={'grow_symbols':len(g),'local_cal_symbols':len(cal),'dev_symbols':len(dev),
            'grow_documents':len(set(data['doc'][g])),'local_cal_documents':len(set(data['doc'][cal])),
            'dev_documents':len(set(data['doc'][dev])),'dev_author_keys':2,'dev_active_positions':len(da),
            'new_word_positions':int(novel.sum()),'new_word_documents':len(set(data['doc'][dev][novel])),
            'new_word_values':len(novelids),'new_word_nonempty_positions':int((novel&(data['q'][dev]>0)).sum())}
    assert counts==result['counts']
    input_pass=counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and counts['new_word_documents']>=8 and len(novelids)>=20 and counts['new_word_nonempty_positions']>=200
    assert bool(input_pass)==result['input_pass']
    losses={name:-np.log2(p) for name,p in predictions.items()}
    masks={'active_bits_per_position':data['q'][dev]>=0,'nonempty_bits_per_position':data['q'][dev]>0,
           'new_word_bits_per_position':novel,'new_word_nonempty_bits_per_position':novel&(data['q'][dev]>0)}
    for name,v in losses.items():
        assert np.all(np.isfinite(v)) and np.all(v>=0)
        expected={'bpc':v.mean(),'bits':v.sum(),**{k:v[m].mean() for k,m in masks.items()}}
        for k,value in expected.items(): assert abs(value-result['metrics'][name][k])<1e-8,(name,k)
    for row in result['documents']:
        mask=data['doc'][dev]==row['doc_index']; assert int(mask.sum())==row['n']
        for k,v in losses.items(): assert abs(v[mask].sum()-row['bits'][k])<1e-8
    comparisons=('BASE','RECENT','PAIR','CURRENT','UNDIR')
    best=min(comparisons,key=lambda k:result['metrics'][k]['bpc']); assert best==result['document_ci']['comparator']
    rows=result['documents']; size=np.asarray([r['n'] for r in rows]); delta=np.asarray([r['bits'][best]-r['bits']['TRUE'] for r in rows])
    rng=np.random.default_rng(2603); samples=[]
    for _ in range(1000):
        ii=rng.integers(0,len(rows),size=len(rows)); samples.append(delta[ii].sum()/size[ii].sum())
    assert np.allclose(np.quantile(samples,[.025,.975]),[result['document_ci']['lower'],result['document_ci']['upper']],rtol=0,atol=1e-10)
    assert int((delta>0).sum())==result['document_ci']['positive_documents'] and int((delta<0).sum())==result['document_ci']['negative_documents']
    metrics=result['metrics']; gains={k:metrics[k]['bpc']-metrics['TRUE']['bpc'] for k in (*comparisons,'SHUFFLE','TOKEN','JAMO','SWAP')}
    layers={k:metrics['CURRENT'][k]-metrics['TRUE'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}
    passed=gains[best]>=.002 and result['document_ci']['lower']>0 and all(v>=.005 for v in layers.values()) and all(gains[k]>=.002 for k in ('SHUFFLE','TOKEN','SWAP'))
    signal=gains['CURRENT']>0 and any(v>0 for v in layers.values())
    status='INCONCLUSIVE_INPUT_SAMPLE' if not input_pass else 'RELATION_SHARING_SIGNAL_DEV' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'
    assert status==result['status'] and bool(passed)==result['gates']['all_gates_pass']
    assert gains==result['gates']['full_bpc_gains'] and layers==result['gates']['layer_current_gains']
    audit={'status':'PASS','source_and_code_hashes':'PASS','independent_state_and_partition':'PASS',
           'all_node_counter_ledgers_and_conditional_KL_splits':checked,'frozen_probabilities_and_gate':'PASS',
           'document_metrics_CI_and_prespecified_verdict':'PASS','positive_normalized_joint_probability':'positive base plus normalized count/backoff/mixture algebra',
           'UNDIR_swap_exact':True,'result_sha256':sha(HERE/'RESULT.json')}
    (HERE/'AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8'); print(json.dumps(audit))

if __name__=='__main__': main()
