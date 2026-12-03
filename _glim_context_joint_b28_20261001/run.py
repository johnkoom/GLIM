"""B28 conditional joint-mask tree over prefix AND raw 2-char context."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,itertools,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('b26_helpers',ROOT/'_glim_bit_mask_tree_b26_20261001/run.py')
old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
MODELS={'CURRENT_SINGLE':('CURRENT',False),'CURRENT_JOINT':('CURRENT',True),'TRUE_SINGLE':('TRUE',False),
        'TRUE_JOINT':('TRUE',True),'SHUFFLE_JOINT':('SHUFFLE',True),'TOKEN_JOINT':('TOKEN',True),
        'JAMO_JOINT':('JAMO',True),'UNDIR_JOINT':('UNDIR',True)}
BASE_NAMES=('BASE','RECENT','PAIR','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT')

def family(defs,variant,joint):
    out=[(i,) for i in range(len(defs))]
    if not joint: return out
    positions={tuple(d):i for i,d in enumerate(defs)}
    fields=((0,19),(19,40),(40,68)) if variant=='JAMO' else ((0,18),(18,23),(23,33),(33,37),(37,53),(53,58))
    kinds=('B',) if variant=='CURRENT' else ('OR','AND','XOR') if variant=='UNDIR' else ('B','A')
    for kind in kinds:
        for low,high in fields:
            for bit in range(low,high-1): out.append(tuple(sorted((positions[kind,bit],positions[kind,bit+1]))))
    cross=tuple(itertools.combinations(kinds,2)) if variant=='UNDIR' else () if variant=='CURRENT' else (('A','B'),)
    width=68 if variant=='JAMO' else 58
    for a,b in cross:
        for bit in range(width): out.append(tuple(sorted((positions[a,bit],positions[b,bit]))))
    assert len(out)==len(set(out)) and len(out)<=512
    return out

def code(X,rows,fs):
    value=np.zeros(len(rows),dtype=np.uint8)
    for i,f in enumerate(fs): value|=X[rows,f]<<i
    return value

def train(X,K,y,candidates):
    nodes=[]; tables={}; leaf_budget=[1]
    def build(rows,depth):
        ni=len(nodes); node={'id':ni,'n':len(rows),'depth':depth,'features':None}; nodes.append(node)
        winner=None; best=0.
        if depth<3 and len(rows)>=1024:
            _,ci=np.unique(K[rows],return_inverse=True)
            _,inv=np.unique(ci.astype(np.uint64)*old.RADIX+y[rows],return_inverse=True)
            parent_y=np.bincount(inv).astype(float); parent_k=np.bincount(ci).astype(float)
            parent=old.nlogn(parent_y)-old.nlogn(parent_k)
            for fs in candidates:
                groups=code(X,rows,fs); sizes=np.bincount(groups,minlength=4); present=np.flatnonzero(sizes)
                width=len(present)
                if width<2 or leaf_budget[0]+width-1>8 or sizes[present].min()<512: continue
                cy=np.bincount(inv*4+groups,minlength=len(parent_y)*4)
                ck=np.bincount(ci*4+groups,minlength=len(parent_k)*4)
                gain=old.nlogn(cy)-old.nlogn(ck)-parent
                penalty=math.log2(len(candidates))+math.log2(len(rows))+1
                score=gain/(width-1)-penalty
                if score>best+1e-9: best=score; winner=(fs,groups,present,gain,penalty)
        if winner:
            fs,groups,present,gain,penalty=winner; leaf_budget[0]+=len(present)-1
            node.update(features=list(fs),score=best,gain_bits=gain,penalty=penalty,
                        children={str(int(k)):build(rows[groups==k],depth+1) for k in present})
        elif ni: tables[ni]=old.Table(K[rows],y[rows])
        return ni
    build(np.arange(len(y)),0)
    assert leaf_budget[0]<=8
    return nodes,tables

def predict(X,K,y,base,nodes,tables):
    p=base.copy()
    def walk(ni,rows):
        node=nodes[ni]
        if node['features'] is None:
            if ni: p[rows]=tables[ni].p(K[rows],y[rows],base[rows],32)
            return
        groups=code(X,rows,node['features'])
        for key,child in node['children'].items(): walk(child,rows[groups==int(key)])
    walk(0,np.arange(len(y)))
    return p

def decide(metrics,ci,input_pass):
    best=min(BASE_NAMES,key=lambda k:metrics[k]['bpc'])
    gains={k:metrics[k]['bpc']-metrics['TRUE_JOINT']['bpc'] for k in (*BASE_NAMES,'TRUE_SINGLE','SHUFFLE_JOINT','TOKEN_JOINT','JAMO_JOINT','SWAP')}
    layers={k:metrics['CURRENT_JOINT'][k]-metrics['TRUE_JOINT'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}
    passed=gains[best]>=.002 and ci['lower']>0 and gains['TRUE_SINGLE']>=.002 and all(v>=.005 for v in layers.values()) and all(gains[k]>=.002 for k in ('SHUFFLE_JOINT','TOKEN_JOINT','SWAP'))
    signal=gains['CURRENT_JOINT']>0 and any(v>0 for v in layers.values())
    status='INCONCLUSIVE_INPUT_SAMPLE' if not input_pass else 'RELATION_JOINT_SIGNAL_EXPLORATORY' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'
    return status,{'best_comparator':best,'full_bpc_gains':gains,'layer_current_joint_gains':layers,'all_gates_pass':bool(passed)}

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    assert all(old.sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    data,words,meta=old.dataset(); _,c2id=np.unique(data['c2'],return_inverse=True)
    assert c2id.max()<65536
    K=data['u']*65536+c2id.astype(np.uint64)
    grow=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ga=grow[data['q'][grow]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]
    pc=np.flatnonzero(data['q'][cal]>=0); pd=np.flatnonzero(data['q'][dev]>=0)
    base_tables=old.base_model(data,grow); tables=base_tables.copy()
    tables['K']=old.Table(K[ga],data['y'][ga])
    recent=data['b']*(1<<32)+K; pair=data['a']*(1<<48)+recent
    tables['RECENT_K']=old.Table(recent[ga],data['y'][ga]); tables['PAIR_K']=old.Table(pair[ga],data['y'][ga])
    def baseline(indices):
        p=old.base_predictions(data,indices,base_tables)['BASE']; act=np.flatnonzero(data['q'][indices]>=0)
        p[act]=tables['K'].p(K[indices][act],data['y'][indices][act],p[act],32)
        r=p.copy(); r[act]=tables['RECENT_K'].p(recent[indices][act],data['y'][indices][act],p[act],32)
        pp=p.copy(); pp[act]=tables['PAIR_K'].p(pair[indices][act],data['y'][indices][act],r[act],32)
        return {'BASE':p,'RECENT':r,'PAIR':pp}
    bc=baseline(cal); bd=baseline(dev); predictions=dict(bd); raw_scores={}; gates={}; models={}; storage={}; archive={}
    for name,t in tables.items(): t.save(archive,'BASE_'+name)
    books=old.codebooks()
    for name,(variant,joint) in MODELS.items():
        X,defs=old.features(data,ga,words,variant,books); candidates=family(defs,variant,joint)
        nodes,nt=train(X,K[ga],data['y'][ga],candidates); del X
        models[name]={'nodes':nodes,'features':defs,'candidates':[list(f) for f in candidates]}
        for ni,t in nt.items(): t.save(archive,name+'_'+str(ni))
        X,_=old.features(data,ca,words,variant,books); cp=predict(X,K[ca],data['y'][ca],bc['BASE'][pc],nodes,nt); del X
        cq=data['q'][ca]; evidence=[float(np.log2(cp[cq==q]/bc['BASE'][pc][cq==q]).sum()) for q in range(5)]
        gamma=old.gamma_from_evidence(evidence); gates[name]={'evidence_bits':evidence,'gamma':gamma.tolist()}
        X,_=old.features(data,da,words,variant,books); dp=predict(X,K[da],data['y'][da],bd['BASE'][pd],nodes,nt); del X
        raw=bd['BASE'].copy(); raw[pd]=dp; raw_scores[name]=float((-np.log2(raw)).mean())
        qd=data['q'][da]; p=bd['BASE'].copy(); p[pd]=(1-gamma[qd])*p[pd]+gamma[qd]*dp; predictions[name]=p
        if name in ('TRUE_JOINT','UNDIR_JOINT'):
            X,_=old.features(data,da,words,variant,books,True); sp=predict(X,K[da],data['y'][da],bd['BASE'][pd],nodes,nt); del X
            swapped=bd['BASE'].copy(); swapped[pd]=(1-gamma[qd])*swapped[pd]+gamma[qd]*sp
            if name=='TRUE_JOINT': predictions['SWAP']=swapped
            else: assert np.array_equal(swapped,p)
        selected=[n['features'] for n in nodes if n['features'] is not None]
        storage[name]={'candidate_count':len(candidates),'leaves':sum(n['features'] is None for n in nodes),
                       'selected_conditions':[[defs[f] for f in fs] for fs in selected],
                       'source_A_used':any(defs[f][0] in ('A','UP','DOWN','LA') for fs in selected for f in fs),
                       'selected_joint_nodes':sum(len(fs)>1 for fs in selected),
                       'leaf_output_entries':sum(len(t.key) for t in nt.values()),
                       'logical_array_bytes':sum(sum(getattr(t,v).nbytes for v in ('address','total','key','count')) for t in nt.values())}
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])])
    newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    counts={'grow_symbols':len(grow),'local_cal_symbols':len(cal),'dev_symbols':len(dev),'dev_documents':len(set(data['doc'][dev])),
            'dev_author_keys':2,'dev_active_positions':len(da),'new_word_positions':int(novel.sum()),
            'new_word_documents':len(set(data['doc'][dev][novel])),'new_word_values':len(newids),
            'new_word_nonempty_positions':int((novel&(data['q'][dev]>0)).sum()),'active_K_values':len(set(K[data['q']>=0]))}
    input_pass=counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and counts['new_word_documents']>=8 and len(newids)>=20 and counts['new_word_nonempty_positions']>=200
    for p in predictions.values(): assert np.all((p>0)&(p<=1)&np.isfinite(p))
    losses={k:-np.log2(p) for k,p in predictions.items()}; metrics=old.summarize(losses,data,dev,novel)
    best=min(BASE_NAMES,key=lambda k:metrics[k]['bpc']); documents=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di
        documents.append({'doc_index':int(di),'n':int(mask.sum()),'bits':{k:float(v[mask].sum()) for k,v in losses.items()}})
    n=np.asarray([d['n'] for d in documents]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in documents])
    samples=np.random.default_rng(2801).integers(0,len(documents),size=(1000,len(documents)))
    estimates=delta[samples].sum(axis=1)/n[samples].sum(axis=1)
    ci={'lower':float(np.quantile(estimates,.025)),'upper':float(np.quantile(estimates,.975)),
        'positive_documents':int((delta>0).sum()),'negative_documents':int((delta<0).sum()),'comparator':best}
    status,decision=decide(metrics,ci,bool(input_pass))
    (HERE/'MODEL.json').write_text(json.dumps(models,indent=2),encoding='utf8'); np.savez(HERE/'TABLES.npz',**archive)
    result={'status':status,'counts':counts,'input_pass':bool(input_pass),'metrics':metrics,'raw_tree_bpc':raw_scores,'gate':gates,
            'tree_storage':storage,'document_ci':ci,'gates':decision,'documents':documents,'metadata':meta,
            'model_sha256':old.sha(HERE/'MODEL.json'),'tables_sha256':old.sha(HERE/'TABLES.npz'),'UNDIR_swap_exact':True,
            'claim_boundary':'previously exposed B25 FIT/B26 DEV exploratory natural test; not independent confirmation'}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('status','counts','raw_tree_bpc','document_ci','gates','tree_storage')}))

if __name__=='__main__': main()
