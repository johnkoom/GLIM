"""Independent Unicode counters, sample reconstruction and leaf-local Read."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
NAMES=('U','c1','c2','u','RECENT'); ALPHA=(1,16,16,32,32); RADIX=1<<21; LEGAL=0x110000-2048+1
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rebuild_samples():
    docs=[json.loads(x) for x in (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').read_text(encoding='utf8').splitlines()]
    actors=sorted({d['author_key_sha256'] for d in docs}); grow=set()
    for actor in actors[2:]:
        rows=sorted((i for i,d in enumerate(docs) if d['author_key_sha256']==actor),key=lambda i:docs[i]['id']); grow.update(rows[:max(1,int(.8*len(rows)))])
    wid={'':0}; uid={'':0}; result=[]; offset=0
    for di,d in enumerate(docs):
        rows=[]; history=[]; token=[]; previous=older=0x110001; text='\n'.join(d['forms'])
        for character in list(text)+[None]:
            active=len(history)>=2 and len(token)<=4 and all(0xac00<=ord(c)<=0xd7a3 for c in token)
            u=0; b=0
            if active:
                pref=''.join(token)
                if pref not in uid: uid[pref]=len(uid)
                u=uid[pref]; b=history[-1]
            y=0x110000 if character is None else ord(character)
            if di in grow: rows.append(dict(row=offset,doc=di,doc_id=d['id'],active=active,y=y,addresses={'U':0,'c1':previous,'c2':older*RADIX+previous,'u':u,'RECENT':b*65536+u}))
            if character is not None:
                if character.isspace():
                    end=len(token)
                    while end and not 0xac00<=ord(token[end-1])<=0xd7a3: end-=1
                    word=''.join(token[:end])
                    if word and all(0xac00<=ord(c)<=0xd7a3 for c in word):
                        if word not in wid: wid[word]=len(wid)
                        history.append(wid[word]); history=history[-8:]
                    token=[]
                else: token.append(character)
                older,previous=previous,y
            offset+=1
        if di in grow and len(result)<8:
            inactive=[r for r in rows if not r['active']]; active=[r for r in rows if r['active']]
            if min(len(inactive),len(active))>=2: result.extend(inactive[:2]+active[:2])
    assert offset==197846 and len(result)==8; return result
def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); assert result['status']=='PASS_ORIGINAL_PARENT_PREFIX_COMPONENT'
    for n,h in result['hashes'].items(): assert sha(HERE/n)==h
    samples=json.loads((HERE/'SAMPLES.json').read_text(encoding='utf8')); assert samples[:8]==rebuild_samples()
    arc=np.load(ROOT/'_glim_bit_mask_tree_b26_20261001/TABLES.npz',allow_pickle=False)
    tables={n:{k:arc['BASE_'+n+'_'+k] for k in ('address','total','key','count')} for n in NAMES}
    codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes=codec['nodes']; order=codec['order']; rank=codec['rank']
    index=np.load(HERE/'INDEX.npz',allow_pickle=False); reads=np.load(HERE/'READS.npz',allow_pickle=False); counts=np.load(HERE/'COUNTS.npz',allow_pickle=False)['counts']
    assert samples[8]==dict(row=None,doc=None,doc_id='ARTIFICIAL_ALL_MISSING',active=True,y=None,addresses={n:0 if n=='U' else int(tables[n]['address'][-1])+1 for n in NAMES})
    for n,t in tables.items():
        pairs=[]
        for k,c in zip(t['key'].tolist(),t['count'].tolist()):
            a,y=divmod(k,RADIX)
            if 0xac00<=y<=0xd7a3: pairs.append((a*RADIX+int(rank[y-0xac00]),c))
        pairs.sort(); assert np.array_equal(index[n+'_key'],[a for a,b in pairs]); assert np.array_equal(index[n+'_prefix'],[0]+list(np.cumsum([b for a,b in pairs],dtype=np.int64)))
    strings={g:encode_syllable(chr(0xac00+g)) for g in result['glyph_samples']}; points=0; maxerror=0.
    for si,s in enumerate(samples):
        p=np.full(11172,1/LEGAL); outside=(LEGAL-11172)/LEGAL; nonhan=np.full(4,1/LEGAL); observed=1/LEGAL
        for ti,(n,alpha) in enumerate(zip(NAMES,ALPHA)):
            t=tables[n]; addr=s['addresses'][n]; matches=np.flatnonzero(t['address']==addr); dense=np.zeros(11172,dtype=np.int64); total=0; values={}
            if len(matches):
                ai=int(matches[0]); total=int(t['total'][ai]); mask=t['key']//RADIX==ai
                values={int(k%RADIX):int(c) for k,c in zip(t['key'][mask],t['count'][mask])}
                for y,c in values.items():
                    if 0xac00<=y<=0xd7a3: dense[y-0xac00]=c
                assert sum(values.values())==total
            prefix=np.append(0,np.cumsum(dense[order],dtype=np.int64)); expected=prefix[nodes[:,1]]-prefix[nodes[:,0]]
            assert np.array_equal(counts[si,ti],expected)
            if n in ('u','RECENT') and not s['active']: continue
            p=(dense+alpha*p)/(total+alpha); outside=(total-int(dense.sum())+alpha*outside)/(total+alpha)
            nonhan=(np.asarray([values.get(y,0) for y in result['nonHan_samples']])+alpha*nonhan)/(total+alpha)
            if s['y'] is not None: observed=(values.get(s['y'],0)+alpha*observed)/(total+alpha)
        assert np.max(np.abs(p/reads[f'p{si}']-1))<1e-10 and np.all(p>0)
        assert abs(float(p.sum())+outside-1)<1e-12
        c=result['checks'][si]; assert abs(c['outside']-outside)<1e-12
        assert np.max(np.abs(np.asarray(c['nonHan_original'])/nonhan-1))<1e-10 and c['nonHan_read']==c['nonHan_original']
        if s['y'] is not None: assert abs(c['observed_parent_probability']/observed-1)<1e-10
        # Postorder independent descendant mass is evaluated from original leaf probabilities.
        node_mass=np.empty(len(nodes))
        for ni in range(len(nodes)-1,-1,-1):
            g=int(nodes[ni,5]); node_mass[ni]=p[g] if g>=0 else node_mass[nodes[ni,3]]+node_mass[nodes[ni,4]]
        assert np.max(np.abs(node_mass/reads[f'm{si}']-1))<1e-10
        for mode,maps in result['maps'].items():
            out=p.copy()
            for node,theta in sorted((int(k),v) for k,v in maps.items()):
                lo,hi,mid=map(int,nodes[node,:3]); left=order[lo:mid]; right=order[mid:hi]
                m0=float(out[left].sum()); m1=float(out[right].sum()); incoming=m0+m1; denominator=m0+m1*math.exp(theta)
                out[left]*=incoming/denominator; out[right]*=incoming*math.exp(theta)/denominator
            e=float(np.max(np.abs(out/reads[f'r{si}_{mode}']-1))); maxerror=max(maxerror,e); assert e<1e-10
            assert np.all(out>0) and abs(float(out.sum())+outside-1)<1e-12
            if mode=='ZERO': assert np.max(np.abs(out/p-1))<1e-10
            for point in c['modes'][mode]:
                g=point['glyph']; visited={0}; ni=0; logp=math.log(node_mass[0]); code=strings[g]
                while nodes[ni,5]<0:
                    left,right,bit=map(int,nodes[ni,[3,4,6]]); side=int(code[-1-bit]); visited.update((left,right))
                    a=node_mass[left]; b=node_mass[right]*math.exp(maps.get(str(ni),0.)); logp+=math.log(b if side else a)-math.log(a+b); ni=right if side else left
                assert nodes[ni,5]==g and len(visited)==point['prefix_queries']
                assert abs(math.exp(logp)/point['probability']-1)<1e-10 and abs(out[g]/point['probability']-1)<1e-10; points+=1
    assert result['no_training'] and result['no_new_quality_score']
    expectedbytes={n:sum(v.nbytes for v in t.values()) for n,t in tables.items()}; assert expectedbytes==result['costs']['original_table_logical_bytes']
    assert {n:index[n+'_key'].nbytes+index[n+'_prefix'].nbytes for n in NAMES}==result['costs']['index_logical_bytes']
    report=dict(status='PASS',independent_GROW_sample_provenance=True,exact_all_node_counts=True,original_parent_and_nonHan_preserved=True,full_joint_local_leaf_rescaling=True,on_demand_points=points,max_full_Read_relative_error=maxerror,result_sha256=sha(HERE/'RESULT.json'))
    (HERE/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8'); print(json.dumps(report))
if __name__=='__main__': main()
