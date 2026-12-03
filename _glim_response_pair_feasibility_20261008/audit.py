"""Separate regex parser and scalar support reconstruction; imports no run code."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import hashlib,json,re,time
from collections import defaultdict
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
start=time.perf_counter()
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256']
A=[0,9,13,24,28,32,38,49,53,69,80,84,88]
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz',allow_pickle=False) as z:
    mask=np.isin(z['doc'],A);ds=z['doc'][mask];ys=z['y'][mask]
codec=load(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
codes=codec['native58']; cmap={v:i for i,v in enumerate(codec['cho_values'])}
vmap={v:i for i,v in enumerate(codec['jung_values'])};tmap={v:i for i,v in enumerate(codec['jong_values'])}
for index,x in enumerate(codes):
    fields=[cmap[(x>>37)&((1<<21)-1)],vmap[(x>>23)&((1<<14)-1)],tmap[x&((1<<23)-1)]]
    assert fields==[index//588,(index//28)%21,index%28]==codec['legal_fields'][index]
events=[];rawhash={}
for d in A:
    vals=list(map(int,ys[ds==d]));assert vals[-1]==0x110000 and vals.count(0x110000)==1
    rawhash[str(d)]=hashlib.sha256(np.asarray(vals,dtype='<u4').tobytes()).hexdigest()
    text=''.join(chr(y) for y in vals[:-1]); previous='';begin=0
    for boundary in list(re.finditer(r'\s',text))+[None]:
        end=len(text) if boundary is None else boundary.start()
        word=text[begin:end]
        if previous and '가'<=previous[-1]<='힣':
            for k in range(1,len(word)):
                if '가'<=word[k-1]<='힣' and '가'<=word[k]<='힣':
                    events.append([d,begin+k,ord(word[k-1]),ord(previous[-1]),(ord(word[k])-44032)//588])
        previous=word;begin=end+1
assert events==load(H/'EVENTS.json')
sources=sorted({(e[0],e[2]) for e in events});pairs=[]
for d,s in sources:
    indices=[i for i,e in enumerate(events) if e[0]==d and e[2]==s]
    pairs += [[indices[k],indices[k+1]] for k in range(0,len(indices)-1,2)]
assert pairs==load(H/'PAIRS.json')
counts=[[[0,set(),set(),set()] for v in (0,1)] for _ in range(58*58)]
for i,j in pairs:
    a,b=events[i],events[j]
    if a[4]==b[4]:continue
    s=codes[a[2]-44032]; diff=codes[a[3]-44032]^codes[b[3]-44032]
    changed=[cb for cb in range(58) if (diff>>cb)&1]
    for sb in range(58):
        for cb in changed:
            cell=counts[sb*58+cb][(s>>sb)&1]
            cell[0]+=1;cell[1].add(a[2]);cell[2].update([a[0],b[0]])
            cell[3].add(tuple(sorted((a[4],b[4]))))
def graph_info(edges):
    adjacency={i:set() for i in range(19)}
    for a,b in edges:adjacency[a].add(b);adjacency[b].add(a)
    unseen=set(range(19));components=[]
    while unseen:
        seed=min(unseen);visited=set();stack=[seed]
        while stack:
            node=stack.pop()
            if node in visited:continue
            visited.add(node);stack.extend(adjacency[node]-visited)
        unseen-=visited;components.append(sorted(visited))
    return {'comparison_rank':19-len(components),'components':sorted(components),'comparison_edges':len(edges)}
usable=0
for row in load(H/'SUPPORT.json'):
    cells=counts[row['source_bit']*58+row['context_bit']]
    branches=[dict(pairs=n,sources=len(s),documents=len(d),**graph_info(e)) for n,s,d,e in cells]
    assert branches==row['branches']
    flag=all(b['pairs']>=32 and b['sources']>=8 and b['documents']>=4 for b in branches)
    assert flag==row['usable'];usable+=flag
r=load(H/'RESULT.json');assert rawhash==r['raw_A_document_sha256']
assert r['fit_symbols']==20694 and r['events']==len(events) and r['pairs']==len(pairs)
assert r['unpaired_events']==len(events)-2*len(pairs) and r['usable_combinations']==usable
assert r['cross_document_pairs']==0 and all(events[i][0]==events[j][0] for i,j in pairs)
assert r['verdict']==('SUPPORT_AVAILABLE' if usable else 'INSUFFICIENT_SUPPORT')
assert r['events_sha256']==sha(H/'EVENTS.json')
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256']
out={'verdict':'PASS_INPUT_SUPPORT_AUDIT','events':len(events),'pairs':len(pairs),'support_combinations':3364,
     'legal_codes_checked':11172,'source_parser':'regex spans plus scalar counts','model_fits':0,
     'natural_quality_proven':False,'seconds_internal':time.perf_counter()-start}
p=H/'AUDIT.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out))
