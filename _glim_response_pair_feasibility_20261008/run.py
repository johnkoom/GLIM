"""Read-only A13 input-support check; no fitting or prediction scoring."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import hashlib,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; ROOT=H.parent
A={0,9,13,24,28,32,38,49,53,69,80,84,88}; EOS=0x110000
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,v):
    p=H/n; assert not p.exists()
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for r in load(H/'LOCK.json')['files']: assert sha(r['path'])==r['sha256'],r['path']
def han(x):return 0xac00<=x<=0xd7a3
def graph_info(edges):
    parent=list(range(19))
    def root(a):
        while parent[a]!=a:a=parent[a]
        return a
    for a,b in edges:parent[root(a)]=root(b)
    groups=defaultdict(list)
    for a in range(19):groups[root(a)].append(a)
    components=sorted(groups.values())
    return {'comparison_rank':19-len(components),'components':components,'comparison_edges':len(edges)}
def main():
    verify(); start=time.perf_counter()
    with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz',allow_pickle=False) as z:
        selected=np.isin(z['doc'],sorted(A)); ds=z['doc'][selected]; ys=z['y'][selected]
    assert len(ys)==20694 and set(map(int,ds))==A
    codec=load(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')['native58']
    events=[]; rawhash={}
    for d in sorted(A):
        vals=list(map(int,ys[ds==d])); assert vals[-1]==EOS and vals.count(EOS)==1
        rawhash[str(d)]=hashlib.sha256(np.asarray(vals,dtype='<u4').tobytes()).hexdigest()
        prefix=[]; previous=[]
        for pos,y in enumerate(vals):
            if prefix and previous and han(prefix[-1]) and han(previous[-1]) and han(y):
                events.append([d,pos,prefix[-1],previous[-1],(y-0xac00)//588])
            if y==EOS:prefix=[]
            elif chr(y).isspace(): previous=prefix; prefix=[]
            else:prefix.append(y)
    groups=defaultdict(list)
    for i,r in enumerate(events):groups[(r[0],r[2])].append(i)
    pairs=[]; odd=0
    for s,ix in sorted(groups.items()):
        odd+=len(ix)%2
        pairs.extend([[ix[k],ix[k+1]] for k in range(0,len(ix)-1,2)])
    n=len(pairs); bits=np.arange(58,dtype=np.uint64)
    sc=np.array([codec[events[i][2]-0xac00] for i,j in pairs],dtype=np.uint64)
    ac=np.array([codec[events[i][3]-0xac00]^codec[events[j][3]-0xac00] for i,j in pairs],dtype=np.uint64)
    source_bits=((sc[:,None]>>bits)&1).astype(bool)
    context_change=((ac[:,None]>>bits)&1).astype(bool)
    different=np.array([events[i][4]!=events[j][4] for i,j in pairs],dtype=bool)
    table=[]
    for sb in range(58):
        for cb in range(58):
            branches=[]
            for v in (0,1):
                indices=np.flatnonzero((source_bits[:,sb]==v)&context_change[:,cb]&different)
                sources={events[pairs[k][0]][2] for k in indices}
                docs={events[pairs[k][j]][0] for k in indices for j in (0,1)}
                edges={tuple(sorted((events[pairs[k][0]][4],events[pairs[k][1]][4]))) for k in indices}
                branches.append(dict(pairs=int(len(indices)),sources=len(sources),documents=len(docs),**graph_info(edges)))
            usable=all(b['pairs']>=32 and b['sources']>=8 and b['documents']>=4 for b in branches)
            table.append({'source_bit':sb,'context_bit':cb,'branches':branches,'usable':usable})
    save('EVENTS.json',events);save('PAIRS.json',pairs);save('SUPPORT.json',table)
    count=sum(t['usable'] for t in table)
    result={'verdict':'SUPPORT_AVAILABLE' if count else 'INSUFFICIENT_SUPPORT',
       'fit_symbols':len(ys),'events':len(events),'sources':len({e[2] for e in events}),
       'document_source_groups':len(groups),'pairs':n,'unpaired_events':odd,
       'cross_document_pairs':sum(events[i][0]!=events[j][0] for i,j in pairs),
       'discordant_output_pairs':int(different.sum()),'candidate_combinations':len(table),
       'usable_combinations':count,'usable_is_not_independent_evidence_count':True,
       'document_source_pair_counts':{str(s):len(ix)//2 for s,ix in sorted(groups.items())},
       'raw_A_document_sha256':rawhash,'events_sha256':sha(H/'EVENTS.json'),
       'model_fits':0,'probability_scores':0,'B13_events_analyzed':0,'new_documents':0,
       'quality_conclusion':None,'seconds_internal':time.perf_counter()-start}
    save('RESULT.json',result);verify()
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,dict)},ensure_ascii=True))
if __name__=='__main__':main()
