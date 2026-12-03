import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
s=importlib.util.spec_from_file_location('frozen_reference',ROOT/'_glim_bit_mask_tree_b26_20261001/audit.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());prev=json.loads((ROOT/'_glim_source_query_natural_b47_20261001/RESULT.json').read_text());b42=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=old.reconstruct();assert meta==prev['metadata'];book=old.books()['TRUE'];codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);nodes,order=codec['nodes'],codec['order'];fit=np.flatnonzero(np.isin(data['doc'],b42['inner_fit_doc_indices']));rows=fit[data['q'][fit]>=0];pool=prev['output_pool'];assert len(rows)==r['fit_active_symbols']==67390;arc=np.load(H/'TRACES.npz',allow_pickle=False);assert sha(H/'TRACES.npz')==r['trace_sha256'];fields={'CHO':(37,58),'JUNG':(23,37),'JONG':(0,23),'FULL':(0,58)};targetvisits={}
    # Invert explicit subtree leaf glyphs instead of using main rank interval masks.
    for j,ni in enumerate(pool):
        lo,hi,mid=map(int,nodes[ni,:3]);left={0xac00+int(i) for i in order[lo:mid]};right={0xac00+int(i) for i in order[mid:hi]};targetvisits[j]=np.asarray([0 if int(y) in left else 1 if int(y) in right else -1 for y in data['y'][rows]],dtype=np.int8)
    assert r['field_fork_counts']=={f:sum(lo<=int(nodes[ni,6])<hi for ni in pool) for f,(lo,hi) in fields.items()};source_ready=root_ready=0;source_fields={};membership={}
    for field,(lo,hi) in fields.items():
        js=[j for j,ni in enumerate(pool) if lo<=int(nodes[ni,6])<hi];membership[field]=np.any(np.asarray([targetvisits[j]>=0 for j in js]),axis=0) if js else np.zeros(len(rows),dtype=bool)
        for who in ('B','A'):
            for part in ('FIRST','LAST','INNER2'):
                values=[]
                for word in words:
                    char=word[0] if part=='FIRST' and word else word[-1] if part=='LAST' and word else word[-2] if part=='INNER2' and len(word)>=3 else None
                    values.append(int(book[ord(char)-0xac00][58-hi:58-lo],2) if char else -1)
                source_fields[who+'.'+part,field]=np.asarray(values,dtype=np.int64)[data[who.lower()][rows].astype(np.int64)]
    for p in r['programs']:
        role,field,gate=p['role'],p['field'],p['gate'];lo,hi=fields[field];js=[j for j,ni in enumerate(pool) if lo<=int(nodes[ni,6])<hi];assert js==p['queries'];g=np.full(len(rows),True) if gate=='ALL' else data['q'][rows]==0 if gate=='EMPTY' else data['q'][rows]>0
        selected=membership[field]&g
        if role!='ROOT':selected&=source_fields[role,field]>=0
        ids=np.flatnonzero(selected);values=Counter(map(int,source_fields[role,field][ids])) if role!='ROOT' else Counter();stats={}
        for j in js:
            side=targetvisits[j][ids];stats[j]=Counter(map(int,side[side>=0]))
        assert np.array_equal(arc[p['key']],ids) and len(ids)==p['corrected_unique_symbols'];expected=[dict(query_index=j,node=pool[j],bit=int(nodes[pool[j],6]),visits=sum(stats[j].values()),left=stats[j][0],right=stats[j][1]) for j in js];assert p['fork_statistics']==expected;assert p['source_field_counts']==[[str(k),v] for k,v in sorted(values.items())];actual=sum(sum(v.values())>0 for v in stats.values());ok=len(ids)>=2048 and actual>=2 and (role=='ROOT' or sum(v>=512 for v in values.values())>=2);assert p['visited_forks']==actual and p['branch_visits']==sum(sum(v.values()) for v in stats.values()) and p['eligible']==ok
        if ok:
            if role=='ROOT':root_ready+=1
            else:source_ready+=1
    assert len(r['programs'])==84 and r['source_candidate_count']==72 and r['root_candidate_count']==12 and r['eligible_source_count']==source_ready and r['eligible_ROOT_count']==root_ready;assert r['status']==('INPUT_SUPPORT_READY' if source_ready and root_ready else 'INCONCLUSIVE_SAMPLE');out=dict(status='PASS',independent_Unicode_string_field_bits=True,independent_inverted_target_subtrees=True,all_84programs_counts_support_and_traces=True,unique_symbols_not_branch_visits=True,no_training=True,result_sha256=sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
