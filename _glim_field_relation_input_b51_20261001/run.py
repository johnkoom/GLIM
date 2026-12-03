import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
s=importlib.util.spec_from_file_location('frozen_data',ROOT/'_glim_bit_mask_tree_b26_20261001/run.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
FIELDS={'CHO':(37,58),'JUNG':(23,37),'JONG':(0,23),'FULL':(0,58)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files']);prev=json.loads((ROOT/'_glim_source_query_natural_b47_20261001/RESULT.json').read_text());b42=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=old.dataset();assert meta==prev['metadata'];fit=np.flatnonzero(np.isin(data['doc'],b42['inner_fit_doc_indices']));rows=fit[data['q'][fit]>=0];assert len(rows)==67390;codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);nodes=codec['nodes'];book=codec['book'];y=data['y'][rows];rank=np.full(len(y),-1,dtype=np.int64);han=(y>=0xac00)&(y<=0xd7a3);rank[han]=codec['rank'][(y[han]-0xac00).astype(np.int64)];q=data['q'][rows];source={};valid={};lens=np.array([len(w) for w in words]);pool=prev['output_pool'];counts={};programs=[]
    for who in ('B','A'):
        ids=data[who.lower()][rows].astype(np.int64)
        for part in ('FIRST','LAST','INNER2'):
            role=who+'.'+part;ok=lens[ids]>=(3 if part=='INNER2' else 1);values=[]
            for word in words:
                char=word[0] if part=='FIRST' and word else word[-1] if part=='LAST' and word else word[-2] if part=='INNER2' and len(word)>=3 else None;values.append(int(book[ord(char)-0xac00]) if char else 0)
            source[role]=np.asarray(values,dtype=np.uint64)[ids];valid[role]=ok
    traces={}
    for field,(lo,hi) in FIELDS.items():
        js=[j for j,ni in enumerate(pool) if lo<=int(nodes[ni,6])<hi];counts[field]=len(js);membership=[]
        for j in js:
            ni=pool[j];left,right,mid=map(int,nodes[ni,:3]);membership.append((j,(rank>=left)&(rank<right),rank>=mid))
        changed=np.logical_or.reduce([m for j,m,s in membership]) if membership else np.zeros(len(rows),dtype=bool)
        for gate in ('ALL','EMPTY','NONEMPTY'):
            g=np.ones(len(rows),dtype=bool) if gate=='ALL' else q==0 if gate=='EMPTY' else q>0
            for role in ('ROOT',*source):
                selected=changed&g&(np.ones(len(rows),dtype=bool) if role=='ROOT' else valid[role]);indices=np.flatnonzero(selected);statistics=[]
                for j,mask,side in membership:
                    use=mask&selected;statistics.append(dict(query_index=j,node=pool[j],bit=int(nodes[pool[j],6]),visits=int(use.sum()),left=int(np.sum(use&~side)),right=int(np.sum(use&side))))
                actual=sum(x['visits']>0 for x in statistics);values=[]
                if role!='ROOT':
                    v=((source[role][selected]>>np.uint64(lo))&np.uint64((1<<(hi-lo))-1));keys,n=np.unique(v,return_counts=True);values=[[str(int(k)),int(c)] for k,c in zip(keys,n)]
                diverse=sum(c>=512 for k,c in values)>=2;eligible=len(indices)>=2048 and actual>=2 and (role=='ROOT' or diverse);key=role+'_'+field+'_'+gate;traces[key]=indices;programs.append(dict(key=key,role=role,field=field,gate=gate,queries=js,visited_forks=actual,corrected_unique_symbols=len(indices),branch_visits=sum(x['visits'] for x in statistics),fork_statistics=statistics,source_field_counts=values,eligible=eligible))
    np.savez(H/'TRACES.npz',**traces);source_eligible=[p for p in programs if p['role']!='ROOT' and p['eligible']];root_eligible=[p for p in programs if p['role']=='ROOT' and p['eligible']];result=dict(status='INPUT_SUPPORT_READY' if source_eligible and root_eligible else 'INCONCLUSIVE_SAMPLE',programs=programs,source_candidate_count=72,root_candidate_count=12,eligible_source_count=len(source_eligible),eligible_ROOT_count=len(root_eligible),field_fork_counts=counts,fit_active_symbols=len(rows),trace_sha256=sha(H/'TRACES.npz'),B47_result_sha256=sha(ROOT/'_glim_source_query_natural_b47_20261001/RESULT.json'),claim='Pooled-field input support only. Distinct-symbol counts are not branch credit counts; no training/SELECT/quality/GLIM claim.')
    (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='programs'}))
if __name__=='__main__':main()
