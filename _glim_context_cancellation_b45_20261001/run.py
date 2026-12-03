import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,time
from pathlib import Path
import numpy as np
from profile import blocks,evaluate,COLUMNS,CELL_COLUMNS
HERE=Path(__file__).resolve().parent;BASE=HERE.parent/'_glim_joint_forks_b42_20261001'
s=importlib.util.spec_from_file_location('frozen_parent_input',BASE/'core.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)

def main():
 start=time.perf_counter();lock=json.loads((HERE/'LOCK.json').read_text());assert all(c.old.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
 previous=json.loads((BASE/'RESULT.json').read_text());data,words,meta=c.old.dataset();assert meta==previous['metadata'];fit_docs=previous['inner_fit_doc_indices'];select_docs=previous['inner_select_doc_indices'];by={}
 for di in fit_docs:by.setdefault(meta['documents'][di]['author'],[]).append(di)
 fold_docs=[[],[]]
 for author,items in sorted(by.items()):
  for i,di in enumerate(sorted(items,key=lambda di:meta['documents'][di]['id'])):fold_docs[i%2].append(di)
 assert not set(fold_docs[0])&set(fold_docs[1]) and set(fit_docs)==set(fold_docs[0])|set(fold_docs[1])
 tr=np.flatnonzero(np.isin(data['doc'],fit_docs));vr=np.flatnonzero(np.isin(data['doc'],select_docs));tr=tr[data['q'][tr]>=0];vr=vr[data['q'][vr]>=0];fold=np.isin(data['doc'][tr],fold_docs[1]).astype(np.int8)
 archive=np.load(BASE/'TABLES_INNER.npz',allow_pickle=False);tables={}
 for name in ('U','c1','c2','u','RECENT'):
  t=c.old.Table.__new__(c.old.Table)
  for field in ('address','total','key','count'):setattr(t,field,archive[name+'_'+field])
  tables[name]=t
 parent=c.PrefixParent(tables,c.codec_load());pool=previous['output_pool'];R=c.relations(data,tr,parent,pool);V=c.relations(data,vr,parent,pool);B=blocks(R,V,data['u'][tr],data['u'][vr],fold);Q=len(pool);features=c.program.Features(words,c.old.codebooks());out={};all_profiles={};all_defs={}
 for variant in ('CURRENT','TRUE','SHUFFLE','TOKEN','JAMO'):
  X,defs=features.get(data,tr,variant);XV,_=features.get(data,vr,variant);profiles=np.zeros((len(defs),Q,len(COLUMNS)));globals=np.zeros((len(defs),Q,6));cellblocks=[]
  for fi in range(len(defs)):
   for j,bl in enumerate(B):
    row,cells,g=evaluate(X[:,fi],XV[:,fi],bl,fi,j);profiles[fi,j]=row;globals[fi,j]=g
    if len(cells):cellblocks.append(cells)
  cells=np.concatenate(cellblocks) if cellblocks else np.empty((0,len(CELL_COLUMNS)));path=HERE/('PROFILE_'+variant+'.npz');np.savez(path,profiles=profiles,cells=cells,global_moments=globals);all_profiles[variant]=profiles;all_defs[variant]=defs
  matches=np.argwhere((profiles[:,:,11]>0)&(profiles[:,:,16]>0)&(profiles[:,:,17]>0));ranked=sorted(((int(fi),int(j)) for fi,j in matches),key=lambda ij:(-min(profiles[ij][16],profiles[ij][17]),ij))[:8];examples=[dict(feature_index=fi,feature=defs[fi],query_index=j,node=pool[j],profile=dict(zip(COLUMNS,profiles[fi,j].tolist()))) for fi,j in ranked]
  out[variant]=dict(features=len(defs),eligible_feature_forks=int(profiles[:,:,0].sum()),fit_supported_contexts=int(profiles[:,:,2].sum()),fit_stable_contexts=int(profiles[:,:,3].sum()),fit_opposite_feature_forks=int(profiles[:,:,6].sum()),select_supported_stable_contexts=int(profiles[:,:,7].sum()),select_sign_agree_contexts=int(profiles[:,:,8].sum()),select_opposite_feature_forks=int(profiles[:,:,11].sum()),select_opposite_and_gain_both_feature_forks=len(matches),older_A_opposite_and_gain_both=sum((defs[int(fi)][0].startswith('A.') or defs[int(fi)][0]=='LA') for fi,j in matches),examples=examples,archive=path.name,sha256=c.old.sha(path),archive_bytes=path.stat().st_size,stable_cells=int(len(cells)))
  print(json.dumps({'variant_complete':variant,'elapsed':time.perf_counter()-start,'summary':{k:v for k,v in out[variant].items() if k!='examples'}}),flush=True)
 mapping={tuple(v):i for i,v in enumerate(all_defs['TRUE'])};shared=0
 for i,definition in enumerate(all_defs['CURRENT']):
  assert tuple(definition) in mapping;assert np.allclose(all_profiles['CURRENT'][i],all_profiles['TRUE'][mapping[tuple(definition)]],atol=1e-8,rtol=0);shared+=1
 result=dict(status='PASS_READONLY_DIAGNOSTIC',variants=out,columns=list(COLUMNS),cell_columns=list(CELL_COLUMNS),definitions=all_defs,fold_document_indices=fold_docs,fit_active=len(tr),select_active=len(vr),output_pool=pool,prefilter_prefixes_per_fork=[len(bl['prefixes']) for bl in B],CURRENT_TRUE_shared_features_exact=shared,original_model_sha256=c.old.sha(BASE/'MODEL.json'),original_result_sha256=c.old.sha(BASE/'RESULT.json'),claim='Context residual diagnostic on exposed innerSELECT; no model adopted or full BPC/gain/GLIM ownership claim.',elapsed_seconds=time.perf_counter()-start)
 (HERE/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('definitions','variants')}))
if __name__=='__main__':main()
