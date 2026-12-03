import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from collections import Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;BASE=H.parent/'_glim_joint_forks_b42_20261001'
s=importlib.util.spec_from_file_location('independent_count_string',BASE/'audit.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a);ref=a.ref
COLUMNS=['global_eligible','prefixes_prefiltered','prefixes_supported','fit_stable','fit_positive','fit_negative','fit_opposition','select_supported','select_sign_agree','select_positive','select_negative','select_opposition','select_active_fork_events','local_gain_bits','context_gain_bits','global_source_gain_bits','local_minus_context_bits','local_minus_global_bits']
CELL_COLUMNS=['feature','query','prefix','fold0_N0','fold0_N1','fold1_N0','fold1_N1','fold0_difference','fold1_difference','fit_difference','select_N0','select_N1','select_difference','select_sign_agree','local_theta0','local_theta1','context_theta','global_theta0','global_theta1']

def coefficient(G,H):return np.minimum(1,np.maximum(-1,G/(1+H)))

def prep(R,V,uf,uv,side):
 output=[]
 for f,v in zip(R['info'],V['info']):
  first=Counter(map(int,uf[f['rows'][side[f['rows']]==0]]));second=Counter(map(int,uf[f['rows'][side[f['rows']]==1]]));prefix=np.asarray(sorted(k for k in first if first[k]>=64 and second.get(k,0)>=64),dtype=np.int64)
  def view(z,u,part=-1):
   membership=np.isin(u[z['rows']],prefix)
   if part>=0:membership &= side[z['rows']]==part
   rows=z['rows'][membership]
   return dict(rows=rows,context=np.searchsorted(prefix,u[rows]),t=z['t'][membership],b=z['b'][membership])
  output.append(dict(prefixes=prefix,ALL=f,F0=view(f,uf,0),F1=view(f,uf,1),F=view(f,uf),V=view(v,uv)))
 return output

def stats(s,groups,P=None):
 g=groups[s['rows']]
 if P is None:labels=g;size=2
 else:labels=g*P+s['context'];size=2*P
 N=np.bincount(labels,minlength=size);observed=np.bincount(labels,weights=s['t'],minlength=size);prediction=np.bincount(labels,weights=s['b'],minlength=size);squares=np.bincount(labels,weights=s['b']**2,minlength=size);G=observed-prediction;H=prediction-squares
 if P is None:return N,G,H
 return tuple(x.reshape(2,P).T for x in (N,G,H))

def profile(gf,gv,block,fi,qi):
 row=np.zeros(18);cells=np.empty((0,19));N,G,H=stats(block['ALL'],gf);globalrow=np.concatenate((N,G,H));row[0]=int(N[0]>=512 and N[1]>=512)
 if row[0]==0:return row,cells,globalrow
 P=len(block['prefixes']);row[1]=P
 if not P:return row,cells,globalrow
 N0,G0,H0=stats(block['F0'],gf,P);N1,G1,H1=stats(block['F1'],gf,P);NF,GF,HF=stats(block['F'],gf,P);assert np.array_equal(N0+N1,NF) and np.allclose(G0+G1,GF,atol=1e-6,rtol=0) and np.allclose(H0+H1,HF,atol=1e-6,rtol=0)
 t0=coefficient(G0,H0);t1=coefficient(G1,H1);local=coefficient(GF,HF);d0=t0[:,1]-t0[:,0];d1=t1[:,1]-t1[:,0];df=local[:,1]-local[:,0];support=(np.min(N0,axis=1)>=32)&(np.min(N1,axis=1)>=32);stable=support&(np.sign(d0)==np.sign(d1))&(np.abs(d0)>=.05+1e-8)&(np.abs(d1)>=.05+1e-8)
 pos=stable&(df>0);neg=stable&(df<0);row[2:7]=[support.sum(),stable.sum(),pos.sum(),neg.sum(),int(pos.any() and neg.any())]
 NV,GV,HV=stats(block['V'],gv,P);thetaV=coefficient(GV,HV);dv=thetaV[:,1]-thetaV[:,0];sv=stable&(np.min(NV,axis=1)>=16);agree=sv&(np.sign(df)==np.sign(dv))&(dv!=0);posv=agree&(df>0);negv=agree&(df<0);row[7:12]=[sv.sum(),agree.sum(),posv.sum(),negv.sum(),int(posv.any() and negv.any())]
 context=coefficient(np.sum(GF,axis=1),np.sum(HF,axis=1));globalcoef=coefficient(G,H);v=block['V'];mask=stable[v['context']];members=v['context'][mask];gs=gv[v['rows'][mask]];s={'t':v['t'][mask],'b':v['b'][mask]};row[12]=len(gs)
 row[13]=float(ref.ll(local[members,gs],s).sum());row[14]=float(ref.ll(context[members],s).sum());row[15]=float(ref.ll(globalcoef[gs],s).sum());row[16]=row[13]-row[14];row[17]=row[13]-row[15]
 idx=np.flatnonzero(stable)
 if len(idx):cells=np.column_stack((np.full(len(idx),fi),np.full(len(idx),qi),block['prefixes'][idx],N0[idx],N1[idx],d0[idx],d1[idx],df[idx],NV[idx],dv[idx],agree[idx],local[idx],context[idx],np.tile(globalcoef,(len(idx),1))))
 return row,cells,globalrow

def main():
 started=time.perf_counter();lock=json.loads((H/'LOCK.json').read_text());assert all(ref.ref.sha(Path(e['path']))==e['sha256'] for e in lock['files']);saved=json.loads((H/'RESULT.json').read_text());previous=json.loads((BASE/'RESULT.json').read_text());assert saved['original_model_sha256']==ref.ref.sha(BASE/'MODEL.json') and saved['original_result_sha256']==ref.ref.sha(BASE/'RESULT.json');assert saved['columns']==COLUMNS and saved['cell_columns']==CELL_COLUMNS
 data,words,meta=ref.ref.reconstruct();assert meta==previous['metadata'];fit_docs=previous['inner_fit_doc_indices'];select_docs=previous['inner_select_doc_indices'];by={}
 for di in fit_docs:by.setdefault(meta['documents'][di]['author'],[]).append(di)
 halves=[[],[]]
 for author,docs in sorted(by.items()):
  ordered=sorted(docs,key=lambda di:meta['documents'][di]['id']);halves[0].extend(ordered[::2]);halves[1].extend(ordered[1::2])
 assert saved['fold_document_indices']==halves and not set(halves[0])&set(halves[1]);tr=np.flatnonzero(np.isin(data['doc'],fit_docs));vr=np.flatnonzero(np.isin(data['doc'],select_docs));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];side=np.isin(data['doc'][ta],halves[1]).astype(np.int8)
 books=ref.ref.books();codec=np.load(H.parent/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);nodes,rank=codec['nodes'],codec['rank'];pool=previous['output_pool'];project=ref.projections(ref.reference.build(data,tr),nodes,pool,rank);R=ref.relations(data,ta,project,nodes,pool,rank);V=ref.relations(data,va,project,nodes,pool,rank);B=prep(R,V,data['u'][ta],data['u'][va],side);assert saved['fit_active']==len(ta) and saved['select_active']==len(va) and saved['prefilter_prefixes_per_fork']==[len(b['prefixes']) for b in B] and saved['output_pool']==pool;summaries={};all_profiles={};definitions={}
 for variant in ('CURRENT','TRUE','SHUFFLE','TOKEN','JAMO'):
  target=saved['variants'][variant];path=H/target['archive'];assert ref.ref.sha(path)==target['sha256'] and path.stat().st_size==target['archive_bytes'];arc=np.load(path,allow_pickle=False);X,defs=ref.prior.independent_features(data,ta,words,variant,books);XV,descV=ref.prior.independent_features(data,va,words,variant,books);assert defs==descV==saved['definitions'][variant];assert len(defs)==target['features'];profiles=np.zeros_like(arc['profiles']);fullcells=[]
  for fi in range(len(defs)):
   for j,block in enumerate(B):
    row,cells,glob=profile(X[:,fi],XV[:,fi],block,fi,j);assert np.allclose(row,arc['profiles'][fi,j],atol=1e-6,rtol=0) and np.allclose(glob,arc['global_moments'][fi,j],atol=1e-6,rtol=0);profiles[fi,j]=row
    if len(cells):fullcells.append(cells)
  cells=np.concatenate(fullcells) if fullcells else np.empty((0,19));assert cells.shape==arc['cells'].shape and np.allclose(cells,arc['cells'],atol=1e-6,rtol=0) and target['stable_cells']==len(cells)
  fields={0:'eligible_feature_forks',2:'fit_supported_contexts',3:'fit_stable_contexts',6:'fit_opposite_feature_forks',7:'select_supported_stable_contexts',8:'select_sign_agree_contexts',11:'select_opposite_feature_forks'}
  for col,key in fields.items():assert target[key]==int(profiles[:,:,col].sum())
  matches=np.argwhere((profiles[:,:,11]>0)&(profiles[:,:,16]>0)&(profiles[:,:,17]>0));assert len(matches)==target['select_opposite_and_gain_both_feature_forks'] and sum((defs[int(fi)][0].startswith('A.') or defs[int(fi)][0]=='LA') for fi,j in matches)==target['older_A_opposite_and_gain_both'];order=sorted(((int(fi),int(j)) for fi,j in matches),key=lambda ij:(-min(arc['profiles'][ij][16],arc['profiles'][ij][17]),ij))[:8]
  assert len(order)==len(target['examples'])
  for (fi,j),e in zip(order,target['examples']):assert e['feature_index']==fi and e['query_index']==j and e['feature']==defs[fi] and e['node']==pool[j] and np.allclose(list(e['profile'].values()),profiles[fi,j],atol=1e-6,rtol=0)
  summaries[variant]={'feature_forks_verified':len(defs)*len(pool),'stable_cells_verified':len(cells),'opposite_and_gain_both':len(matches)};all_profiles[variant]=profiles;definitions[variant]=defs;print(json.dumps({'verified_variant':variant,'elapsed':time.perf_counter()-started,'summary':summaries[variant]}),flush=True)
 mapping={tuple(d):i for i,d in enumerate(definitions['TRUE'])}
 for i,d in enumerate(definitions['CURRENT']):assert np.allclose(all_profiles['CURRENT'][i],all_profiles['TRUE'][mapping[tuple(d)]],atol=1e-6,rtol=0)
 assert saved['CURRENT_TRUE_shared_features_exact']==len(definitions['CURRENT'])
 out=dict(status='PASS',independent_Counter_string_parent_source=True,independent_layout_and_moment_sums=True,all_variants=summaries,folds_and_trace_and_likelihoods=True,original_model_result_unchanged=True,result_sha256=ref.ref.sha(H/'RESULT.json'),elapsed_seconds=time.perf_counter()-started)
 (H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
