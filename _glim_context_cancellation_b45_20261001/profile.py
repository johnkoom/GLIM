import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import math
import numpy as np
COLUMNS=('global_eligible','prefixes_prefiltered','prefixes_supported','fit_stable','fit_positive','fit_negative','fit_opposition','select_supported','select_sign_agree','select_positive','select_negative','select_opposition','select_active_fork_events','local_gain_bits','context_gain_bits','global_source_gain_bits','local_minus_context_bits','local_minus_global_bits')
CELL_COLUMNS=('feature','query','prefix','fold0_N0','fold0_N1','fold1_N0','fold1_N1','fold0_difference','fold1_difference','fit_difference','select_N0','select_N1','select_difference','select_sign_agree','local_theta0','local_theta1','context_theta','global_theta0','global_theta1')

def coefficient(G,H):return np.clip(G/(H+1),-1,1)

def blocks(R,V,uf,uv,fold):
 out=[]
 for a,b in zip(R['info'],V['info']):
  u=uf[a['rows']];ids=np.unique(u);counts=[]
  for side in (0,1):counts.append(np.bincount(np.searchsorted(ids,u[fold[a['rows']]==side]),minlength=len(ids)))
  prefix=ids[(counts[0]>=64)&(counts[1]>=64)]
  def view(s,source,side=None):
   keep=np.isin(source[s['rows']],prefix)
   if side is not None:keep&=fold[s['rows']]==side
   rows=s['rows'][keep]
   return dict(rows=rows,context=np.searchsorted(prefix,source[rows]),b=s['b'][keep],t=s['t'][keep])
  out.append(dict(prefixes=prefix,ALL=a,F=view(a,uf),F0=view(a,uf,0),F1=view(a,uf,1),V=view(b,uv)))
 return out

def moments(s,g,P):
 labels=2*s['context']+g[s['rows']];N=np.bincount(labels,minlength=2*P).reshape(P,2)
 G=np.bincount(labels,weights=s['t']-s['b'],minlength=2*P).reshape(P,2)
 H=np.bincount(labels,weights=s['b']*(1-s['b']),minlength=2*P).reshape(P,2)
 return N,G,H

def global_moments(s,g):
 label=g[s['rows']];return (np.bincount(label,minlength=2),np.bincount(label,weights=s['t']-s['b'],minlength=2),np.bincount(label,weights=s['b']*(1-s['b']),minlength=2))

def evaluate(gf,gv,block,fi,qi):
 row=np.zeros(len(COLUMNS));cells=np.empty((0,len(CELL_COLUMNS)));N,G,H=global_moments(block['ALL'],gf);globalrow=np.concatenate((N,G,H));row[0]=int(np.min(N)>=512)
 if not row[0]:return row,cells,globalrow
 P=len(block['prefixes']);row[1]=P
 if not P:return row,cells,globalrow
 N0,G0,H0=moments(block['F0'],gf,P);N1,G1,H1=moments(block['F1'],gf,P);NF,GF,HF=moments(block['F'],gf,P)
 assert np.array_equal(N0+N1,NF) and np.allclose(G0+G1,GF,atol=1e-8,rtol=0) and np.allclose(H0+H1,HF,atol=1e-8,rtol=0)
 d0=np.diff(coefficient(G0,H0),axis=1)[:,0];d1=np.diff(coefficient(G1,H1),axis=1)[:,0];local=coefficient(GF,HF);df=local[:,1]-local[:,0];supported=np.all(N0>=32,axis=1)&np.all(N1>=32,axis=1);stable=supported&(d0*d1>0)&(np.abs(d0)>=.05+1e-8)&(np.abs(d1)>=.05+1e-8)
 row[2]=supported.sum();row[3]=stable.sum();row[4]=np.sum(stable&(df>0));row[5]=np.sum(stable&(df<0));row[6]=int(row[4]>0 and row[5]>0)
 NV,GV,HV=moments(block['V'],gv,P);dv=np.diff(coefficient(GV,HV),axis=1)[:,0];select_support=stable&np.all(NV>=16,axis=1);agree=select_support&(dv*df>0);row[7]=select_support.sum();row[8]=agree.sum();row[9]=np.sum(agree&(df>0));row[10]=np.sum(agree&(df<0));row[11]=int(row[9]>0 and row[10]>0)
 context=coefficient(GF.sum(axis=1),HF.sum(axis=1));glob=coefficient(G,H);v=block['V'];active=stable[v['context']];ctx=v['context'][active];source=gv[v['rows'][active]];b=v['b'][active];t=v['t'][active];row[12]=len(b)
 def ll(theta):return float(np.sum(t*theta-np.log1p(b*np.expm1(theta)))/math.log(2))
 row[13]=ll(local[ctx,source]);row[14]=ll(context[ctx]);row[15]=ll(glob[source]);row[16]=row[13]-row[14];row[17]=row[13]-row[15]
 idx=np.flatnonzero(stable)
 if len(idx):cells=np.column_stack((np.full(len(idx),fi),np.full(len(idx),qi),block['prefixes'][idx],N0[idx],N1[idx],d0[idx],d1[idx],df[idx],NV[idx],dv[idx],agree[idx],local[idx],context[idx],np.tile(glob,(len(idx),1))))
 assert cells.shape[1]==len(CELL_COLUMNS)
 return row,cells,globalrow
