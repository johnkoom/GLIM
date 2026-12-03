import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
import numpy as np
from profile import blocks,evaluate

def case(kind):
 source=[];prefix=[];fold=[];target=[]
 for u in (0,1):
  for g in (0,1):
   for side in (0,1):
    for i in range(500):
     answer=(g^u) if kind=='INTERACTION' else u if kind=='CONTEXT_ONLY' else g if kind=='SINGLE_LAW' else (i%2)
     if kind!='NULL' and i%10==0:answer=1-answer
     source.append(g);prefix.append(u);fold.append(side);target.append(answer)
 g=np.asarray(source,dtype=np.uint8);u=np.asarray(prefix);fold=np.asarray(fold);t=np.asarray(target,dtype=float);R={'info':[dict(rows=np.arange(len(g)),b=np.full(len(g),.5),t=t)]};B=blocks(R,R,u,u,fold)[0];row,cells,globalrow=evaluate(g,g,B,0,0)
 # Independent explicit group means verify both folded effects.
 for cell in cells:
  ui=int(cell[2]);side0=[];side1=[]
  for side,out in ((0,side0),(1,side1)):
   for bit in (0,1):
    values=t[(u==ui)&(g==bit)&(fold==side)];out.append(np.clip((values-.5).sum()/(len(values)*.25+1),-1,1))
  assert abs((side0[1]-side0[0])-cell[7])<1e-12 and abs((side1[1]-side1[0])-cell[8])<1e-12
 if kind=='INTERACTION':assert row[6]==row[11]==1 and row[16]>0 and row[17]>0 and np.allclose(globalrow[2:4],0)
 elif kind in ('NULL','CONTEXT_ONLY'):assert row[3]==0 and row[6]==0
 else:assert row[3]==2 and row[6]==row[11]==0 and abs(row[17])<1e-9
 return {'case':kind,'fit_opposition':int(row[6]),'select_opposition':int(row[11]),'source_query_minus_source':float(row[17])}
print(json.dumps({'status':'PASS','cases':[case(kind) for kind in ('INTERACTION','NULL','CONTEXT_ONLY','SINGLE_LAW')]}))
