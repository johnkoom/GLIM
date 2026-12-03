import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,time,math,sys,importlib.util
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
H=Path(__file__).resolve().parent;ROOT=H.parent;PARENT=ROOT/'_glim_frozen_four_completion_b107_20261006'
s=importlib.util.spec_from_file_location('b108_parent',PARENT/'core.py');p=importlib.util.module_from_spec(s);sys.modules[s.name]=p;s.loader.exec_module(p)
DIM=4662;F=p.FIT;OPS=np.arange(2072)//56

def load(n):return json.loads(Path(n).read_text(encoding='utf8'))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(n,d):(H/n).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
def verify():
 l=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==l['contract_sha256']
 for n,v in l['code'].items():assert sha(H/n)==v
 for e in l['inputs']:assert sha(e['path'])==e['sha256']
 for e in load(PARENT/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256']
 p.verify()
def models():
 m={x['kind']:x for x in load(PARENT/'MODEL.json')}
 return np.array(m['FIELD_RELATION']['parameters']),np.array(m['GLOBAL_OPERATOR']['parameters'])
def nodes(x,field):
 result=np.repeat(x[:37],126).copy()
 if field:
  for op in range(37):
   for s in range(125):
    for f,div in enumerate((1,5,25)):result[op*126+s]+=x[37+op*15+f*5+(s//div)%5]
 return result

def tables():
 a={k:np.zeros((13,DIM),dtype=np.int64) for k in ('valid_rows','hit_rows','noncopy_hit_rows','candidate_incidence')}
 for scope in ('all','noncopy'):
  for prefix in ('conditional','call'):
   for part in ('inc_hit','dec_hit','inc_miss','dec_miss'):a[f'{scope}_{prefix}_{part}']=np.zeros((13,DIM))
 for k in ('valid_rows','hit_rows','noncopy_hit_rows'):a['field_'+k]=np.zeros((3,13,185),dtype=np.int64)
 for part in ('inc_hit','dec_hit','inc_miss','dec_miss'):a['field_noncopy_conditional_'+part]=np.zeros((3,13,185))
 a['q0_node_weight']=np.zeros(DIM)
 return a

def summarize(a):
 groups={'joint':{}}
 support=(a['noncopy_hit_rows']>0).sum(axis=0);positive=(a['noncopy_conditional_inc_hit']-a['noncopy_conditional_dec_hit']>1e-12).sum(axis=0)
 for name,mask in [('0doc',support==0),('1doc',support==1),('2doc',support==2),('3plus',support>=3)]:
  groups['joint'][name]=dict(cells=int(mask.sum()),**{part:float(a['noncopy_conditional_'+part][:,mask].sum()) for part in ('inc_hit','dec_hit','inc_miss','dec_miss')})
 groups['positive_target_delta_doc_support']={name:dict(cells=int(mask.sum()),increased_noncopy_hit=float(a['noncopy_conditional_inc_hit'][:,mask].sum())) for name,mask in [('0doc',positive==0),('1doc',positive==1),('2doc',positive==2),('3plus',positive>=3)]}
 groups['fields']={}
 for f in range(3):
  n=(a['field_noncopy_hit_rows'][f]>0).sum(axis=0);view={}
  for name,mask in [('0doc',n==0),('1doc',n==1),('2doc',n==2),('3plus',n>=3)]:view[name]=dict(cells=int(mask.sum()),**{part:float(a['field_noncopy_conditional_'+part][f,:,mask].sum()) for part in ('inc_hit','dec_hit','inc_miss','dec_miss')})
  groups['fields'][('cho','jung','jong')[f]]=view
 return groups
