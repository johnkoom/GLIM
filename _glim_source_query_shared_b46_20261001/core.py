import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,hashlib,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('legal_bit_codec',ROOT/'_glim_legal_fork_b34_20261001/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
MODES=('ROOT','SOURCE_SIGN','QUERY_SIGN','RELATION_SIGN','FREE4');M={'ROOT':1,'SOURCE_SIGN':348,'QUERY_SIGN':116,'RELATION_SIGN':696,'FREE4':696}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def codec_load():
 a=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);c=old.Codec.__new__(old.Codec)
 for name in ('nodes','book','order','rank'):setattr(c,name,a[name])
 c.reps=a['reps'].tolist();return c

def pack(word,codec,query=False):
 valid=all('가'<=ch<='힣' for ch in word) and (len(word)<=4 if query else len(word)>0);value=0
 if valid:
  for ch in word:value=(value<<58)|int(codec.book[ord(ch)-0xac00])
 return dict(length=len(word),bits=value,valid=valid)

def operands(source,query,codec):
 s=pack(source,codec);u=pack(query,codec,True);valid=s['valid'] and u['valid'];sourceframe=s['bits']&((1<<58)-1);queryframe=u['bits']&((1<<58)-1);sb=(sourceframe>>29)&1;qb=(queryframe>>29)&1;phi=(1-2*(((sourceframe^queryframe)>>29)&1)) if valid else 0
 return dict(s=sb,q=qb,phi=phi,source_state=[s['length'],str(s['bits']),s['valid']],query_state=[u['length'],str(u['bits']),u['valid']])

def charge(mode,N=20000,Q=16):
 D=4 if mode=='FREE4' else 1
 return 4+math.log2(M[mode])+math.log2(Q)+max(D*math.log2(3)+math.log2(N),D*.5*math.log2(N))+1

def parent(codec,right=.5):
 lo,hi,mid=map(int,codec.nodes[0,:3]);p=np.empty(11172);p[codec.order[lo:mid]]=.98*(1-right)/(mid-lo);p[codec.order[mid:hi]]=.98*right/(hi-mid);return p

def phi(mode,op):return 1 if mode=='ROOT' else 1-2*op['s'] if mode=='SOURCE_SIGN' else 1-2*op['q'] if mode=='QUERY_SIGN' else op['phi']

def right_probability(law,s,q):return .5 if law=='NULL' else .9 if (s==q if law in ('RELATION','KNOWN') else s==1 if law=='SOURCE_ONLY' else q==1) else .1

def inspect(codec,law,fit_input,select_input):
 inputs=[(operands(sw,uw,codec),sw,uw) for sw in fit_input[0] for uw in fit_input[1]];outputs=[(operands(sw,uw,codec),sw,uw) for sw in select_input[0] for uw in select_input[1]];scores=[dict(mode='NONE',gain_bits=0.,cost_bits=0.,score_bits=0.)];moments={};models={};probabilities={}
 for mode in MODES:
  D=4 if mode=='FREE4' else 1;N=np.zeros(D,dtype=np.int64);G=np.zeros(D);H=np.zeros(D)
  for op,sw,uw in inputs:
   s,q=op['s'],op['q'];bp=right_probability(law,s,q) if law=='KNOWN' else .5;t=5000*right_probability(law,s,q);group=2*s+q if D==4 else 0;feature=1 if D==4 else phi(mode,op);N[group]+=5000;G[group]+=feature*(t-5000*bp);H[group]+=feature*feature*5000*bp*(1-bp)
  value=np.clip(G/(H+1),-1,1);gain=0.;qs=[]
  for op,sw,uw in outputs:
   s,q=op['s'],op['q'];bp=right_probability(law,s,q) if law=='KNOWN' else .5;p=parent(codec,bp);v=float(value[2*s+q] if D==4 else value[0]*phi(mode,op));prediction,_,_=codec.read(p,{0:v});lo,hi,mid=map(int,codec.nodes[0,:3]);glyphL,glyphR=int(codec.order[lo]),int(codec.order[mid]);right=int(round(2000*right_probability(law,s,q)));gain+=(2000-right)*math.log2(prediction[glyphL]/p[glyphL])+right*math.log2(prediction[glyphR]/p[glyphR]);qs.append(prediction)
   assert np.all(prediction>0) and abs(prediction.sum()+.02-1)<1e-12
  cost=charge(mode);scores.append(dict(mode=mode,gain_bits=gain,cost_bits=cost,score_bits=gain-cost));moments[mode]=dict(N=N.tolist(),G=G.tolist(),H=H.tolist(),value=value.tolist());models[mode]=value;probabilities[mode]=np.asarray(qs)
 best=max(scores,key=lambda v:v['score_bits']);return dict(law=law,scores=scores,moments=moments,selected=best['mode']),probabilities
