import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
MODES=('ROOT','SOURCE_SIGN','QUERY_SIGN','RELATION_SIGN','FREE4');M={'ROOT':1,'SOURCE_SIGN':348,'QUERY_SIGN':116,'RELATION_SIGN':696,'FREE4':696}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def states(sw,uw,book):
 source_valid=bool(sw) and all('가'<=ch<='힣' for ch in sw);query_valid=len(uw)<=4 and all('가'<=ch<='힣' for ch in uw)
 binary=lambda w,valid:''.join(format(int(book[ord(ch)-0xac00]),'058b') for ch in w) if valid else ''
 sbits=binary(sw,source_valid);qbits=binary(uw,query_valid);s=int(sbits[-30]) if sbits else 0;q=int(qbits[-30]) if qbits else 0;phi=(1 if s==q else -1) if source_valid and query_valid else 0
 return {'s':s,'q':q,'phi':phi,'source_state':[len(sw),str(int(sbits or '0',2)),source_valid],'query_state':[len(uw),str(int(qbits or '0',2)),query_valid]}

def phi(mode,s,q):return 1 if mode=='ROOT' else -1 if mode=='SOURCE_SIGN' and s else 1 if mode=='SOURCE_SIGN' else -1 if mode=='QUERY_SIGN' and q else 1 if mode=='QUERY_SIGN' else 1 if s==q else -1

def probability(law,s,q):
 if law=='NULL':return .5
 event=(s==q) if law in ('RELATION','KNOWN') else s==1 if law=='SOURCE_ONLY' else q==1
 return .9 if event else .1

def charge(mode):
 D=4 if mode=='FREE4' else 1;address=0 if mode=='ROOT' else math.log2(M[mode]);return 1+3+address+math.log2(16)+max(D*math.log2(3)+math.log2(20000),D*math.log2(20000)/2)+1

def parent(nodes,rank,right=.5):
 lo,hi,mid=map(int,nodes[0,:3]);p=np.zeros(11172);left=(rank>=lo)&(rank<mid);mask=(rank>=mid)&(rank<hi);p[left]=.98*(1-right)/int(left.sum());p[mask]=.98*right/int(mask.sum());return p

def read(p,theta,nodes,rank):
 out=p.copy();logratio=np.zeros(len(p))
 for ni,v in theta.items():
  lo,hi,mid=map(int,nodes[ni,:3]);left=(rank>=lo)&(rank<mid);right=(rank>=mid)&(rank<hi);bp=p[right].sum()/(p[left].sum()+p[right].sum());normal=1-bp+bp*math.exp(v);out[left]/=normal;out[right]*=math.exp(v)/normal;logratio[left]-=math.log(normal);logratio[right]+=v-math.log(normal)
 assert np.all(out>0) and abs(out.sum()+.02-1)<1e-12;return out,logratio

def main():
 lock=json.loads((HERE/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((HERE/'RESULT.json').read_text());arc=np.load(HERE/'PROBABILITIES.npz',allow_pickle=False);assert sha(HERE/'PROBABILITIES.npz')==r['probability_archive_sha256'];codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);nodes,rank,order,book=codec['nodes'],codec['rank'],codec['order'],codec['book'];assert r['bit_index']==29 and r['Nfit']==20000 and r['Nselect']==8000 and r['registry_counts']==M and r['pool']==[0]
 FIT=(['나가','너거'],['마가','바거']);SELECT=(['다가','라거'],['사다가','하라거']);all_inputs=[]
 for role,pairs in (('FIT',FIT),('SELECT',SELECT)):
  for sw in pairs[0]:
   for uw in pairs[1]:all_inputs.append(dict(role=role,source=sw,query=uw,**states(sw,uw,book)))
 assert r['inputs']==all_inputs;fit=[v for v in all_inputs if v['role']=='FIT'];select=[v for v in all_inputs if v['role']=='SELECT'];maxerr=0.;expected={'RELATION':'RELATION_SIGN','SOURCE_ONLY':'SOURCE_SIGN','QUERY_ONLY':'QUERY_SIGN','NULL':'NONE','KNOWN':'NONE'}
 for law,saved in r['cases'].items():
  scores=[dict(mode='NONE',gain_bits=0.,cost_bits=0.,score_bits=0.)]
  for mode in MODES:
   D=4 if mode=='FREE4' else 1;N=np.zeros(D,dtype=int);G=np.zeros(D);H=np.zeros(D)
   for e in fit:
    s,q=e['s'],e['q'];p=parent(nodes,rank,probability(law,s,q) if law=='KNOWN' else .5);lo,hi,mid=map(int,nodes[0,:3]);bp=p[(rank>=mid)&(rank<hi)].sum()/p.sum();cell=2*s+q if D==4 else 0;f=1 if D==4 else phi(mode,s,q)
    for t,count in ((0,int(round(5000*(1-probability(law,s,q))))),(1,int(round(5000*probability(law,s,q))))):N[cell]+=count;G[cell]+=count*f*(t-bp);H[cell]+=count*f*f*bp*(1-bp)
   value=np.minimum(1,np.maximum(-1,G/(1+H)));sm=saved['moments'][mode]
   for key,test in (('N',N),('G',G),('H',H),('value',value)):assert np.allclose(test,sm[key],atol=1e-9,rtol=0),(law,mode,key)
   gain=0.
   for k,e in enumerate(select):
    s,q=e['s'],e['q'];p=parent(nodes,rank,probability(law,s,q) if law=='KNOWN' else .5);v=float(value[2*s+q] if D==4 else value[0]*phi(mode,s,q));out,logs=read(p,{0:v},nodes,rank);savedprob=arc[law+'_'+mode][k];maxerr=max(maxerr,float(np.max(np.abs(out-savedprob))));assert np.max(np.abs(np.log(out/p)-logs))<1e-12;lo,hi,mid=map(int,nodes[0,:3]);g0,g1=int(order[lo]),int(order[mid]);nr=int(round(2000*probability(law,s,q)));gain+=(2000-nr)*math.log2(out[g0]/p[g0])+nr*math.log2(out[g1]/p[g1])
   cost=charge(mode);scores.append(dict(mode=mode,gain_bits=gain,cost_bits=cost,score_bits=gain-cost))
  for test,actual in zip(scores,saved['scores']):assert test['mode']==actual['mode'] and all(abs(test[key]-actual[key])<1e-8 for key in ('gain_bits','cost_bits','score_bits'))
  assert max(scores,key=lambda e:e['score_bits'])['mode']==saved['selected']==expected[law]
 assert maxerr<1e-12;assert r['float_parameter_payload_bytes']=={'RELATION_SIGN':8,'FREE4':32};assert r['common_codec_archive_bytes']==(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz').stat().st_size
 original=parent(nodes,rank);assert np.max(np.abs(original-arc['parent']))<1e-15;theta={int(k):v for k,v in r['nested_theta'].items()};out,logs=read(original,theta,nodes,rank);assert np.max(np.abs(out-arc['nested']))<1e-12 and np.max(np.abs(np.log(out/original)-logs))<1e-12
 for key,e in r['edges'].items():
  sw,uw=key.split('|');test=states(sw,uw,book);assert test==e
  if uw!='':assert test['phi']==0
 assert r['edges']['가|']['phi']==-1 and r['edges']['가|']['q']==0
 op=states('다가','사다가',book);sf=states('라거','사다가',book)['phi'];qf=states('다가','하라거',book)['phi'];bf=states('라거','하라거',book)['phi'];assert sf==qf==-op['phi'] and bf==op['phi']
 for key,value in (('sourceflip',sf),('queryflip',qf),('bothflip',bf)):
  out,_=read(original,{0:value},nodes,rank);assert np.max(np.abs(out-arc[key]))<1e-12
 assert np.max(np.abs(arc['bothflip']-arc['RELATION_RELATION_SIGN'][0]))<1e-12 and np.max(np.abs(arc['zero']-original))<1e-12
 G=H=N=0.
 for e in fit:
  prob=probability('RELATION',e['s'],e['q']);f=e['phi']
  for t,c in ((0,int(round(2500*(1-prob)))),(1,int(round(2500*prob)))):N+=c;G+=f*c*(t-.5);H+=f*f*c*.25
 old=r['cases']['RELATION']['moments']['RELATION_SIGN'];assert old['N']==[int(2*N)] and abs(old['G'][0]-2*G)<1e-12 and abs(old['H'][0]-2*H)<1e-12
 out=dict(status='PASS',string_bits_packed_states_edges=True,all_case_counts_coefficients_costs_selection=True,dense_legal_normalization_and_nested=True,source_query_flip_and_fixed_parent_compose=True,same_free4_shared_prediction=True,max_probability_error=maxerr,provided_source_and_query_not_discovery=True,result_sha256=sha(HERE/'RESULT.json'));(HERE/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
