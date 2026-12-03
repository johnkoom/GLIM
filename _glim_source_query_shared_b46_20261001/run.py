import json,math
from pathlib import Path
import core
import numpy as np
HERE=Path(__file__).resolve().parent
FIT=(['나가','너거'],['마가','바거']);SELECT=(['다가','라거'],['사다가','하라거'])

def main():
 lock=json.loads((HERE/'LOCK.json').read_text());assert all(core.sha(Path(e['path']))==e['sha256'] for e in lock['files']);codec=core.codec_load();assert [((int(codec.book[ord(ch)-0xac00])>>29)&1) for ch in ('가','거')]==[1,0]
 assert not set(FIT[0])&set(SELECT[0]) and not set(FIT[1])&set(SELECT[1]);cases={};arrays={};inputs=[]
 for role,pairs in (('FIT',FIT),('SELECT',SELECT)):
  for sw in pairs[0]:
   for uw in pairs[1]:inputs.append(dict(role=role,source=sw,query=uw,**core.operands(sw,uw,codec)))
 for law in ('RELATION','SOURCE_ONLY','QUERY_ONLY','NULL','KNOWN'):
  case,p=core.inspect(codec,law,FIT,SELECT);cases[law]=case
  for mode,prob in p.items():arrays[law+'_'+mode]=prob
 expected={'RELATION':'RELATION_SIGN','SOURCE_ONLY':'SOURCE_SIGN','QUERY_ONLY':'QUERY_SIGN','NULL':'NONE','KNOWN':'NONE'};assert {k:v['selected'] for k,v in cases.items()}==expected
 r=cases['RELATION'];score={v['mode']:v for v in r['scores']};assert abs(score['RELATION_SIGN']['gain_bits']-score['FREE4']['gain_bits'])<1e-9 and score['RELATION_SIGN']['cost_bits']<score['FREE4']['cost_bits'];assert all(score[k]['gain_bits']<1e-9 for k in ('ROOT','SOURCE_SIGN','QUERY_SIGN'));same_error=float(np.max(np.abs(arrays['RELATION_RELATION_SIGN']-arrays['RELATION_FREE4'])));assert same_error<1e-12
 parent=core.parent(codec);states=core.operands('다가','사다가',codec);phi=states['phi'];base=codec.read(parent,{0:phi})[0];sourceflip=core.operands('라거','사다가',codec)['phi'];queryflip=core.operands('다가','하라거',codec)['phi'];bothflip=core.operands('라거','하라거',codec)['phi'];assert sourceflip==queryflip==-phi and bothflip==phi
 np0=codec.read(parent,{0:0})[0];assert np.max(np.abs(np0-parent))<1e-15
 edges={}
 for sw,uw in (('', '가'),('X','가'),('가','X'),('가','가나다라마'),('가','')):
  op=core.operands(sw,uw,codec);edges[sw+'|'+uw]=op
  if uw!='':assert op['phi']==0 and np.max(np.abs(codec.read(parent,{0:op['phi']})[0]-parent))<1e-15
 assert edges['가|']['q']==0 and edges['가|']['phi']==-1
 nested={0:.2*phi,int(codec.nodes[0,3]):-.3*phi};nq,_,mass=codec.read(parent,nested);path=np.zeros(11172)
 for ni,v in nested.items():
  lo,hi,mid=map(int,codec.nodes[ni,:3]);left,right=codec.order[lo:mid],codec.order[mid:hi];b=parent[right].sum()/parent[codec.order[lo:hi]].sum();norm=math.log1p(b*math.expm1(v));path[left]-=norm;path[right]+=v-norm
 nested_error=float(np.max(np.abs(np.log(nq/parent)-path)));assert nested_error<1e-12 and abs(nq.sum()+.02-1)<1e-12
 for glyph in (0,11171,int(codec.order[int(codec.nodes[0,2])])):assert abs(codec.point(glyph,mass,nested)-nq[glyph])<1e-15
 # Equal integer split preserves all fixed-parent sufficient statistics.
 ng=r['moments']['RELATION_SIGN'];halfN=halfG=halfH=0.
 for op in (item for item in inputs if item['role']=='FIT'):
  right=int(round(2500*core.right_probability('RELATION',op['s'],op['q'])));halfN+=2500;halfG+=op['phi']*(right-2500*.5);halfH+=op['phi']**2*2500*.25
 assert ng['N']==[int(halfN*2)] and abs(ng['G'][0]-2*halfG)<1e-12 and abs(ng['H'][0]-2*halfH)<1e-12
 arrays.update(parent=parent,nested=nq,zero=np0,sourceflip=codec.read(parent,{0:sourceflip})[0],queryflip=codec.read(parent,{0:queryflip})[0],bothflip=codec.read(parent,{0:bothflip})[0]);np.savez(HERE/'PROBABILITIES.npz',**arrays)
 result=dict(status='PASS_COMPONENT',cases=cases,inputs=inputs,edges=edges,bit_index=29,predicate='B.LAST29 x U.LAST29',Nfit=20000,Nselect=8000,Qcharge=16,registry_counts=core.M,pool=[0],outside_mass=.02,shared_free_probability_max_error=same_error,nested_theta={str(k):v for k,v in nested.items()},nested_path_error=nested_error,fixed_parent_compose=True,flip_and_doubleflip=True,float_parameter_payload_bytes={'RELATION_SIGN':8,'FREE4':32},common_codec_archive_bytes=(HERE.parent/'_glim_legal_fork_b34_20261001/CODEC.npz').stat().st_size,probability_archive_sha256=core.sha(HERE/'PROBABILITIES.npz'),claim='Provided source/query/predicate and synthetic law. No natural LM result, discovery, efficiency, or GLIM uniqueness claim.')
 (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps({k:result[k] for k in ('status','shared_free_probability_max_error','nested_path_error','cases')}))
if __name__=='__main__':main()
