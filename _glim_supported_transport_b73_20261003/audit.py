import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math,hashlib,itertools,time,sys
from pathlib import Path
import numpy as np
import kernel as k
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent));from glim_encoder import encode_syllable
def load(name):return json.loads((H/name).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def independent(p,count,field,triple,rates,order):
    coords=np.arange(11172);stride=(588,28,1)[field];roles=(coords//stride)%(19,21,28)[field];a,b,c=triple;ia=coords[roles==a];ib=ia+(b-a)*stride;ic=ia+(c-a)*stride;pa,pb,pc=p[ia],p[ib],p[ic];u=rates[0]*(count[ib]==0);v=rates[1]*(count[ic]==0);out=p.copy();out[ia]=(1-u)*pa
    if not order:out[ib]=(1-v)*(pb+u*pa);out[ic]=pc+v*(pb+u*pa)
    else:out[ib]=(1-v)*pb+u*pa;out[ic]=pc+v*pb
    return out
start=time.perf_counter();lock=load('LOCK.json')
for item in lock['files']:assert sha(item['path'])==item['sha256']
result=load('RESULT.json');z=dict(np.load(H/'CHECKS.npz'));codec=k.Codec(encode_syllable);checked=0;maxerr=0.
for record in result['full_checks']:
    q=z[record['key']];count=z[record['key']+'_count'];ref=independent(z['parent'],count,record['field'],record['triple'],record['rates'],record['order']);error=float(np.max(np.abs(q-ref)));maxerr=max(maxerr,error);assert error<1e-12 and abs(q.sum()-1)<1e-12 and np.all(q>0) and np.array_equal(q[11172:],z['parent'][11172:]);checked+=len(q)
# All1200 cases recomputed against an independent closed expression.
grid=np.linspace(0,.5,5);triples=((0,1,2),(0,1,2),(0,8,4));coords=np.arange(11172);cases=gradcases=0
for field,triple in enumerate(triples):
    stride=(588,28,1)[field];roles=coords//stride%(19,21,28)[field];graphs=[k.Graph(codec,field,triple,i) for i in (0,1)]
    for pattern in itertools.product((0,1),repeat=3):
        count=np.full(11174,2,int)
        for role,value in zip(triple,pattern):count[coords[roles==role]]=value
        for order,graph in enumerate(graphs):
            for rates in itertools.product(grid,repeat=2):
                q=graph.bind(count,rates).apply(z['parent']);ref=independent(z['parent'],count,field,triple,rates,order);assert np.allclose(q,ref,rtol=0,atol=1e-15);cases+=1
            # Independent3x3 matrix differentiation; only one frame has observations.
            ge=float(pattern[1]==0);gf=float(pattern[2]==0);A=np.eye(3);B=np.eye(3);DA=np.zeros((3,3));DB=np.zeros((3,3));A[0,0]=1-.25*ge;A[1,0]=.25*ge;B[1,1]=1-.375*gf;B[2,1]=.375*gf;DA[0,0]=-ge;DA[1,0]=ge;DB[1,1]=-gf;DB[2,1]=gf;idx=np.asarray(triple)*stride;parent=z['parent'][idx];obs=np.asarray([80.,15.,5.]);observed=np.zeros(11174);observed[idx]=obs
            if order==0:q=B@A@parent;directions=(B@DA@parent,DB@A@parent)
            else:q=A@B@parent;directions=(A@DB@parent,DA@B@parent)
            gradient=[float(np.dot(obs/q,d)) for d in directions];native=graph.bind(count,(.25,.375)).gradient(z['parent'],observed);assert np.allclose(native,gradient,rtol=1e-10,atol=1e-8);gradcases+=1
for field,triple in enumerate(triples):
    outputs=[]
    for parent in (0,1):
        prefix=f'mix_{field}_{parent}';ref=independent(z[prefix+'_parent'],z[prefix+'_count'],field,triple,(.5,.375),0);assert np.allclose(ref,z[prefix],rtol=0,atol=1e-15);outputs.append(ref)
    assert np.allclose((outputs[0]+outputs[1])/2,z[f'mix_{field}_mean'],rtol=0,atol=1e-15)
controlled=load('CONTROLLED.json');p=z['toy_parent'];count=z['toy_prior'];obs=z['toy_target'];records=[]
for record in controlled['records']:
    rates=record['rates'];adaptive=independent(p,count,2,(0,8,4),rates,0);plain=independent(p,np.zeros(11174,int),2,(0,8,4),rates,0);values=dict(adaptive_gain_bits=float(np.dot(obs,np.log2(adaptive/p))),unconditional_gain_bits=float(np.dot(obs,np.log2(plain/p))),NULL_gain_bits=float(np.dot(2000*p,np.log2(adaptive/p))))
    for name,value in values.items():assert abs(record[name]-value)<1e-8
    records.append(dict(rates=rates,**values))
assert max(records,key=lambda r:r['adaptive_gain_bits'])['rates']==[.5,.5] and max(records,key=lambda r:r['NULL_gain_bits'])['rates']==[0.,0.]
assert abs(np.sum([.8,.275,.325])-controlled['invalid_posttarget_gate_sum'])<1e-15
graph=k.Graph(codec,2,(0,8,4));rejected=0
for count in (np.full(11174,float(2**63)),np.full(11174,2**63,dtype=np.uint64)):
    try:graph.bind(count,(.25,.5))
    except ValueError:rejected+=1
assert rejected==2
for count in (np.full(11174,2**63-1,dtype=np.int64),np.full(11174,2**63-1,dtype=np.uint64),np.full(11174,np.nextafter(float(2**63),0))):
    bound=graph.bind(count,(.25,.5));assert np.all(bound.counts>0) and np.array_equal(bound.apply(z['parent']),z['parent'])
first=graph.bind(np.zeros(11174,int),(.25,.5));second=graph.bind(np.ones(11174,int),(.25,.5));compound=k.Bound((first.edges[0],),first.counts).compose(k.Bound((second.edges[1],),second.counts));assert compound.storage()['prior_snapshot_bytes']==178784 and compound.storage()['prior_snapshots']==2
out=dict(status='PASS',saved_full_distribution_coordinates=checked,independent_dense_cases=cases,independent_matrix_gradient_cases=gradcases,mixture_parent_cases=6,controlled_grid_cases=len(records),max_saved_coordinate_error=maxerr,result_sha256=sha(H/'RESULT.json'),runtime_seconds=time.perf_counter()-start,scope='provided synthetic states/targets; no natural relation/ownership/wholecost claim')
(H/'AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out))
