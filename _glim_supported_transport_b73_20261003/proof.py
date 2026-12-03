import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,math,hashlib,time,itertools
from pathlib import Path
import numpy as np
import kernel as k
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent));from glim_encoder import encode_syllable
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,obj):(H/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def reference(p,count,field,triple,rates,order):
    q=p.copy();stride=(588,28,1)[field];coords=np.arange(11172);roles=coords//stride%(19,21,28)[field];steps=[(triple[0],triple[1],rates[0]),(triple[1],triple[2],rates[1])]
    if order:steps.reverse()
    for a,b,rate in steps:
        src=coords[roles==a];dst=src+(b-a)*stride;amount=rate*(count[dst]==0)*q[src].copy();q[src]-=amount;q[dst]+=amount
    return q
def reference_gradient(p,count,field,triple,rates,order,observed):
    a,b,c=triple;stride=(588,28,1)[field];base=np.arange(11172);roles=base//stride%(19,21,28)[field];ia=base[roles==a];ib=ia+(b-a)*stride;ic=ia+(c-a)*stride;pa,pb,pc=p[ia],p[ib],p[ic];ge=(count[ib]==0);gf=(count[ic]==0);u=rates[0]*ge;v=rates[1]*gf
    if not order:
        qa=(1-u)*pa;qb=(1-v)*(pb+u*pa);qc=pc+v*(pb+u*pa);de=(-pa*ge,(1-v)*pa*ge,v*pa*ge);df=(np.zeros_like(pa),-(pb+u*pa)*gf,(pb+u*pa)*gf)
    else:
        qa=(1-u)*pa;qb=(1-v)*pb+u*pa;qc=pc+v*pb;de=(-pa*ge,pa*ge,np.zeros_like(pa));df=(np.zeros_like(pa),-pb*gf,pb*gf)
    ratio=[observed[ids]/prob for ids,prob in zip((ia,ib,ic),(qa,qb,qc))];out=[float(sum(np.dot(r,d) for r,d in zip(ratio,derivative))) for derivative in (de,df)];return out if not order else out[::-1]
def main():
    start=time.perf_counter();lock=json.loads((H/'LOCK.json').read_text(encoding='utf8'))
    for item in lock['files']:assert sha(item['path'])==item['sha256']
    codec=k.Codec(encode_syllable);p=np.arange(1,11175,dtype=float);p/=p.sum();original=p.copy();coords=np.arange(11172);triples=((0,1,2),(0,1,2),(0,8,4));grid=np.linspace(0,.5,5);sentinels=(0,588,11171,11172,11173);dense_n=points=map_n=grad_n=0;max_error=max_mass=max_fd=0.;archive={};checks=[]
    for field,triple in enumerate(triples):
        stride=(588,28,1)[field];roles=coords//stride%(19,21,28)[field];graphs=[k.Graph(codec,field,triple,order) for order in (0,1)]
        for edge in graphs[0].edges:
            expected=np.where(roles==edge.a,coords+(edge.b-edge.a)*stride,coords)
            native=np.asarray([codec.replace(int(i),field,edge.a,edge.b) for i in coords]);assert np.array_equal(native,expected);map_n+=11172
        for pattern in itertools.product((0,1),repeat=3):
            count=np.full(len(p),2,dtype=int)
            for role,value in zip(triple,pattern):count[coords[roles==role]]=value
            before=count.copy()
            for order,graph in enumerate(graphs):
                for rates in itertools.product(grid,repeat=2):
                    program=graph.bind(count,rates);q=program.apply(p);ref=reference(p,count,field,triple,rates,order);error=float(np.max(np.abs(q-ref)));mass=abs(float(q.sum())-1);max_error=max(max_error,error);max_mass=max(max_mass,mass);assert error<1e-12 and mass<1e-12 and np.all(q>=.25*p-1e-16) and np.array_equal(q[11172:],p[11172:]);dense_n+=1
                    for i in sentinels:assert abs(program.read(p,i)-q[i])<1e-12;points+=1
                    if rates==(.25,.5):
                        for i in range(len(p)):assert abs(program.read(p,i)-q[i])<1e-12;points+=1
                        key=f'full_{len(checks)}';archive[key]=q;archive[key+'_count']=count;checks.append(dict(key=key,field=field,triple=triple,rates=rates,order=order))
                rates=(.25,.375);bound=graph.bind(count,rates);observed=np.zeros(len(p));observed[np.asarray(triple)*stride]=(80,15,5);g=bound.gradient(p,observed);refg=reference_gradient(p,count,field,triple,rates,order,observed);assert np.allclose(g,refg,rtol=1e-10,atol=1e-8)
                fd=[]
                for j in ((0,1) if order==0 else (1,0)):
                    plus=list(rates);minus=list(rates);plus[j]+=1e-6;minus[j]-=1e-6;fd.append(float(np.dot(observed,np.log(graph.bind(count,plus).apply(p)))-np.dot(observed,np.log(graph.bind(count,minus).apply(p))))/2e-6)
                err=float(np.max(np.abs(np.asarray(fd)-g)));max_fd=max(max_fd,err);assert err<=1e-6;grad_n+=1
                assert np.array_equal(bound.apply(p,active=False),p);zero=graph.bind(count,(0,0));assert np.array_equal(zero.apply(p),p)
                # Bind snapshots prior counts; editing caller state cannot alter this operator.
                frozen=bound.apply(p);mut=count.copy();newbound=graph.bind(mut,rates);mut[:]=0;assert np.array_equal(newbound.apply(p),frozen)
                first=k.Bound((bound.edges[0],),bound.counts);second=k.Bound((bound.edges[1],),bound.counts);assert np.allclose(first.compose(second).apply(p),bound.apply(p),rtol=0,atol=1e-15)
            assert np.array_equal(count,before)
    rng=np.random.default_rng(7301);mixtures=[]
    for field,triple in enumerate(triples):
        graph=k.Graph(codec,field,triple);parents=[rng.random(len(p))+.01 for _ in range(2)];parents=[v/v.sum() for v in parents];states=[rng.integers(0,3,len(p)) for _ in range(2)];outputs=[]
        for index in (0,1):
            program=graph.bind(states[index],(.5,.375));q=program.apply(parents[index]);ref=reference(parents[index],states[index],field,triple,(.5,.375),0);assert np.allclose(q,ref,rtol=0,atol=1e-15)
            for i in range(len(p)):assert abs(program.read(parents[index],i)-q[i])<1e-12;points+=1
            outputs.append(q);key=f'mix_{field}_{index}';archive[key]=q;archive[key+'_parent']=parents[index];archive[key+'_count']=states[index]
        mix=(outputs[0]+outputs[1])/2;pooled=graph.bind(states[0]+states[1],(.5,.375)).apply((parents[0]+parents[1])/2);diff=float(np.max(np.abs(mix-pooled)));assert diff>1e-8 and abs(mix.sum()-1)<1e-12;mixtures.append(dict(field=field,incorrect_pooled_max_error=diff));archive[f'mix_{field}_mean']=mix
    # Two provided frames share lambda but have different immutable recipient support.
    graph=k.Graph(codec,2,(0,8,4));ids=np.asarray([[0,8,4],[28,36,32]]);toy=np.full(11174,1e-8/(11174-6));toy[ids.ravel()]=np.tile(np.asarray([.8,.15,.05])*.5*(1-1e-8),2);prior=np.ones(11174,int);prior[ids[0]]=np.asarray([1,0,0]);prior[ids[1]]=np.asarray([1,0,1]);target=np.zeros(11174);target[ids[0]]=(400,275,325);target[ids[1]]=(400,550,50);records=[]
    for rates in itertools.product(grid,repeat=2):
        adaptive=graph.bind(prior,rates).apply(toy);plain=graph.bind(np.zeros(11174,int),rates).apply(toy);records.append(dict(rates=rates,adaptive_gain_bits=float(np.dot(target,np.log2(adaptive/toy))),unconditional_gain_bits=float(np.dot(target,np.log2(plain/toy))),NULL_gain_bits=float(np.dot(2000*toy,np.log2(adaptive/toy)))))
    winner=max(records,key=lambda r:r['adaptive_gain_bits']);plain_winner=max(records,key=lambda r:r['unconditional_gain_bits']);null=max(records,key=lambda r:r['NULL_gain_bits']);assert winner['rates']==(.5,.5) and winner['adaptive_gain_bits']>plain_winner['unconditional_gain_bits'] and null['rates']==(0.,0.);seen=graph.bind(np.ones(11174,int),(.5,.5));assert np.array_equal(seen.apply(toy),toy)
    correct=np.asarray([.4,.275,.325]);invalid=np.asarray([.8,.275,.325]);assert abs(correct.sum()-1)<1e-15 and abs(invalid.sum()-1.4)<1e-15
    invalid_inputs=0
    for count,rates in ((np.full(11174,-1),(.2,.3)),(np.full(11174,.5),(.2,.3)),(np.ones(11174),(-.1,.3)),(np.ones(11174),(.2,float('nan'))),(np.full(11174,float(2**63)),(.2,.3)),(np.full(11174,2**63,dtype=np.uint64),(.2,.3))):
        try:graph.bind(count,rates)
        except ValueError:invalid_inputs+=1
    bound=graph.bind(prior,(.25,.5))
    for index in (-1,11174,1.5):
        try:bound.read(toy,index)
        except ValueError:invalid_inputs+=1
    assert invalid_inputs==9 and np.array_equal(p,original)
    valid_boundaries=(np.full(11174,np.iinfo(np.int64).max,dtype=np.int64),np.full(11174,2**63-1,dtype=np.uint64),np.full(11174,np.nextafter(float(2**63),0)))
    for count in valid_boundaries:
        check=graph.bind(count,(.25,.5));assert np.all(check.counts>0) and np.array_equal(check.apply(p),p)
    first_state=graph.bind(np.zeros(11174,int),(.25,.5));second_state=graph.bind(np.ones(11174,int),(.25,.5));composed=k.Bound((first_state.edges[0],),first_state.counts).compose(k.Bound((second_state.edges[1],),second_state.counts));stats=composed.storage();assert stats['prior_snapshots']==2 and stats['prior_snapshot_bytes']==2*11174*8
    assert np.allclose(composed.apply(p),first_state.edges[0].linear(p),rtol=0,atol=1e-15)
    archive['parent']=p;archive['toy_parent']=toy;archive['toy_prior']=prior;archive['toy_target']=target;np.savez_compressed(H/'CHECKS.npz',**archive);write('CONTROLLED.json',dict(records=records,adaptive=winner,unconditional=plain_winner,NULL=null,invalid_posttarget_gate_sum=float(invalid.sum())))
    result=dict(status='COMPONENT_PASS',natural_training=False,native_raw_replacements=map_n,dense_grid_cases=dense_n,full_point_distributions=len(checks)+6,point_reads=points,joint_gradient_cases=grad_n,max_native_reference_error=max_error,max_mass_error=max_mass,max_FD_error=max_fd,mixtures=mixtures,invalid_inputs=invalid_inputs,accepted_int64_boundary_cases=3,composed_different_states=stats,full_checks=checks,controlled_adaptive_gain_bits=winner['adaptive_gain_bits'],controlled_unconditional_gain_bits=plain_winner['unconditional_gain_bits'],costs=dict(codec_word_array_bytes=codec.words.nbytes,two_lambda_float_payload_bytes=16,example_prior_snapshot_bytes=bound.counts.nbytes,example_gate_arrays_bytes=sum(e.gate.nbytes for e in bound.edges),six_map_arrays_bytes=sum(e.source.nbytes+e.target.nbytes for f,t in enumerate(triples) for e in k.Graph(codec,f,t).edges),archive_bytes=(H/'CHECKS.npz').stat().st_size,host_inverse_index_and_totalcost_unmeasured=True),runtime_seconds=time.perf_counter()-start,scope='provided prior support/triples/targets; synthetic component; no natural quality or canonicalownership')
    write('RESULT.json',result);print(json.dumps({key:result[key] for key in ('status','native_raw_replacements','dense_grid_cases','full_point_distributions','point_reads','joint_gradient_cases','max_FD_error','controlled_adaptive_gain_bits','controlled_unconditional_gain_bits','runtime_seconds','costs')}))
if __name__=='__main__':main()
