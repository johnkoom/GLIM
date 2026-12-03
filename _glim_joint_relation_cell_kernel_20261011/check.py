from pathlib import Path
import sys,json,hashlib,time,math
from collections import Counter
from fractions import Fraction
H=Path(__file__).resolve().parent
for name in ['_glim_raw_field_constraints_20261011','_glim_causal_relation_bank_20261011','_glim_frozen_joint_parent_adapter_20261011']:sys.path.insert(0,str(H.parent/name))
from adapter import FrozenR
from kernel import Partition,EOS
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
t=time.perf_counter();old=H.parent/'_glim_conditional_fields_b114_20261006'
freeze=json.loads((old/'MODEL_FREEZE.json').read_text())
for name in ['PARENT','CODEC']:assert hashlib.sha256((old/(name+'.json')).read_bytes()).hexdigest()==freeze[name]
book=json.loads((old/'CODEC.json').read_text(encoding='utf-8-sig'))
payload=json.loads((old/'PARENT.json').read_text(encoding='utf-8-sig'))
parent=FrozenR(payload,book,H.parent/'_glim_bounded_partition_b111_20261006'/'core.py');del payload
sources=[[],[0xAC00+j*588+j*28+j for j in range(4)]]
thetas=[[0.]*12,[.25 if k%2==0 else -.25 for k in range(12)],[.25]*12,[-.25]*12]
cases=[];max_p=0.;max_z=0.;max_g=0.;max_fd=0.;prepare_times=[];kernel_times=[];dense_times=[]
def raw_fields(y):
    i=y-0xAC00
    return i//588,i//28%21,i%28
for source in sources:
    prep=time.perf_counter();state=parent.initial()
    for y in source:state=parent.advance(state,chr(y))
    view=parent.view(state);partition=Partition(book,source);read=partition.compile_parent(view)
    prepare_times.append(time.perf_counter()-prep)
    # Different representation and loop from the production mask categories.
    masks=[];phis=[]
    for y in range(0xAC00,0xD7A4):
        target=raw_fields(y);phi=[0]*12
        for d,sy in enumerate(reversed(source)):
            sf=raw_fields(sy)
            for f in range(3):phi[3*d+f]=int(sf[f]==target[f])
        masks.append(sum(v<<k for k,v in enumerate(phi)));phis.append(phi)
    assert Counter(masks)==partition.cardinality
    r=[float(view.background+view.extra.get(y,Fraction(0))) for y in range(0xAC00,0xD7A4)]
    independent_tail=1.-math.fsum(r)
    assert abs(independent_tail-float(read.tail))<1e-12
    groups={}
    for i,mask in enumerate(masks):groups.setdefault(mask,[]).append(i)
    for ti,theta in enumerate(thetas):
        tk=time.perf_counter();result=read.evaluate(theta);kernel_times.append(time.perf_counter()-tk)
        td=time.perf_counter()
        score=[math.fsum(w*v for w,v in zip(theta,phi)) for phi in phis]
        z=math.fsum([independent_tail,*[p*math.exp(s) for p,s in zip(r,score)]])
        q=[p*math.exp(s)/z for p,s in zip(r,score)]
        expectation=[math.fsum(p*phi[k] for p,phi in zip(q,phis)) for k in range(12)]
        dense_times.append(time.perf_counter()-td)
        zerr=abs(math.exp(result['logZ'])-z);max_z=max(max_z,zerr);assert zerr<1e-12
        perr=max(abs(math.exp(read.log_probability(y,result))-p) for y,p in zip(range(0xAC00,0xD7A4),q));max_p=max(max_p,perr);assert perr<1e-12
        gerr=max(abs(a-b) for a,b in zip(result['expectation'],expectation));max_g=max(max_g,gerr);assert gerr<1e-12
        assert abs(math.fsum(q)+result['tail_probability']-1)<1e-12 and min(q)>0
        for y in [ord(' '),ord('.'),ord('Ω'),EOS]:
            expected=float(view.background+view.extra.get(y,Fraction(0)))/z
            assert abs(math.exp(read.log_probability(y,result))-expected)<1e-12
        for y in [0xAC00,EOS]:
            target=raw_fields(y) if y!=EOS else None
            observed=[int(sf[f]==target[f]) if target else 0 for sy in reversed(source) for sf in [raw_fields(sy)] for f in range(3)]
            observed+= [0]*(12-len(observed))
            assert max(abs(a-(b-c)) for a,b,c in zip(read.loss_gradient(y,result),expectation,observed))<1e-12
        if not source or ti==0:
            assert max(abs(a-b) for a,b in zip(q,r))<1e-12
        for k in range(12):
            plus=theta.copy();minus=theta.copy();eps=1e-5;plus[k]+=eps;minus[k]-=eps
            derivative=(read.evaluate(plus)['logZ']-read.evaluate(minus)['logZ'])/(2*eps)
            error=abs(derivative-result['expectation'][k]);max_fd=max(max_fd,error);assert error<1e-8
        large=next(indices for indices in groups.values() if len(indices)>1)
        i,j=large[:2]
        samecell_error=abs((read.log_probability(0xAC00+i,result)-read.log_probability(0xAC00+j,result))-(math.log(r[i])-math.log(r[j])))
        assert samecell_error<1e-12
        crosscell_delta=0.
        if source and ti!=0:
            zero=groups[0][0];other=source[0]-0xAC00
            crosscell_delta=(read.log_probability(0xAC00+other,result)-read.log_probability(0xAC00+zero,result))-(math.log(r[other])-math.log(r[zero]))
            assert abs(crosscell_delta-score[other])<1e-12 and abs(crosscell_delta)>1e-6
        cases.append({'source_ordinals':source,'theta_index':ti,'cells':len(partition.cardinality),'Z':math.exp(result['logZ']),'tail_probability':result['tail_probability'],'within_cell_log_odds_error':samecell_error,'cross_cell_log_odds_delta':crosscell_delta})
result={'verdict':'PASS_SPARSE_JOINT_RELATION_NORMALIZER_AND_GRADIENT_COMPONENT','cases':cases,'maximum_probability_difference':max_p,'maximum_Z_difference':max_z,'maximum_expectation_difference':max_g,'maximum_finite_difference_error':max_fd,'direct_probability_rows':8*11172,'finite_difference_coordinates':96,'maximum_cells':max(c['cells'] for c in cases),'parent_view_and_partition_prepare_seconds':prepare_times,'kernel_evaluate_seconds':kernel_times,'independent_dense_oracle_seconds':dense_times,'timings_are_not_matched_cost_benchmark':True,'theta_learned':False,'natural_raw_documents_read':0,'natural_quality_measured':False,'native_exclusive_advantage':False,'whole_LM_cost_measured':False,'seconds_child':time.perf_counter()-t}
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
