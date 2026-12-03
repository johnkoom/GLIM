import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,math,hashlib,importlib.util,struct
from pathlib import Path
import numpy as np
from kernel import Codec,Operator,Program,FIELDS
H=Path(__file__).resolve().parent;R=H.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b):assert np.max(np.abs(np.asarray(a)-np.asarray(b)),initial=0)<2e-11,(a,b)
def likelihood(p,counts):
    use=counts>0;return float(np.sum(counts[use]*np.log(p[use])))
def learner(codec,parent,counts):
    # Supplied operator registry, not relation/rule induction.
    mappings={(a,b):Operator(codec,0,a,b,0.) for a,b in ((0,1),(1,2))};best=None;scores={};candidates=0
    for order,pairs in (('FORWARD',((0,1),(1,2))),('REVERSE',((1,2),(0,1)))):
        for first in np.linspace(0,.5,9):
            for second in np.linspace(0,.5,9):
                ops=[]
                for pair,eta in zip(pairs,(first,second)):
                    template=mappings[pair];clone=Operator.__new__(Operator);clone.__dict__=template.__dict__.copy();clone.eta=float(eta);ops.append(clone)
                program=Program(ops);q=program.apply(parent);value=likelihood(q,counts);rank=(value,-first-second,order=='FORWARD');candidates+=1
                family='IDENTITY' if first==second==0 else 'SINGLE' if first==0 or second==0 else order;scores[family]=max(scores.get(family,-math.inf),value)
                if best is None or rank>best['rank']:best=dict(rank=rank,order=order,eta=[float(first),float(second)],program=program,q=q,loglikelihood=value)
    return best,scores,candidates
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(sha(e['path'])==e['sha256'] for e in lock['files'])
    s=importlib.util.spec_from_file_location('native_encoder',R/'glim_encoder.py');enc=importlib.util.module_from_spec(s);s.loader.exec_module(enc);codec=Codec(enc.encode_syllable);mapping_checks=0;uniform_effect={};probability_checks=0
    positive=np.arange(1,11175,dtype=float);positive/=positive.sum();zero=Program([]);close(zero.apply(positive),positive)
    for field,(_,_,size,stride) in enumerate(FIELDS):
        ops=[Operator(codec,field,a,b,.5) for a,b in ((0,1),(1,2))]
        for op in ops:
            for i in range(11172):
                role=i//stride%size;expected=i+(op.b-op.a)*stride if role==op.a else i;assert codec.replace(i,field,op.a,op.b)==expected;mapping_checks+=1
        fwd=Program(ops);rev=Program(ops[::-1]);q=fwd.apply(positive);assert np.all(q>=.25*positive-1e-18) and np.all(q>0);close(q.sum(),positive.sum());close(q[-2:],positive[-2:]);close(fwd.apply(positive,active=False),positive);close(zero.compose(fwd).apply(positive),fwd.apply(positive));close(Program([ops[0]]).compose(Program([ops[1]])).apply(positive),fwd.apply(positive))
        for i in range(11174):close(fwd.read(positive,i),q[i]);probability_checks+=1
        u=np.ones(11174)/11174;changed=ops[0].apply(u);uniform_effect[str(field)]=float(np.max(np.abs(changed-u)));assert uniform_effect[str(field)]>0
    parent=np.zeros(11174);indices=np.asarray([0,588,1176]);parent[indices]=(.8,.15,.05);counts=np.zeros(11174);counts[indices]=(400,275,325);e=Operator(codec,0,0,1,.5);f=Operator(codec,0,1,2,.5);forward=Program([e,f]);reverse=Program([f,e]);close(forward.apply(parent)[indices],(.4,.275,.325));close(reverse.apply(parent)[indices],(.4,.475,.125));best,scores,candidates=learner(codec,parent,counts);assert best['order']=='FORWARD' and best['eta']==[.5,.5];assert scores['FORWARD']>max(scores['IDENTITY'],scores['SINGLE'],scores['REVERSE'])
    nullcounts=np.zeros(11174);nullcounts[indices]=(800,150,50);null,nscores,ncandidates=learner(codec,parent,nullcounts);assert null['eta']==[0.,0.]
    # Analytic derivatives through FINAL probability; ordinary chain rule.
    eta=(.2,.3);program=Program([Operator(codec,0,0,1,eta[0]),Operator(codec,0,1,2,eta[1])]);gradient=program.gradient(parent,counts);h=1e-6;fd=[]
    for j in range(2):
        vals=[]
        for step in (-h,h):
            v=list(eta);v[j]+=step;probe=Program([Operator(codec,0,0,1,v[0]),Operator(codec,0,1,2,v[1])]);vals.append(likelihood(probe.apply(parent),counts))
        fd.append((vals[1]-vals[0])/(2*h))
    qa=.8*(1-eta[0]);qb=(.15+.8*eta[0])*(1-eta[1]);qc=.05+eta[1]*(.15+.8*eta[0]);explicit=[-400*.8/qa+275*.8*(1-eta[1])/qb+325*.8*eta[1]/qc,-275*(.15+.8*eta[0])/qb+325*(.15+.8*eta[0])/qc];close(gradient,explicit)
    derivative_error=float(np.max(np.abs(np.asarray(fd)-gradient)));assert derivative_error<1e-6
    changed_gradient=Program([Operator(codec,0,0,1,.2),Operator(codec,0,1,2,.4)]).gradient(parent,counts)[0];assert abs(changed_gradient-gradient[0])>1e-4
    packet=b''.join(struct.pack('<BBBd',op.field,op.a,op.b,op.eta) for op in best['program'].operators);(H/'CONTROLLED_PACKET.bin').write_bytes(packet)
    maximum_terms=max(len(forward.coefficients(i)) for i in range(11174));assert maximum_terms==3
    result=dict(status='DIRECTED_ORDERED_TRANSPORT_COMPONENT_PASS',all_Unicode_field_mappings=mapping_checks,dense_point_checks=probability_checks,uniform_noninvariance=uniform_effect,full_positive_legal_mass_and_tails=True,no_active_identity=True,two_step_lower_bound=.25,forward_counterexample=forward.apply(parent)[indices].tolist(),reverse_counterexample=reverse.apply(parent)[indices].tolist(),controlled_fit=dict(counts=counts[indices].astype(int).tolist(),order=best['order'],eta=best['eta'],finite_candidate_count=candidates,loglikelihood=scores,gain_over_parent_bits=(best['loglikelihood']-scores['IDENTITY'])/math.log(2)),NULL_eta=null['eta'],NULL_candidate_count=ncandidates,final_joint_gradient=gradient,explicit_three_state_gradient=explicit,finite_difference_gradient=fd,gradient_max_error=derivative_error,first_gradient_changes_with_downstream=True,point_parent_terms_two_step_max=maximum_terms,controlled_packet_bytes=len(packet),codebook_array_bytes=codec.words.nbytes,six_operator_maps_payload_bytes=sum(4*(11172//size)*8 for lo,hi,size,stride in FIELDS),supplied_operator_registry_not_discovered=True,source_condition_learner_or_boundary_parser_implemented=False,natural_training=False,wholeLM_quality_cost_ownership_verified=False,kernel_sha256=sha(H/'kernel.py'))
    (H/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
if __name__=='__main__':main()
