import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json,math,hashlib
from pathlib import Path
import numpy as np
from moment_kernel import RelationMoments
HERE=Path(__file__).resolve().parent;R=HERE.parent

def main():
    lock=json.loads((HERE/'LOCK.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files']);spec=importlib.util.spec_from_file_location('canonical_encoder',R/'glim_encoder.py');enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc);words={x:int(enc.encode_syllable(x),2) for x in ('가','각','까','깍')};bit=next(i for i in range(37,58) if (words['가']>>i&1)!=(words['까']>>i&1));state=RelationMoments(2);chunks=[RelationMoments(2),RelationMoments(2)];rows=[]
    for source in words.values():
        for first,second in ((words['가'],words['각']),(words['까'],words['깍'])):
            match=((source>>bit)&1)==((first>>bit)&1);target=int(match)
            for repeat in range(16):
                g=.5 if target else -.5;state.write(source,first,g,.25);chunks[len(rows)%2].write(source,first,g,.25);rows.append((source,first,second,target,g,.25))
    assert len(rows)==128;joined=chunks[0].compose(chunks[1])
    for name,p in state.planes.items():
        for part,array in p.items():assert np.array_equal(array,joined.planes[name][part])
    assert np.all(state.planes['G']['total']==0) and np.all(state.planes['G']['source']==0) and np.all(state.planes['G']['output']==0)
    maxerr=0.;checked=0
    for u in range(58):
        for v in state.output_bits:
            actual=state.statistics(u,v)
            for leaf in range(2):
                for band in range(2):
                    use=[r for r in rows if (((r[0]>>u)^(r[1]>>v))&1)==leaf and int(bool(r[0]&((1<<23)-1)))==band];expected=dict(G=math.fsum(r[4] for r in use),H=math.fsum(r[5] for r in use),N=len(use))
                    for name,value in expected.items():err=abs(float(actual[name][leaf,band])-value);maxerr=max(maxerr,err);assert err<1e-12
            checked+=1
    fitted=state.fit(bit,bit);gain=[];maxmass=0.
    for source,first,second,t,g,h in rows:
        q1,q2=state.read_pair(.08,.12,source,first,second,bit,bit,fitted['w']);maxmass=max(maxmass,abs(q1+q2-.2));assert maxmass<1e-15 and q1>0 and q2>0;before=[.08,.12,.3,.5];after=[q1,q2,.3,.5];assert after[2:]==before[2:] and abs(math.fsum(after)-1)<1e-12
        p1,p2=state.read_pair(.5,.5,source,first,second,bit,bit,fitted['w']);gain.append(math.log2((p1 if t else p2)/.5))
    assert math.fsum(gain)>0 and np.all(np.abs(fitted['w'])<=1)
    rejected=0
    for call in (lambda:state.statistics(bit,0),lambda:state.read_pair(.08,.12,words['가'],words['가'],words['까'],bit,bit,fitted['w']),lambda:state.compose(RelationMoments(0))):
        try:call()
        except ValueError:rejected+=1
    assert rejected==3;out=dict(status='RELATION_MOMENT_ALGEBRA_KERNEL_PASS',real_canonical_words=words,bit=bit,controlled_rows=len(rows),all_allowed_coordinate_pairs=checked,all_stats_max_error=maxerr,exact_fixture_Compose=True,source_and_output_marginal_gradients_zero=True,joint_gradient_nonzero=bool(np.any(fitted['G']!=0)),controlled_repeat_gain_bits=math.fsum(gain),pairmass_max_error=maxmass,nonHan_EOS_tail_preserved=True,invalid_field_frame_compose_rejected=3,stored_state_payload_bytes=state.payload_bytes(),natural_training_run=False,wholeLM_or_ownership_verified=False,kernel_sha256=sha(HERE/'moment_kernel.py'));(HERE/'ALGEBRA.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))

if __name__=='__main__':main()
