"""Fixed-scope active-bit conditions, full credit and preparation cost checks."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import json,math,time
from pathlib import Path
import numpy as np
from learner import Objective,feature_pair
from routes import FieldCodec,LegalRoutes
from compiled_credit import CompiledObjective,compile_episodes

HERE=Path(__file__).resolve().parent

def main():
    codec=FieldCodec(json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8')))
    chars=[ord(ch) for ch in '가각나낙갂갃'];tables=[{} for _ in range(28)]
    tables[codec.source(chars[0])]={chars[0]:3,chars[1]:2,chars[2]:1}
    tables[codec.source(chars[1])]={chars[3]:4,chars[4]:2}
    legal=LegalRoutes(codec,tables);M=1112065;prior=(1/M,11172/M,588/M,28/M)
    def make(seq):
        return [(codec.codes[y-0xAC00] if codec.source(y) is not None else ('EOS',) if y==0x110000 else ('U',y),
                 codec.source(y),prior[0],legal.evaluate(y,prior)) for y in seq]
    episodes=[make([chars[0],chars[1],32,chars[2],chars[3],0x110000]),
              make([chars[4],32,chars[0],chars[5],chars[1],0x110000])]
    compiled=compile_episodes(episodes);condition_errors=[]
    for records,doc in zip(episodes,compiled):
        n=len(records);history=()
        for t,(atom,_,_,_) in enumerate(records):
            xr,xw=feature_pair(history,atom)
            read=np.zeros(127);write=np.zeros(190)
            read[doc['condition_columns'][doc['condition_rows']==t]]=1
            write[doc['condition_columns'][doc['condition_rows']==n+t]-127]=1
            condition_errors.extend((float(np.max(np.abs(read-xr))),float(np.max(np.abs(write-xw)))))
            history=(history+(atom,))[-2:]
    loss_errors=[];gradient_errors=[];step_errors=[]
    for learn_write,eta in ((True,.5),(False,0.),(False,.5),(False,1.)):
        for scale in (0.,.08):
            old=Objective(learn_write=learn_write,fixed_eta=eta)
            new=CompiledObjective(compiled,learn_write=learn_write,fixed_eta=eta)
            theta=np.asarray([scale*math.sin(i+1) for i in range(317)])
            old.theta=theta.copy();new.theta=theta.copy()
            a=old.loss_gradient(episodes);b=new.loss_gradient()
            loss_errors.append(abs(a['loss_bits_plus_penalty']-b['loss_bits_plus_penalty']))
            gradient_errors.append(float(np.max(np.abs(a['gradient']-b['gradient']))))
            ga=a['gradient'].copy();gb=b['gradient'].copy()
            if not learn_write:ga[127:]=0;gb[127:]=0
            step_errors.append(float(np.max(np.abs((theta-ga/max(1.,np.linalg.norm(ga)))-(theta-gb/max(1.,np.linalg.norm(gb)))))))
    new=CompiledObjective(compiled);new.theta[:]=[.08*math.sin(i+1) for i in range(317)]
    analytic=new.loss_gradient();central=[];h=1e-5
    for i in range(317):
        old=new.theta[i]
        new.theta[i]=old+h;plus=new.loss_gradient()['loss_bits_plus_penalty']
        new.theta[i]=old-h;minus=new.loss_gradient()['loss_bits_plus_penalty']
        new.theta[i]=old
        central.append(abs((plus-minus)/(2*h)-analytic['gradient'][i]))
    gap=make([chars[0]]+[32]*40+[chars[1],0x110000]);short=make([chars[0]]+[32]*40+[0x110000])
    coordinate=128+next(i for i in range(58) if (codec.codes[chars[0]-0xAC00]>>i)&1)
    g_long=CompiledObjective(compile_episodes([gap]),ridge=0.).loss_gradient()['gradient'][coordinate]
    g_short=CompiledObjective(compile_episodes([short]),ridge=0.).loss_gradient()['gradient'][coordinate]
    assert abs(g_long)>1e-8 and abs(g_short)<1e-12
    long_episode=make(([chars[0],chars[1],32,chars[2]]*64)+[0x110000])
    reference=Objective();reference.theta=new.theta.copy()
    repeats=12;started=time.perf_counter()
    for _ in range(repeats):a=reference.loss_gradient([long_episode])
    forward_seconds=time.perf_counter()-started
    started=time.perf_counter();long_compiled=compile_episodes([long_episode]);compile_seconds=time.perf_counter()-started
    accelerated=CompiledObjective(long_compiled);accelerated.theta=new.theta.copy()
    started=time.perf_counter()
    for _ in range(repeats):b=accelerated.loss_gradient()
    compiled_seconds=time.perf_counter()-started
    long_gradient_error=float(np.max(np.abs(a['gradient']-b['gradient'])))
    long_loss_error=abs(a['loss_bits_plus_penalty']-b['loss_bits_plus_penalty'])
    array_bytes=sum(v.nbytes for doc in long_compiled for v in doc.values() if isinstance(v,np.ndarray))
    assert max(condition_errors)==0 and max(loss_errors)<1e-10 and max(gradient_errors)<1e-8
    assert max(step_errors)<1e-10 and max(central)<1e-6
    assert long_loss_error<1e-9 and long_gradient_error<1e-7
    (HERE/'RESULT.json').write_text(json.dumps({'verdict':'PASS_COMPILED_FULL_CREDIT_FIXED_SCOPE',
        'condition_max_difference':max(condition_errors),'max_loss_difference':max(loss_errors),
        'max_gradient_difference':max(gradient_errors),'first_proposed_step_max_difference':max(step_errors),
        'central_coordinates':317,'max_central_difference':max(central),'credit_gap':40,
        'early_write_gradient_with_late_target':float(g_long),'early_write_gradient_without_late_target':float(g_short),
        'benchmark_events':257,'benchmark_gradient_evaluations_per_method':repeats,
        'forward_seconds':forward_seconds,'compilation_seconds':compile_seconds,'compiled_gradients_seconds':compiled_seconds,
        'compiled_total_seconds':compile_seconds+compiled_seconds,'compiled_array_bytes':array_bytes,
        'benchmark_gradient_difference':long_gradient_error,'benchmark_loss_difference':long_loss_error,
        'parameter_vectors_used_in_benchmark':1,'optimizer_fits':0,'natural_reads':0,
        'natural_speed_advantage':False,'structural_advantage':False},indent=2),encoding='utf-8')

if __name__=='__main__':main()
