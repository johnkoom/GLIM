"""Fair-control fixed-fixture accuracy and preparation-inclusive cost check."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import json,math,time
from pathlib import Path
import numpy as np
from routes import FieldCodec,LegalRoutes
from fixed_read import FixedSourceObjective
from jamo_reference import JamoObjective
from jamo_fast import FastJamoObjective,prepare_jamo
from fixed_fast import FastFixedSourceObjective
from compiled_credit import compile_episodes
from structure_controls import jamo_records

HERE=Path(__file__).resolve().parent

def main():
    codec=FieldCodec(json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8')))
    chars=[ord(c) for c in '가각나낙갂갃'];tables=[{} for _ in range(28)]
    tables[codec.source(chars[0])]={chars[0]:3,chars[1]:2,chars[2]:1}
    tables[codec.source(chars[1])]={chars[3]:4,chars[4]:2}
    legal=LegalRoutes(codec,tables);M=1112065;prior=(1/M,11172/M,588/M,28/M)
    def make(seq,doc):
        records=[];current=[];last=[];previous=recent=None
        for y in seq:
            j=codec.source(y)
            atom=codec.codes[y-0xAC00] if j is not None else ('EOS',) if y==0x110000 else ('U',y)
            current.append(0 if previous is None else previous+1);last.append(0 if recent is None else recent+1)
            records.append((atom,j,prior[0],legal.evaluate(y,prior)))
            previous=j
            if j is not None:recent=j
        return {'doc':doc,'records':records,'current_word_sources':current,'last_han_sources':last}
    prepared=[make([chars[0],65,chars[1],32,chars[2],chars[3],0x1F600,0x110000],0),
              make([chars[4],32,chars[0],chars[5],9,chars[1],65,0x110000],1)]
    episodes=[d['records'] for d in prepared];native=compile_episodes(episodes)
    jamo=jamo_records(prepared,codec);jamo_compiled=prepare_jamo(jamo)
    jamo_errors=[];jamo_loss_errors=[];step_errors=[];fixed_errors=[];fixed_loss_errors=[]
    for scale in (0.,.08):
        old=JamoObjective();new=FastJamoObjective(jamo_compiled)
        theta=np.asarray([scale*math.sin(i+1) for i in range(367)])
        old.theta=theta.copy();new.theta=theta.copy()
        a=old.evaluate(jamo);b=new.loss_gradient()
        jamo_loss_errors.append(abs(a['loss_bits_plus_penalty']-b['loss_bits_plus_penalty']))
        jamo_errors.append(float(np.max(np.abs(a['gradient']-b['gradient']))))
        step_errors.append(float(np.max(np.abs(a['gradient']/max(1.,np.linalg.norm(a['gradient']))-b['gradient']/max(1.,np.linalg.norm(b['gradient']))))))
        for kind in ('current_word_sources','last_han_sources','NO_MEMORY'):
            sources=[[0]*len(d['records']) if kind=='NO_MEMORY' else d[kind] for d in prepared]
            reference=FixedSourceObjective();fast=FastFixedSourceObjective(native,sources)
            theta=np.asarray([scale*math.sin(i+1) for i in range(317)])
            reference.theta=theta.copy();fast.theta=theta.copy()
            a=reference.loss_gradient_fixed(episodes,sources);b=fast.loss_gradient()
            fixed_loss_errors.append(abs(a['loss_bits_plus_penalty']-b['loss_bits_plus_penalty']))
            fixed_errors.append(float(np.max(np.abs(a['gradient']-b['gradient']))))
            ga=a['gradient'][:127];gb=b['gradient'][:127]
            step_errors.append(float(np.max(np.abs(ga/max(1.,np.linalg.norm(ga))-gb/max(1.,np.linalg.norm(gb))))))
    fast=FastJamoObjective(jamo_compiled);fast.theta[:]=[.08*math.sin(i+1) for i in range(367)]
    analytic=fast.loss_gradient();central=[];h=1e-5
    for i in range(367):
        old=fast.theta[i]
        fast.theta[i]=old+h;plus=fast.loss_gradient()['loss_bits_plus_penalty']
        fast.theta[i]=old-h;minus=fast.loss_gradient()['loss_bits_plus_penalty']
        fast.theta[i]=old
        central.append(abs((plus-minus)/(2*h)-analytic['gradient'][i]))
    benchmark=[make(([chars[0],chars[1],32,chars[2]]*64)+[0x110000],100)]
    benchmark_jamo=jamo_records(benchmark,codec);episodes=[benchmark[0]['records']];sources=[benchmark[0]['last_han_sources']]
    repeats=12;reference=JamoObjective();reference.theta=fast.theta.copy()
    start=time.perf_counter()
    for _ in range(repeats):a=reference.evaluate(benchmark_jamo)
    jamo_old_seconds=time.perf_counter()-start
    start=time.perf_counter();prepared_jamo=prepare_jamo(benchmark_jamo);jamo_prepare_seconds=time.perf_counter()-start
    accelerated=FastJamoObjective(prepared_jamo);accelerated.theta=fast.theta.copy()
    start=time.perf_counter()
    for _ in range(repeats):b=accelerated.loss_gradient()
    jamo_new_seconds=time.perf_counter()-start
    long_jamo_error=float(np.max(np.abs(a['gradient']-b['gradient'])))
    reference=FixedSourceObjective();reference.theta[:127]=[.08*math.sin(i+1) for i in range(127)]
    start=time.perf_counter()
    for _ in range(repeats):a=reference.loss_gradient_fixed(episodes,sources)
    fixed_old_seconds=time.perf_counter()-start
    start=time.perf_counter();native=compile_episodes(episodes);accelerated=FastFixedSourceObjective(native,sources);fixed_prepare_seconds=time.perf_counter()-start
    accelerated.theta=reference.theta.copy();start=time.perf_counter()
    for _ in range(repeats):b=accelerated.loss_gradient()
    fixed_new_seconds=time.perf_counter()-start
    long_fixed_error=float(np.max(np.abs(a['gradient']-b['gradient'])))
    assert max(jamo_loss_errors+fixed_loss_errors)<1e-10
    assert max(jamo_errors+fixed_errors)<1e-8 and max(step_errors)<1e-10 and max(central)<1e-6
    assert long_jamo_error<1e-7 and long_fixed_error<1e-7
    payload=lambda docs:sum(v.nbytes for d in docs for v in d.values() if isinstance(v,np.ndarray))
    result={'verdict':'PASS_FAIR_CONTROL_EXECUTION_FIXED_SCOPE','small_documents':2,'small_events':16,
            'max_jamo_loss_difference':max(jamo_loss_errors),'max_jamo_gradient_difference':max(jamo_errors),
            'max_fixed_loss_difference':max(fixed_loss_errors),'max_fixed_gradient_difference':max(fixed_errors),
            'max_first_proposed_step_difference':max(step_errors),'jamo_central_coordinates':367,
            'max_jamo_central_difference':max(central),'benchmark_events':257,'gradient_evaluations_per_method':repeats,
            'jamo_original_seconds':jamo_old_seconds,'jamo_prepare_seconds':jamo_prepare_seconds,
            'jamo_fast_seconds':jamo_new_seconds,'jamo_fast_total_seconds':jamo_prepare_seconds+jamo_new_seconds,
            'fixed_original_seconds':fixed_old_seconds,'fixed_prepare_seconds':fixed_prepare_seconds,
            'fixed_fast_seconds':fixed_new_seconds,'fixed_fast_total_seconds':fixed_prepare_seconds+fixed_new_seconds,
            'jamo_long_gradient_difference':long_jamo_error,'fixed_long_gradient_difference':long_fixed_error,
            'jamo_array_bytes':payload(prepared_jamo),'native_shared_array_bytes':payload(native),
            'fixed_additional_array_bytes':payload(accelerated.documents),'fits':0,'natural_reads':0,
            'natural_speed_advantage':False,'native_jamo_speed_victory':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
