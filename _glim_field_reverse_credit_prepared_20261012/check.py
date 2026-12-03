"""Fixed-fixture reverse/forward/finite-difference and long credit checks."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import json,math,time
from pathlib import Path
import numpy as np
from learner import Objective
from reverse_credit import ReverseObjective
from routes import FieldCodec,LegalRoutes

HERE=Path(__file__).resolve().parent

def main():
    codec=FieldCodec(json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8')))
    chars=[ord(ch) for ch in '가각나낙갂갃']
    tables=[{} for _ in range(28)]
    tables[codec.source(chars[0])]={chars[0]:3,chars[1]:2,chars[2]:1}
    tables[codec.source(chars[1])]={chars[3]:4,chars[4]:2}
    legal=LegalRoutes(codec,tables);M=1112065;prior=(1/M,11172/M,588/M,28/M)
    def make(seq):
        result=[]
        for y in seq:
            jong=codec.source(y)
            atom=codec.codes[y-0xAC00] if jong is not None else ('EOS',) if y==0x110000 else ('U',y)
            result.append((atom,jong,prior[0],legal.evaluate(y,prior)))
        return result
    episodes=[make([chars[0],chars[1],32,chars[2],chars[3],0x110000]),
              make([chars[4],32,chars[0],chars[5],chars[1],0x110000])]
    loss_errors=[];gradient_errors=[];modes=[]
    for learn_write,eta in ((True,.5),(False,0.),(False,.5),(False,1.)):
        for scale in (0.,.08):
            old=Objective(learn_write=learn_write,fixed_eta=eta)
            new=ReverseObjective(learn_write=learn_write,fixed_eta=eta)
            theta=np.asarray([scale*math.sin(i+1) for i in range(317)])
            old.theta=theta.copy();new.theta=theta.copy()
            a=old.loss_gradient(episodes);b=new.loss_gradient(episodes)
            loss_errors.append(abs(a['loss_bits_plus_penalty']-b['loss_bits_plus_penalty']))
            gradient_errors.append(float(np.max(np.abs(a['gradient']-b['gradient']))))
            modes.append({'learn_write':learn_write,'fixed_eta':eta,'scale':scale})
    new=ReverseObjective();new.theta[:]=[.08*math.sin(i+1) for i in range(317)]
    base=new.loss_gradient(episodes);central=[];h=1e-5
    for i in range(317):
        old=new.theta[i]
        new.theta[i]=old+h;plus=new.loss_gradient(episodes)['loss_bits_plus_penalty']
        new.theta[i]=old-h;minus=new.loss_gradient(episodes)['loss_bits_plus_penalty']
        new.theta[i]=old
        central.append(abs((plus-minus)/(2*h)-base['gradient'][i]))
    gap=make([chars[0]]+[32]*40+[chars[1],0x110000])
    short=make([chars[0]]+[32]*40+[0x110000])
    witness=ReverseObjective(ridge=0.)
    bit=next(i for i in range(58) if (codec.codes[chars[0]-0xAC00]>>i)&1)
    coordinate=127+1+bit
    g_long=witness.loss_gradient([gap])['gradient'][coordinate]
    g_short=witness.loss_gradient([short])['gradient'][coordinate]
    assert abs(g_long)>1e-8 and abs(g_short)<1e-12
    long_episode=make(([chars[0],chars[1],32,chars[2]]*64)+[0x110000])
    reference=Objective();reference.theta=new.theta.copy()
    started=time.perf_counter();a=reference.loss_gradient([long_episode]);forward_seconds=time.perf_counter()-started
    started=time.perf_counter();b=new.loss_gradient([long_episode]);reverse_seconds=time.perf_counter()-started
    long_loss_error=abs(a['loss_bits_plus_penalty']-b['loss_bits_plus_penalty'])
    long_gradient_error=float(np.max(np.abs(a['gradient']-b['gradient'])))
    assert max(loss_errors)<1e-10 and max(gradient_errors)<1e-8
    assert max(central)<1e-6 and long_loss_error<1e-9 and long_gradient_error<1e-7
    (HERE/'RESULT.json').write_text(json.dumps({'verdict':'PASS_REVERSE_FULL_DOCUMENT_FIXED_SCOPE',
        'modes':modes,'max_forward_reverse_loss_difference':max(loss_errors),
        'max_forward_reverse_gradient_difference':max(gradient_errors),
        'central_coordinates':317,'max_central_difference':max(central),
        'credit_gap_nonhan_observations':40,'early_write_coordinate':coordinate,
        'early_write_gradient_with_late_target':float(g_long),'early_write_gradient_without_late_target':float(g_short),
        'long_document_events':len(long_episode),'long_loss_difference':long_loss_error,
        'long_gradient_difference':long_gradient_error,'single_fixture_forward_seconds':forward_seconds,
        'single_fixture_reverse_seconds':reverse_seconds,'timing_repeats':1,
        'fit_runs':0,'natural_data_reads':0,'natural_quality':False,'natural_speed_advantage':False,
        'structural_advantage':False},indent=2),encoding='utf-8')

if __name__=='__main__':main()
