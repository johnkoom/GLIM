"""Fixed legal-output, quotient and complete gradient checks; no model fitting."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,math
from pathlib import Path
import numpy as np
from learner import Objective
from memory import FieldMemory
from routes import FieldCodec,LegalRoutes

HERE=Path(__file__).resolve().parent;M=1112065
SCALARS=(ord('가'),ord('각'),ord('갂'),ord('갃'),ord('나'),ord('낙'))
SPACE=32;EOS=0x110000
SEQUENCE=(SCALARS[0],SCALARS[4],SCALARS[1],SPACE,SCALARS[5],SCALARS[2],SCALARS[0],SCALARS[3],SPACE,SCALARS[4],SCALARS[1],SCALARS[5],SCALARS[0],SPACE,SCALARS[2],SCALARS[3],EOS)

def independent_features(history,atom,write):
    atoms=list(history[-2:][::-1]);atoms += [None]*(2-len(atoms))
    if write:atoms.insert(0,atom)
    x=[1.0]
    for value in atoms:
        kind=0 if value is None else 1 if type(value)==int else 3 if value==('EOS',) else 2 if value==('U',32) else 4
        x.extend(float(v) for v in (format(value,'058b')[::-1] if kind==1 else '0'*58))
        x.extend(float(i==kind) for i in range(5))
    return x

def logistic(weights,x):
    z=math.fsum(float(w)*v for w,v in zip(weights,x))
    return 1/(1+math.exp(-z))

def main():
    codec=FieldCodec(json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8')))
    tables=[{} for _ in range(28)]
    tables[codec.source(SCALARS[0])]={SCALARS[0]:3,SCALARS[1]:1,SCALARS[2]:2}
    tables[codec.source(SCALARS[1])]={SCALARS[1]:5,SCALARS[3]:1}
    legal=LegalRoutes(codec,tables)
    prior=(1/M,11172/M,588/M,28/M)
    totals=np.zeros(29);smallest=1.0
    for y in range(0xAC00,0xD7A4):
        values=legal.evaluate(y,prior);totals+=values;smallest=min(smallest,min(values))
    mass_error=float(np.max(np.abs(totals-prior[1])))
    assert mass_error<1e-11 and smallest>0
    for y in (SPACE,EOS): assert legal.evaluate(y,prior)==[prior[0]]*29
    records=[]
    for y in SEQUENCE:
        atom=codec.codes[y-0xAC00] if 0xAC00<=y<=0xD7A3 else ('EOS',) if y==EOS else ('U',y)
        records.append((atom,codec.source(y),prior[0],legal.evaluate(y,prior)))
    model=Objective();model.theta[:]=[.002*math.sin(i+1) for i in range(317)]
    analytic=model.loss_gradient([records]);errors=[];h=1e-5
    for i in range(317):
        initial=model.theta[i]
        try:
            model.theta[i]=initial+h;plus=model.loss_gradient([records])['loss_bits_plus_penalty']
            model.theta[i]=initial-h;minus=model.loss_gradient([records])['loss_bits_plus_penalty']
        finally:model.theta[i]=initial
        errors.append(abs((plus-minus)/(2*h)-analytic['gradient'][i]))
    assert max(errors)<1e-6
    grouped=FieldMemory();glyph_b={None:1.0};history=();scalar_loss=0.0;quotient_error=0.0
    for (atom,jong,p,values),y in zip(records,SEQUENCE):
        rho=logistic(model.theta[:127],independent_features(history,atom,False))
        eta=logistic(model.theta[127:],independent_features(history,atom,True))
        emissions={source:rho*p+(1-rho)*values[0 if source is None else codec.source(source)+1] for source in glyph_b}
        q=math.fsum(glyph_b[source]*emissions[source] for source in glyph_b)
        posterior={source:weight*emissions[source]/q for source,weight in glyph_b.items()}
        if jong is not None:
            glyph_b={source:(1-eta)*v for source,v in posterior.items()}
            glyph_b[y]=glyph_b.get(y,0.0)+eta
        else:glyph_b=posterior
        actual,_=grouped.observe(p,values,[0.0]*29,rho,0.0,eta,0.0,jong)
        collapsed=[0.0]*29
        for source,v in glyph_b.items():collapsed[0 if source is None else codec.source(source)+1]+=v
        quotient_error=max(quotient_error,abs(actual-q),max(abs(a-b) for a,b in zip(grouped.b,collapsed)))
        scalar_loss-=math.log2(q);history=(history+(atom,))[-2:]
    objective_error=abs(scalar_loss+.5*model.ridge*float(model.theta@model.theta)-analytic['loss_bits_plus_penalty'])
    assert quotient_error<1e-12 and objective_error<1e-10
    assert codec.source(SCALARS[0])==codec.source(SCALARS[4]) and codec.source(SCALARS[1])==codec.source(SCALARS[5])
    (HERE/'RESULT.json').write_text(json.dumps({'verdict':'PASS_FIELD_MEMORY_COMPONENT_FIXED_SCOPE',
        'han_output_mass_error':mass_error,'minimum_legal_han_probability':smallest,
        'gradient_coordinates_checked':317,'max_gradient_error':max(errors),
        'quotient_error':quotient_error,'independent_scalar_objective_error':objective_error,
        'observations':17,'same_jong_distinct_glyph_pairs':2,'fit_runs':0,
        'natural_quality':False,'structural_gain':False,'speed_advantage':False},indent=2),encoding='utf-8')

if __name__=='__main__':main()
