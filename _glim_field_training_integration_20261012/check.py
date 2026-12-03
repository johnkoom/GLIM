"""One bounded, fixed-fixture integration diagnostic. No natural corpus."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import json, math
from pathlib import Path
import numpy as np
from routes import FieldCodec, LegalRoutes
from training import KINDS, make_objective, evaluate_gradient, score, fit, freeze, reload

HERE=Path(__file__).resolve().parent

def independent_fixed(records, sources, theta):
    history=[];loss=0.
    for (atom,jong,p,routes),source in zip(records,sources):
        past=list(reversed(history[-2:]));past += [None]*(2-len(past))
        features=[1.]
        for value in past:
            category=0 if value is None else 1 if type(value)==int else 3 if value==('EOS',) else 2 if value==('U',32) else 4
            features += [float(v) for v in (format(value,'058b')[::-1] if category==1 else '0'*58)]
            features += [float(i==category) for i in range(5)]
        z=math.fsum(float(w)*x for w,x in zip(theta[:127],features))
        rho=1/(1+math.exp(-z))
        loss-=math.log2(rho*p+(1-rho)*routes[source])
        history.append(atom)
    return loss

def main():
    codec=FieldCodec(json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8')))
    chars=[ord(v) for v in '가각나낙갂갃']
    counts=[{} for _ in range(28)]
    counts[codec.source(chars[0])]={chars[0]:3,chars[1]:2}
    counts[codec.source(chars[1])]={chars[2]:1,chars[3]:4}
    legal=LegalRoutes(codec,counts);M=1112065
    prior=(1/M,11172/M,588/M,28/M)
    sequences=[chars[:2]+[32]+chars[2:]+[0x110000],
               [chars[3],chars[0],32,chars[1],chars[4],chars[2],0x110000]]
    prepared=[]
    for doc,seq in enumerate(sequences):
        records=[];current=[];last=[];previous=None;recent=None
        for y in seq:
            j=codec.source(y)
            atom=codec.codes[y-0xAC00] if j is not None else ('EOS',) if y==0x110000 else ('U',y)
            current.append(0 if previous is None else previous+1)
            last.append(0 if recent is None else recent+1)
            records.append((atom,j,prior[0],legal.evaluate(y,prior)))
            previous=j
            if j is not None:recent=j
        prepared.append({'doc':doc,'records':records,'current_word_sources':current,'last_han_sources':last})
    score_errors=[];independent_errors=[];gradient_errors=[];reload_errors=[];fits={}
    for kind in KINDS:
        model=make_objective(kind)
        active=317 if kind=='LEARNED_WRITE' else 127
        model.theta[:active]=[.002*math.sin(i+1) for i in range(active)]
        analytical=evaluate_gradient(model,prepared,kind)
        actual=score(model,prepared,kind)
        penalty=.5*model.ridge*float(model.theta@model.theta)
        score_errors.append(abs(actual['raw_bits']+penalty-analytical['loss_bits_plus_penalty']))
        if kind in KINDS[2:]:
            key={'CURRENT_WORD':'current_word_sources','LAST_HAN':'last_han_sources'}.get(kind)
            independent=sum(independent_fixed(d['records'],d[key] if key else [0]*len(d['records']),model.theta) for d in prepared)
            independent_errors.append(abs(independent-actual['raw_bits']))
            for i in range(127):
                old=model.theta[i];h=1e-5
                model.theta[i]=old+h;plus=evaluate_gradient(model,prepared,kind)['loss_bits_plus_penalty']
                model.theta[i]=old-h;minus=evaluate_gradient(model,prepared,kind)['loss_bits_plus_penalty']
                model.theta[i]=old
                gradient_errors.append(abs((plus-minus)/(2*h)-analytical['gradient'][i]))
        path=HERE/(kind+'.json')
        digest=freeze(path,model,kind,{'fixture':'FIXED_TWO_DOCUMENTS','natural':False})
        restored,provenance=reload(path,digest,kind)
        assert provenance['natural'] is False and np.array_equal(model.theta,restored.theta)
        reload_errors.append(abs(score(restored,prepared,kind)['raw_bits']-actual['raw_bits']))
        try:freeze(path,model,kind,{})
        except FileExistsError:pass
        else:raise AssertionError('OVERWRITE_ALLOWED')
        try:reload(path,'0'*64,kind)
        except ValueError:pass
        else:raise AssertionError('BAD_HASH_ALLOWED')
        fitted,trace=fit(prepared,kind,steps=1,backtracks=4)
        assert len(trace['trace'])<=2 and trace['gradient_evaluations']<=5
        assert trace['trace'][-1]<=trace['trace'][0]
        assert np.all(fitted.theta[active:]==0)
        fits[kind]=trace
        if kind=='NO_MEMORY':
            assert abs(actual['raw_bits']-sum(r['parent_bits'] for r in actual['documents']))<1e-10
    # Incomplete documents must fail instead of silently omitting EOS.
    malformed=[dict(prepared[0],records=prepared[0]['records'][:-1])]
    try:score(make_objective('LEARNED_WRITE'),malformed,'LEARNED_WRITE')
    except ValueError:pass
    else:raise AssertionError('MISSING_EOS_ALLOWED')
    assert max(score_errors)<1e-10 and max(independent_errors)<1e-10
    assert max(gradient_errors)<1e-6 and max(reload_errors)==0
    result={'verdict':'PASS_TRAINING_INTEGRATION_FIXED_SCOPE',
            'score_objective_max_difference':max(score_errors),
            'independent_fixed_score_max_difference':max(independent_errors),
            'fixed_gradient_coordinates_checked':len(gradient_errors),
            'fixed_gradient_max_error':max(gradient_errors),
            'reload_score_max_difference':max(reload_errors),
            'bounded_fixture_fits':fits,'documents':2,'observations':sum(len(d['records']) for d in prepared),
            'natural_data_reads':0,'natural_fits':0,'natural_quality':False,
            'structural_advantage':False,'speed_advantage':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
