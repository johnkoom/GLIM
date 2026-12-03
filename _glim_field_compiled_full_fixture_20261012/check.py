"""New full runner once, then compare preserved original fixture artifacts."""
import json,hashlib,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    reference=json.loads((HERE/'REFERENCE.json').read_text(encoding='utf-8'))
    old=HERE.parent/reference['directory']
    for name,h in reference['sha256'].items():
        if hashlib.sha256((old/name).read_bytes()).hexdigest()!=h:raise ValueError('REFERENCE_HASH_CHANGED')
    sys.argv=['run.py','--fixture']
    import run
    run.main()
    maximum_parameters=maximum_trace=maximum_score=0.;kinds=[]
    for name in ('NATIVE','CONSTANT_WRITE','CURRENT_WORD','LAST_HAN','SHUFFLE','JAMO'):
        a=json.loads((old/(name+'.json')).read_text());b=json.loads((HERE/(name+'.json')).read_text())
        if len(a['theta'])!=len(b['theta']):raise ValueError('MODEL_DIMENSION')
        maximum_parameters=max(maximum_parameters,max(abs(x-y) for x,y in zip(a['theta'],b['theta'])))
        a=json.loads((old/('FIT_'+name+'.json')).read_text());b=json.loads((HERE/('FIT_'+name+'.json')).read_text())
        if a['termination']!=b['termination'] or a['gradient_evaluations']!=b['gradient_evaluations'] or len(a['trace'])!=len(b['trace']):raise ValueError('OPTIMIZER_PATH_CHANGED')
        maximum_trace=max(maximum_trace,max(abs(x-y) for x,y in zip(a['trace'],b['trace'])))
        kinds.append(name)
    before=json.loads((old/'SCORES.json').read_text());after=json.loads((HERE/'SCORES.json').read_text())
    if set(before)!=set(after):raise ValueError('SCORE_KINDS')
    for name in before:
        a=before[name];b=after[name]
        if a['events']!=b['events']:raise ValueError('EVENTS')
        maximum_score=max(maximum_score,abs(a['raw_bits']-b['raw_bits']))
        if [d['doc'] for d in a['documents']]!=[d['doc'] for d in b['documents']]:raise ValueError('DOC_IDS')
        maximum_score=max(maximum_score,max(abs(x['raw_bits']-y['raw_bits']) for x,y in zip(a['documents'],b['documents'])))
    log=[json.loads(line) for line in (HERE/'ITERATIONS.jsonl').read_text().splitlines()]
    counts={name:sum(x['kind']==name and x['event']=='gradient_evaluated' for x in log) for name in kinds}
    accepted={name:sum(x['kind']==name and x['event']=='update_accepted' for x in log) for name in kinds}
    assert all(counts[n]==17 and accepted[n]==16 for n in kinds)
    assert maximum_parameters<1e-9 and maximum_trace<1e-9 and maximum_score<1e-8
    verification={'verdict':'PASS_COMPILED_FULL_RUNNER_AND_OPTIMIZER_EQUIVALENCE_FIXED_SCOPE',
                  'frozen_models_compared':6,'scored_controls_compared':8,
                  'maximum_frozen_parameter_difference':maximum_parameters,
                  'maximum_optimizer_trace_difference':maximum_trace,
                  'maximum_raw_score_difference':maximum_score,'logged_evaluations':counts,
                  'logged_accepted_updates':accepted,'natural_reads':0,
                  'natural_quality':False,'natural_speed_advantage':False,'automatic_retry':False}
    (HERE/'VERIFICATION.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')

if __name__=='__main__':main()
