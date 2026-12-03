"""Nine fixed arms; correctness, development loss, and bounded CPU timings."""
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import model as m

HERE,ROOT,PARENT=m.HERE,m.ROOT,m.PARENT
read=m.read


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(name,value):
    with (HERE/name).open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,separators=(',',':'))


def hashes():
    locked=read(HERE/'LOCK.json')
    assert all(sha(p)==h for p,h in locked['protected'].items())
    assert all(sha(HERE/n)==h for n,h in locked['code'].items())


def numeric_error(a,b):
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((numeric_error(x,y) for x,y in zip(a,b)),default=0.)
    return abs(a-b)


def check_snapshot(snapshot,parent,rep,kind):
    source='SHUFFLE' if rep=='SHUFFLE' else 'TRUE'
    s=json.loads(json.dumps(snapshot))
    for key,oldkey in (('global_counts','global'),('one','one'),('two','two'),('hh','hh')):
        assert s[key]==parent[oldkey],key
    assert s['groups']==parent['groups'][source]
    assert s['group_totals']==[[sum(r.values()) for r in rows] for rows in parent['groups'][source]]
    assert s['events']==parent['events']
    error=0.
    if kind=='OLD':
        error=max(numeric_error(s['odds'],parent['odds'][source]),
                  numeric_error(s['context_scores'],parent['context_scores'][source]))
        assert error<1e-8
    return error


def main():
    files=[ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',
           Path('C:/Users/kenlu/.codex/skills/glim-experiment/SKILL.md'),
           ROOT/'_glim_candidate_evidence_audit_20260921/NEXT_HYPOTHESIS.md']
    files += [PARENT/n for n in ('run.py','FIT.jsonl','TEST.jsonl','MODEL_LOCK.json','WARM_STATE.json',
             'FINAL_STATE.json','PREDICTIONS.json','DOCUMENT_CHOICES.json','RESULT.json')]
    dump('LOCK.json',dict(protected={str(p):sha(p) for p in files},
        code={n:sha(HERE/n) for n in ('CONTRACT.md','model.py','run.py','audit.py','watch.py')}))
    t=time.perf_counter()
    lock=read(PARENT/'MODEL_LOCK.json');raw,nwarm,starts=m.inputs(lock)
    parents={s:read(PARENT/f'{s}_STATE.json') for s in ('WARM','FINAL')}
    original_predictions=read(PARENT/'PREDICTIONS.json');original_choices=read(PARENT/'DOCUMENT_CHOICES.json')
    common_load=time.perf_counter()-t
    summaries={};outputs={};memories={};validation={}
    true_input_digest=None
    methods=[f'{rep}_{kind}' for rep in m.REPS for kind in m.KINDS]
    for rep in m.REPS:
        codec=m.Codec(lock,rep);data=codec.encode(raw)
        digest=hashlib.sha256(bytes(b for _,_,bs in data if bs is not None for b in bs)).hexdigest()
        if rep=='TRUE':true_input_digest=digest
        if rep=='TOKEN':assert digest==true_input_digest
        for kind in m.KINDS:
            method=f'{rep}_{kind}';learner=m.Learner(kind)
            warm_error=[]
            def on_warm(state):
                snapshot=state.snapshot()
                warm_error.append(check_snapshot(snapshot,parents['WARM'],rep,kind))
                dump(f'{method}_WARM.json',snapshot)
            out=m.train(learner,data,nwarm,starts,on_warm)
            final=learner.snapshot()
            state_error=check_snapshot(final,parents['FINAL'],rep,kind)
            dump(f'{method}_FINAL.json',final)
            dump(f'{method}_OUTPUT.json',out)
            if kind=='OLD':
                source='SHUFFLE' if rep=='SHUFFLE' else 'TRUE'
                pe=max(abs(v-r['probabilities']['CONTEXT_'+source]) for v,r in zip(out['probabilities'],original_predictions))
                assert pe<1e-12
                assert [r['choices'] for r in out['choices']]==[r['context_choices'][source] for r in original_choices]
            else:pe=0.
            validation[method]=dict(original_count_snapshots_equal=True,
                old_credit_score_error=max([state_error,*warm_error]),original_probability_error=pe)
            memories[method]=dict(model_bytes=m.deep(learner),codec_bytes=m.deep(codec),
                model_codec_bytes=m.deep((learner,codec)),raw_fixture_bytes=m.deep(raw),
                encoded_fixture_bytes=m.deep(data),combined_model_codec_and_fixtures_bytes=m.deep((learner,codec,raw,data)))
            outputs[method]=out
            summaries[method]={k:out[k] for k in ('raw_bpc','raw_bits','eos_bits','total_bits','all_event_bits_per_event')}
            del learner,final
            print('validation warmup',method,flush=True)
        del codec,data
    equivalence={}
    for rep in m.REPS:
        a,b=(outputs[f'{rep}_{kind}'] for kind in ('EXPLICIT','EVIDENCE'))
        error=numeric_error(a['probabilities'],b['probabilities']);assert error<1e-12
        assert a['choices']==b['choices']
        score_error=0.
        for stage in ('WARM','FINAL'):
            sa,sb=(read(HERE/f'{rep}_{k}_{stage}.json') for k in ('EXPLICIT','EVIDENCE'))
            assert sa['evidence']==sb['evidence']
            score_error=max(score_error,numeric_error(sa['context_scores'],sb['derived_scores']))
        assert score_error<1e-8
        equivalence[rep]=dict(max_probability_error=error,max_score_error=score_error,choices_equal=True,evidence_equal=True)
    for kind in m.KINDS:
        assert outputs['TRUE_'+kind]==outputs['TOKEN_'+kind]
    timing={method:[] for method in methods};rng=random.Random(20260922)
    for roundno in range(3):
        order=list(methods);rng.shuffle(order)
        for method in order:
            rep,kind=method.split('_')
            t0=time.perf_counter();codec=m.Codec(lock,rep);t1=time.perf_counter()
            data=codec.encode(raw);t2=time.perf_counter()
            learner=m.Learner(kind);out=m.train(learner,data,nwarm,starts);t3=time.perf_counter()
            assert out['choices']==outputs[method]['choices']
            assert out['probabilities']==outputs[method]['probabilities']
            timing[method].append(dict(round=roundno+1,codec=t1-t0,encode=t2-t1,train_predict=t3-t2,total=t3-t0))
            del learner,out,codec,data
        print('timing round',roundno+1,flush=True)
    medians={method:{k:statistics.median(v[k] for v in runs) for k in ('codec','encode','train_predict','total')} for method,runs in timing.items()}
    ranges={method:{k:[min(v[k] for v in runs),max(v[k] for v in runs)] for k in ('codec','encode','train_predict','total')} for method,runs in timing.items()}
    comparisons={}
    for rep in m.REPS:
        old,explicit,new=(f'{rep}_{k}' for k in m.KINDS)
        docs=outputs[old]['documents']
        wins=sum(outputs[new]['documents'][d]['raw_bits']+outputs[new]['documents'][d]['eos_bits']<docs[d]['raw_bits']+docs[d]['eos_bits']-1e-10 for d in docs)
        gain=summaries[old]['raw_bpc']-summaries[new]['raw_bpc']
        speed_exp=1-medians[new]['total']/medians[explicit]['total']
        speed_old=1-medians[new]['total']/medians[old]['total']
        memory_ratio=memories[new]['model_codec_bytes']/memories[old]['model_codec_bytes']
        quality=bool(gain>=.005 and summaries[new]['total_bits']<summaries[old]['total_bits'] and wins>=9)
        comparisons[rep]=dict(raw_bpc_gain=gain,total_bits_gain=summaries[old]['total_bits']-summaries[new]['total_bits'],
            document_wins=wins,documents=17,development_quality_signal=quality,
            time_reduction_vs_explicit=speed_exp,time_reduction_vs_old=speed_old,
            memory_ratio_vs_old=memory_ratio,cost_signal=speed_exp>=.1,
            practical_cost_signal=speed_exp>=.1 and speed_old>=.1 and memory_ratio<=1.1)
    result=dict(status='IMPLEMENTATION_PASS',development_quality_signal=comparisons['TRUE']['development_quality_signal'],
        comparisons=comparisons,losses=summaries,medians_seconds=medians,ranges_seconds=ranges,
        memory=memories,validation=validation,new_algorithm_equivalence=equivalence,
        true_token_equal=True,common_load_seconds=common_load,warm_events=nwarm,test_events=len(raw)-nwarm,
        total_hh=20022,raw_test_characters=16427,eos_test_events=146,
        note='Historical development replay. New credit conditioning, not prediction-preserving optimization of OLD. No fresh generalization/GLIM ownership/Transformer claim.')
    hashes();dump('TIMINGS.json',timing);dump('RESULT.json',result)
    print(json.dumps(dict(status=result['status'],comparisons=comparisons,losses=summaries,medians=medians),ensure_ascii=False))


if __name__=='__main__':main()
