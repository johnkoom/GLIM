"""Original counters plus a separate context-local explicit-loss learner."""
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as x


def choose(values):
    selected=-1;best=0.
    for j,v in enumerate(values):
        if v<best-1e-9:selected,best=j,v
    return selected


def main():
    x.hashes()
    spec=importlib.util.spec_from_file_location('original_learner',x.PARENT/'run.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    lock=x.read(x.PARENT/'MODEL_LOCK.json')
    codes={n:{int(c):v for c,v in lock['true_codes' if n=='TRUE' else 'shuffle_codes'].items()} for n in ('TRUE','SHUFFLE')}
    state=original.Learner(codes,lock['pairs'])
    # Original raw-event iterator and independently reconstructed document ordering.
    fit=[json.loads(s) for s in (x.PARENT/'FIT.jsonl').read_text(encoding='utf8').splitlines()]
    rank={d:i for i,d in enumerate(lock['warm_documents'])}
    warm=sorted((r for r in fit if r['document_id'] in rank),key=lambda r:rank[r['document_id']])
    test=[json.loads(s) for s in (x.PARENT/'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    ev={n:[[[0.]*4 for _ in range(64)] for _ in range(4)] for n in codes}
    scores={n:[[0.]*64 for _ in range(4)] for n in codes}
    outputs={n:x.read(x.HERE/f'{n}_EVIDENCE_OUTPUT.json') for n in codes}
    reference={n:x.read(x.HERE/f'{n}_EXPLICIT_OUTPUT.json') for n in codes}
    probability_error=score_error=credit_error=0.
    cases=0;idx=0;docidx=-1;old_doc=None
    selected={n:[-1]*4 for n in codes}
    for phase,records in (('WARM',warm),('FINAL',test)):
        for doc,h,y in original.events(records):
            if phase=='FINAL' and doc!=old_doc:
                docidx+=1;old_doc=doc
                for n in codes:
                    selected[n]=[choose(v) for v in scores[n]]
                    expected=outputs[n]['choices'][docidx]
                    assert (expected['doc'],expected['prior_events'],expected['choices'])==(doc,state.n0,selected[n])
            base,bank,updates=state.read(h,y)
            ps={n:base for n in codes}
            for n,us in updates.items():
                g=us[0][0]
                for j,(b,q) in enumerate(us):
                    e=ev[n][g][j][b]
                    if e<0:
                        z=math.exp(e);w=z/(1+z)
                    else:w=1/(1+math.exp(-e))
                    # Alternative positive decomposition of the same normalized mixture.
                    p=base+(q-base)*w
                    if j==selected[n][g]:ps[n]=p
                    scores[n][g][j]+=math.log2(base)-math.log2(p)
                    ev[n][g][j][b]+=math.log(q)-math.log(base)
                    cases+=1
            if phase=='FINAL':
                for n in codes:
                    probability_error=max(probability_error,abs(ps[n]-outputs[n]['probabilities'][idx]),
                                          abs(ps[n]-reference[n]['probabilities'][idx]))
                idx+=1
            state.observe(h,y,base,bank,updates)
        for n in codes:
            saved=x.read(x.HERE/f'{n}_EVIDENCE_{phase}.json')
            credit_error=max(credit_error,x.numeric_error(ev[n],saved['evidence']))
            score_error=max(score_error,x.numeric_error(scores[n],saved['derived_scores']))
            assert json.loads(json.dumps(state.cs[n]))==saved['groups']
            assert state.n0==saved['events']
    assert idx==16573 and docidx==16 and cases==20022*64*2
    assert probability_error<1e-12 and credit_error<1e-8 and score_error<1e-8
    x.hashes()
    out=dict(status='PASS',independent_candidate_updates=cases,full_probability_events_per_rep=idx,
        maximum_probability_error=probability_error,maximum_credit_error=credit_error,
        maximum_score_error=score_error,document_selections_equal=True,all_original_counters_equal=True,
        protected_files_unchanged=True)
    x.dump('INDEPENDENT_AUDIT.json',out);print(json.dumps(out))


if __name__=='__main__':main()
