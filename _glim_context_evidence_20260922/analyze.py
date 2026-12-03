"""Post-result reading only: diagnostic attribution and explicit validation scope."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as x


def main():
    x.hashes()
    result=x.read(x.HERE/'RESULT.json')
    # The raw run stored 0 as a placeholder on inapplicable OLD-equivalence fields.
    # Preserve that raw file and make the public review copy say not-applicable.
    for method,validation in result['validation'].items():
        checked=method.endswith('_OLD')
        validation['original_credit_score_and_probability_compared']=checked
        if not checked:
            validation['old_credit_score_error']=None
            validation['original_probability_error']=None
    result['reporting_correction']=dict(raw_result_sha256=x.sha(x.HERE/'RESULT.json'),
        note='Null means OLD probability/credit equivalence was not applicable to the new learner. Original raw zero placeholders are not equality claims. Losses, measurements, state-counter checks, and EXPLICIT/EVIDENCE checks unchanged.')
    x.dump('RESULT_REVIEWED.json',result)
    lock=x.read(x.PARENT/'MODEL_LOCK.json')
    reference=x.read(x.PARENT/'PREDICTIONS.json')
    diagnosis={}
    for rep in ('TRUE','SHUFFLE'):
        old=x.read(x.HERE/f'{rep}_OLD_OUTPUT.json');new=x.read(x.HERE/f'{rep}_EVIDENCE_OUTPUT.json')
        before={r['doc']:r['choices'] for r in old['choices']}
        after={r['doc']:r['choices'] for r in new['choices']}
        codes={int(c):v for c,v in lock['true_codes' if rep=='TRUE' else 'shuffle_codes'].items()}
        gates=[dict(events=0,route_changed=0,loss_delta_bits=0.,changed_route_delta_bits=0.,unchanged_route_delta_bits=0.) for _ in range(4)]
        p_evaluations=0
        for row,a,b in zip(reference,old['probabilities'],new['probabilities']):
            h=row['h']
            if not all(0xac00<=c<=0xd7a3 for c in h):
                assert a==b
                continue
            g=2*((codes[h[0]]>>10)&1)+((codes[h[1]]>>15)&1)
            changed=before[row['doc']][g]!=after[row['doc']][g]
            delta=math.log2(a/b)
            v=gates[g];v['events']+=1;v['route_changed']+=changed;v['loss_delta_bits']+=delta
            v['changed_route_delta_bits' if changed else 'unchanged_route_delta_bits']+=delta
            p_evaluations+=after[row['doc']][g]>=0
        assert abs(sum(v['loss_delta_bits'] for v in gates)+result['comparisons'][rep]['total_bits_gain'])<1e-8
        finals={kind:x.read(x.HERE/f'{rep}_{kind}_FINAL.json') for kind in ('OLD','EXPLICIT','EVIDENCE')}
        new_scores=finals['EVIDENCE']['derived_scores']
        old_max=max(v for rows in finals['OLD']['context_scores'] for v in rows)
        new_max=max(v for rows in new_scores for v in rows)
        assert new_max<=4+1e-8
        diagnosis[rep]=dict(gates=gates,first_routes_old=old['choices'][0]['choices'],
            first_routes_new=new['choices'][0]['choices'],last_routes_old=old['choices'][-1]['choices'],
            last_routes_new=new['choices'][-1]['choices'],old_max_full_history_context_candidate_loss_vs_base=old_max,
            new_max_full_history_context_candidate_loss_vs_base=new_max,
            old_and_explicit_mixture_evaluations=20022*64,evidence_mixture_evaluations=p_evaluations,
            relation_q_evaluations_each=20022*64,
            note='Changed-route loss includes simultaneous weight changes; descriptive split, not causal isolation. The <=4-bit fixed-candidate lifetime mixture bound is not a guarantee for the switching selector or unseen documents.')
    x.hashes()
    x.dump('POST_RESULT_ANALYSIS.json',dict(status='COMPLETE',new_training=False,
        diagnostics=diagnosis,script_sha256=x.sha(__file__)))
    print(json.dumps(diagnosis,ensure_ascii=False))


if __name__=='__main__':main()
