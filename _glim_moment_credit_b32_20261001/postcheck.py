"""Saved rank/source accounting; no natural fit or score recomputation."""
import json,time
from pathlib import Path
import core
HERE=Path(__file__).resolve().parent


def uses_A(defs,fs):
    return any(defs[f][0].startswith(('A.','OR.','XOR.')) or defs[f][0] in ('LA','MIN','MAX') for f in fs)


def main():
    started=time.perf_counter(); r=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); m=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    assert core.old.sha(HERE/'MODEL.json')==r['model_sha256']
    out={}
    for name,(variant,joint) in core.program.MODELS.items():
        defs=m['definitions'][name]; candidates=core.program.family(defs,variant,joint); scan=m['scans'][name]
        eligible=[ci for ci,rank in enumerate(scan['all_ranks']) if rank is not None]
        aflags={ci:uses_A(defs,fs) for ci,fs in enumerate(candidates)}
        AS=[e for e in scan['shortlist'] if aflags[e['candidate_index']]]; BS=[e for e in scan['shortlist'] if not aflags[e['candidate_index']]]
        def best(entries):
            if not entries: return None
            item=max(entries,key=lambda e:e['score_bits'])
            return dict(item,feature_definitions=[defs[f] for f in candidates[item['candidate_index']]])
        out[name]=dict(total_candidates=len(candidates),A_dependent_registered=sum(aflags.values()),A_dependent_eligible=sum(aflags[i] for i in eligible),eligible_candidate_queries=len(eligible)*6,
            A_dependent_eligible_queries=sum(aflags[i] for i in eligible)*6,shortlist_queries=len(scan['shortlist']),A_dependent_shortlist_queries=len(AS),B_only_shortlist_queries=len(BS),best_A_dependent=best(AS),best_B_only=best(BS))
    record=dict(status='PASS_READ_ONLY',models=out,model_sha256=core.old.sha(HERE/'MODEL.json'),result_sha256=core.old.sha(HERE/'RESULT.json'),code_sha256=core.old.sha(Path(__file__)),seconds=time.perf_counter()-started,
        claim='Source A proposal coverage and recorded selection scores; B-only gains are estimator/calibration evidence, not extra source information.')
    (HERE/'POSTCHECK.json').write_text(json.dumps(record,indent=2),encoding='utf8'); print(json.dumps(record))


if __name__=='__main__': main()
