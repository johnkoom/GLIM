"""Read-only accounting of rejected scan scores plus a finite-grid counterexample."""
import json,math,time
from pathlib import Path
import core
import numpy as np
HERE=Path(__file__).resolve().parent


def main():
    start=time.perf_counter()
    saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8'))
    assert core.old.sha(HERE/'MODEL.json')==result['model_sha256']
    data,words,meta=core.old.dataset(); assert meta==result['metadata']
    rows=np.flatnonzero(np.isin(data['doc'],result['inner_fit_doc_indices'])&(data['q']>=0))
    books=core.old.codebooks(); features=core.program.Features(words,books)
    summary={}
    for name,(variant,joint) in core.program.MODELS.items():
        scores=saved['scans'][name]['scores']; pairs=[(i,x) for i,x in enumerate(scores) if x is not None]
        ci,score=max(pairs,key=lambda v:v[1]); X,defs=features.get(data,rows,variant)
        candidates=core.program.family(defs,variant,joint); code=core.encoded(X,candidates[ci]); counts=np.bincount(code,minlength=4); children=int((counts>0).sum())
        penalty=(children-1)*math.log2(len(candidates)*6)+children*math.log2(3)+math.log2(len(rows))+1
        summary[name]=dict(candidate_index=ci,features=[defs[f] for f in candidates[ci]],observed_children=children,
            select_score_bits=score,selection_cost_bits=penalty,
            raw_select_gain_bits=score+penalty+saved['root_inner']['select_gain_bits'],
            eligible_candidates=len(pairs),total_candidates=len(candidates))
        del X
    # Known parent 0.5 and real conditional event rate0.55: exact expected quality, not a fitted natural candidate.
    p=.55; b=.5
    gain=lambda theta:(p*theta-math.log((1-b)+b*math.exp(theta)))/math.log(2)
    grid=[gain(theta) for theta in (0.,-1.,1.)]; optimum=math.log(p/(1-p))-math.log(b/(1-b)); best=gain(optimum)
    # Independent Bernoulli KL expression verifies the exact continuous optimum gain.
    kl=p*math.log2(p/b)+(1-p)*math.log2((1-p)/(1-b))
    assert grid[0]==0 and grid[1]<0 and grid[2]<0 and best>0 and abs(best-kl)<1e-14
    assert abs(1/(1+math.exp(-optimum))-p)<1e-14
    out=dict(status='PASS_READ_ONLY',best_rejected_candidates=summary,
        finite_grid_counterexample=dict(parent_mass=b,true_event_rate=p,grid_gain_bits=grid,continuous_optimum_theta=optimum,continuous_gain_bits=best,independent_KL_bits=kl),
        model_sha256=core.old.sha(HERE/'MODEL.json'),result_sha256=core.old.sha(HERE/'RESULT.json'),
        code_sha256=core.old.sha(Path(__file__)),seconds=time.perf_counter()-start,
        claim='Rejected-score decomposition and grid limitation; not a rerun or proof of natural continuous-theta gain.')
    (HERE/'POSTCHECK.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))


if __name__=='__main__': main()
