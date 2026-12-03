"""Lock FIT position model and fixed EVAL reader before scoring."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FILES=[HERE/x for x in ('CONTRACT.md','fit.py','eval.py','audit.py','FIT_POSITION_MODEL.json')]+[
    ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',
    ROOT/'_glim_relation_family_b_20260929'/'FIT_MODEL.json',
    ROOT/'_glim_causal_relation_router_b2_20260929'/'common.py',
    ROOT/'_glim_causal_relation_router_b2_20260929'/'ROUTER_MODEL.json',
    ROOT/'_glim_causal_relation_router_b2_20260929'/'EVAL_EVENTS.json',
    ROOT/'_glim_causal_relation_router_b2_20260929'/'RESULT.json',
    ROOT/'_glim_relation_history_screen_b3_20260929'/'FIT_CONTEXT_EVENTS.json',
    ROOT/'_glim_relation_history_screen_b3_20260929'/'RESULT.json',
    ROOT/'_glim_natural_relation_coverage_20260929'/'EVAL_OCCURRENCES.json',
    ROOT/'_glim_context_routes_20260919'/'TEST.jsonl',
]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    model=json.loads((HERE/'FIT_POSITION_MODEL.json').read_text(encoding='utf8'))
    assert model['fit_relation_events']==405
    out={'files':{str(p.relative_to(ROOT)):sha(p) for p in FILES},
         'fit_position_model_sha256':sha(HERE/'FIT_POSITION_MODEL.json'),
         'locked_before_eval':True}
    (HERE/'MODEL_LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True),encoding='utf8')
    print(json.dumps({'locked_files':len(FILES),'fit_relation_events':405,
                      'fit_position_model_sha256':out['fit_position_model_sha256']},ensure_ascii=False))


if __name__=='__main__':main()
