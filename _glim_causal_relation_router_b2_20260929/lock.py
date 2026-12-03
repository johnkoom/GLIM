"""Hash contract, implementation, FIT model and inputs before EVAL opens."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FILES=[HERE/x for x in ('CONTRACT.md','common.py','fit.py','eval.py','audit.py',
                         'ROUTER_MODEL.json','FIT_EVENTS.json')]+[
    ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',
    ROOT/'_glim_relation_family_b_20260929'/'FIT_MODEL.json',
    ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl',
    ROOT/'_glim_context_routes_20260919'/'TEST.jsonl',
    ROOT/'_glim_natural_relation_coverage_20260929'/'FIT_OCCURRENCES.json',
    ROOT/'_glim_natural_relation_coverage_20260929'/'EVAL_OCCURRENCES.json',
]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    model=json.loads((HERE/'ROUTER_MODEL.json').read_text(encoding='utf8'))
    assert model['train_events']<=20000
    out={'files':{str(p.relative_to(ROOT)):sha(p) for p in FILES},
         'fit_model_sha256':sha(HERE/'ROUTER_MODEL.json'),
         'train_events':model['train_events'],
         'locked_before_eval':True}
    (HERE/'MODEL_LOCK.json').write_text(
        json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2),encoding='utf8')
    print(json.dumps({'locked_files':len(FILES),'train_events':out['train_events'],
                      'fit_model_sha256':out['fit_model_sha256']},ensure_ascii=False))


if __name__=='__main__':main()
