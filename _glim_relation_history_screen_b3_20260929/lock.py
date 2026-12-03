"""Seal the FIT-only screening question and sources before computing folds."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FILES=[HERE/x for x in ('CONTRACT.md','run.py','audit.py')]+[
    ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',
    ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl',
    ROOT/'_glim_natural_relation_coverage_20260929'/'FIT_OCCURRENCES.json',
    ROOT/'_glim_relation_family_b_20260929'/'FIT_MODEL.json',
    ROOT/'_glim_causal_relation_router_b2_20260929'/'FIT_EVENTS.json',
    ROOT/'_glim_causal_relation_router_b2_20260929'/'RESULT.json',
]


def main():
    out={'files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES},
         'evaluation_split_used':'FIT-only LODO','locked_before_scoring':True}
    (HERE/'MODEL_LOCK.json').write_text(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2),encoding='utf8')
    print(json.dumps({'locked_files':len(FILES),'split':out['evaluation_split_used']},ensure_ascii=False))


if __name__=='__main__':main()
