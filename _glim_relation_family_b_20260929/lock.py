"""Seal the FIT-only model and fixed inputs before EVAL is parsed."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILES = [
    HERE/'CONTRACT.md', HERE/'fit.py', HERE/'eval.py', HERE/'audit.py',
    HERE/'FIT_MODEL.json', ROOT/'GLIM_DEFAULT_GOAL.md', ROOT/'glim_encoder.py',
    ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl',
    ROOT/'_glim_context_routes_20260919'/'TEST.jsonl',
    ROOT/'_glim_natural_relation_coverage_20260929'/'FIT_OCCURRENCES.json',
    ROOT/'_glim_natural_relation_coverage_20260929'/'LOCKED_RULES.json',
    ROOT/'_glim_natural_relation_coverage_20260929'/'EVAL_OCCURRENCES.json',
    ROOT/'_glim_natural_relation_coverage_20260929'/'EVAL_PAIRS.json',
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    model = json.loads((HERE/'FIT_MODEL.json').read_text(encoding='utf8'))
    locked = {'files': {str(p.relative_to(ROOT)): digest(p) for p in FILES},
              'selected_pairs': [p['suffixes'] for p in model['pairs']],
              'fit_only_model': True}
    (HERE/'MODEL_LOCK.json').write_text(
        json.dumps(locked, ensure_ascii=False, sort_keys=True, indent=2), encoding='utf8')
    print(json.dumps({'selected_pairs': locked['selected_pairs'],
                      'fit_model_sha256': locked['files'][str((HERE/'FIT_MODEL.json').relative_to(ROOT))]},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
