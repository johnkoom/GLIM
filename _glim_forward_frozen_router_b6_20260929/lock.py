"""Lock selected raw text and pre-existing models before forward scoring."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    paths = [
        ROOT / 'GLIM_DEFAULT_GOAL.md',
        ROOT / 'glim_encoder.py',
        ROOT / '_glim_relation_replication_20260912/TRAIN.jsonl',
        ROOT / '_glim_context_routes_20260919/TEST.jsonl',
        ROOT / '_glim_relation_family_b_20260929/FIT_MODEL.json',
        ROOT / '_glim_causal_relation_router_b2_20260929/ROUTER_MODEL.json',
        ROOT / '_glim_causal_relation_router_b2_20260929/common.py',
        ROOT / '_glim_position_relation_router_b4_20260929/FIT_POSITION_MODEL.json',
        ROOT / '_glim_position_relation_router_b4_20260929/eval.py',
        ROOT / '_glim_natural_relation_coverage_20260929/run.py',
        HERE / 'CONTRACT.md', HERE / 'select.py', HERE / 'lock.py',
        HERE / 'score.py', HERE / 'audit.py', HERE / 'watch.py',
        HERE / 'FORWARD.jsonl', HERE / 'SELECTION.json',
    ]
    assert not (HERE / 'MODEL_LOCK.json').exists()
    selection = json.loads((HERE / 'SELECTION.json').read_text(encoding='utf-8'))
    assert selection['document_count'] == 17 and selection['characters'] <= 30600
    data = {'files': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'forward_documents': selection['document_count'],
            'forward_characters': selection['characters'],
            'source': selection['source']}
    (HERE / 'MODEL_LOCK.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'locked_files':len(paths),'forward_documents':selection['document_count']},ensure_ascii=False))


if __name__ == '__main__':
    main()
