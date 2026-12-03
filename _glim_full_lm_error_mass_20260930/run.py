"""Frozen full-raw loss location audit. No model training or tuning."""
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '_glim_context_routes_20260919'
MODELS = ('BASE', 'CONTEXT_TRUE', 'CONTEXT_SHUFFLE')
CATEGORIES = ('TAG', 'HANGUL_1', 'HANGUL_2', 'HANGUL_3PLUS', 'SPACE', 'OTHER', 'EOS')
EOS = 0x110000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(text):
    tag = [False] * len(text)
    for match in re.finditer(r'<[^>]*>', text):
        for i in range(match.start(), match.end()):
            tag[i] = True
    run = 0
    for i, char in enumerate(text):
        hangul = 0xAC00 <= ord(char) <= 0xD7A3
        run = run + 1 if hangul else 0
        if tag[i]:
            yield 'TAG'
        elif hangul:
            yield 'HANGUL_1' if run == 1 else 'HANGUL_2' if run == 2 else 'HANGUL_3PLUS'
        elif char.isspace():
            yield 'SPACE'
        else:
            yield 'OTHER'
    yield 'EOS'


def main():
    paths = {name: SOURCE / name for name in ('TEST.jsonl', 'PREDICTIONS.json', 'RESULT.json')}
    paragraphs = [json.loads(line) for line in paths['TEST.jsonl'].read_text(encoding='utf8').splitlines()]
    predictions = json.loads(paths['PREDICTIONS.json'].read_text(encoding='utf8'))
    original = json.loads(paths['RESULT.json'].read_text(encoding='utf8'))
    assert len(paragraphs) == 146 and len(predictions) == 16573
    assert sum(map(lambda p: len(p['text']), paragraphs)) == 16427
    counts = {c: 0 for c in CATEGORIES}
    loss = {m: {c: [] for c in CATEGORIES} for m in MODELS}
    at = 0
    for paragraph in paragraphs:
        text = paragraph['text']
        h = (-2, -1)
        for char_id, category in zip([ord(c) for c in text] + [EOS], classify(text)):
            pred = predictions[at]
            assert pred['doc'] == paragraph['document_id'] and pred['h'] == list(h) and pred['y'] == char_id, at
            counts[category] += 1
            for model in MODELS:
                probability = pred['probabilities'][model]
                assert 0 < probability <= 1
                loss[model][category].append(-math.log2(probability))
            h = (h[1], char_id)
            at += 1
    assert at == len(predictions)
    sums = {m: {c: math.fsum(loss[m][c]) for c in CATEGORIES} for m in MODELS}
    chars = sum(counts[c] for c in CATEGORIES if c != 'EOS')
    eos_count = counts['EOS']
    assert chars == original['raw_characters'] and eos_count == 146
    for model in MODELS:
        raw_bpc = math.fsum(sums[model][c] for c in CATEGORIES if c != 'EOS') / chars
        assert abs(raw_bpc - original['raw_bpc'][model]) < 1e-8, model
        assert abs(sums[model]['EOS'] - original['eos_bits'][model]) < 1e-8, model
    raw_total = math.fsum(sums['CONTEXT_TRUE'][c] for c in CATEGORIES if c != 'EOS')
    third_fraction = sums['CONTEXT_TRUE']['HANGUL_3PLUS'] / raw_total
    result = {
        'kind': 'READ_ONLY_FULL_RAW_LOSS_MASS_AUDIT',
        'source_sha256': {name: sha(path) for name, path in paths.items()},
        'paragraphs': len(paragraphs), 'documents': len({p['document_id'] for p in paragraphs}),
        'events': at, 'raw_characters': chars, 'eos_count': eos_count,
        'counts': counts, 'loss_bits': sums,
        'raw_bpc_contribution': {m: {c: sums[m][c] / chars for c in CATEGORIES if c != 'EOS'} for m in MODELS},
        'raw_loss_fraction_context_true': {c: sums['CONTEXT_TRUE'][c] / raw_total for c in CATEGORIES if c != 'EOS'},
        'gains_bits': {
            'CONTEXT_TRUE_vs_BASE': {c: sums['BASE'][c] - sums['CONTEXT_TRUE'][c] for c in CATEGORIES},
            'CONTEXT_TRUE_vs_CONTEXT_SHUFFLE': {c: sums['CONTEXT_SHUFFLE'][c] - sums['CONTEXT_TRUE'][c] for c in CATEGORIES},
        },
        'hangul_third_plus_raw_loss_fraction': third_fraction,
        'preregistered_direction': 'PRIORITIZE_OUTSIDE_TWO_HANGUL_SCOPE' if third_fraction < 0.5 else 'INSPECT_DENSE_INTERNAL_RELATIONS',
    }
    (HERE / 'RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: result[k] for k in ('paragraphs', 'documents', 'raw_characters', 'hangul_third_plus_raw_loss_fraction', 'preregistered_direction')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
