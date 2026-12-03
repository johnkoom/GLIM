"""Independent alignment, category and loss recomputation."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '_glim_context_routes_20260919'
EOS = 0x110000


def tags(text):
    inside = set()
    for start, c in enumerate(text):
        if c != '<':
            continue
        end = text.find('>', start + 1)
        if end >= 0 and '<' not in text[start + 1:end]:
            inside.update(range(start, end + 1))
    return inside


def main():
    result = json.loads((HERE / 'RESULT.json').read_text(encoding='utf8'))
    paths = {name: SOURCE / name for name in ('TEST.jsonl', 'PREDICTIONS.json', 'RESULT.json')}
    assert result['source_sha256'] == {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    paragraphs = [json.loads(line) for line in paths['TEST.jsonl'].read_text(encoding='utf8').splitlines()]
    preds = json.loads(paths['PREDICTIONS.json'].read_text(encoding='utf8'))
    categories = ('TAG', 'HANGUL_1', 'HANGUL_2', 'HANGUL_3PLUS', 'SPACE', 'OTHER', 'EOS')
    models = ('BASE', 'CONTEXT_TRUE', 'CONTEXT_SHUFFLE')
    rows = {c: [] for c in categories}
    i = 0
    for paragraph in paragraphs:
        text = paragraph['text']
        tag_indices = tags(text)
        previous = [-2, -1]
        for j in range(len(text) + 1):
            codepoint = ord(text[j]) if j < len(text) else EOS
            row = preds[i]
            assert (row['doc'], row['h'], row['y']) == (paragraph['document_id'], previous, codepoint), i
            if j == len(text):
                category = 'EOS'
            elif j in tag_indices:
                category = 'TAG'
            elif 0xAC00 <= codepoint <= 0xD7A3:
                consecutive = 1
                k = j - 1
                while k >= 0 and 0xAC00 <= ord(text[k]) <= 0xD7A3:
                    consecutive += 1
                    k -= 1
                category = 'HANGUL_1' if consecutive == 1 else 'HANGUL_2' if consecutive == 2 else 'HANGUL_3PLUS'
            elif text[j].isspace():
                category = 'SPACE'
            else:
                category = 'OTHER'
            rows[category].append(row)
            previous = [previous[1], codepoint]
            i += 1
    assert i == len(preds) == result['events']
    counts = {c: len(rows[c]) for c in categories}
    assert counts == result['counts']
    errors = {}
    for model in models:
        for category in categories:
            bits = math.fsum(-math.log(row['probabilities'][model], 2) for row in rows[category])
            target = result['loss_bits'][model][category]
            errors[f'{model}/{category}'] = abs(bits - target)
            assert errors[f'{model}/{category}'] < 1e-8
    assert result['documents'] == len({p['document_id'] for p in paragraphs})
    assert result['preregistered_direction'] == ('PRIORITIZE_OUTSIDE_TWO_HANGUL_SCOPE' if result['hangul_third_plus_raw_loss_fraction'] < 0.5 else 'INSPECT_DENSE_INTERNAL_RELATIONS')
    output = {'verdict': 'PASS', 'rows': i, 'paragraphs': len(paragraphs),
              'max_loss_bits_error': max(errors.values()), 'counts': counts}
    (HERE / 'INDEPENDENT_AUDIT.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: output[k] for k in ('verdict', 'rows', 'max_loss_bits_error')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
