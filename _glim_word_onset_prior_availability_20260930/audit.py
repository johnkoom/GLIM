"""Independent replay of prior-complete-run classifications and loss sums."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / '_glim_context_routes_20260919'
EOS = 0x110000


def read_jsonl(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(s) for s in f]


def word_spans(text):
    # Scan tags and Hangul runs without importing the primary regex parser.
    spans = []
    i = 0
    while i < len(text):
        if text[i] == '<':
            j = text.find('>', i + 1)
            if j >= 0:
                i = j + 1
                continue
        if 0xAC00 <= ord(text[i]) <= 0xD7A3:
            a = i
            while i < len(text) and 0xAC00 <= ord(text[i]) <= 0xD7A3:
                i += 1
            spans.append((a, i, text[a:i]))
        else:
            i += 1
    return spans


def main():
    result = json.loads((HERE / 'RESULT.json').read_text(encoding='utf8'))
    paths = {name: SOURCE / name for name in ('FIT.jsonl', 'TEST.jsonl', 'PREDICTIONS.json')}
    assert {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()} == result['source_sha256']
    assert hashlib.sha256((ROOT / '_glim_full_lm_error_mass_20260930' / 'RESULT.json').read_bytes()).hexdigest() == result['prior_audit_sha256']
    fit = read_jsonl(paths['FIT.jsonl'])
    test = read_jsonl(paths['TEST.jsonl'])
    predictions = json.loads(paths['PREDICTIONS.json'].read_text(encoding='utf8'))
    seen_fit = set()
    for para in fit:
        seen_fit.update(w for _, _, w in word_spans(para['text']))
    buckets = {kind: {'first': [], 'second': []} for kind in result['counts']}
    word_counts = {kind: 0 for kind in result['counts']}
    previous_doc_words = set()
    doc_words = set()
    doc_before = None
    position = 0
    for para in test:
        doc = para['document_id']
        if doc != doc_before:
            if doc_before is not None:
                previous_doc_words |= doc_words
            doc_words = set()
            doc_before = doc
        text = para['text']
        rows = predictions[position:position + len(text) + 1]
        assert len(rows) == len(text) + 1
        prev = [-2, -1]
        for j, expected in enumerate([ord(c) for c in text] + [EOS]):
            assert (rows[j]['doc'], rows[j]['h'], rows[j]['y']) == (doc, prev, expected)
            prev = [prev[1], expected]
        for a, b, word in word_spans(text):
            if word in doc_words:
                bucket = 'SAME_DOC_PRIOR'
            elif word in seen_fit:
                bucket = 'FIT_PRIOR'
            elif word in previous_doc_words:
                bucket = 'PREV_TEST_DOC_ONLY'
            else:
                bucket = 'NEVER_SEEN'
            word_counts[bucket] += 1
            buckets[bucket]['first'].append(-math.log(rows[a]['probabilities']['CONTEXT_TRUE'], 2))
            if b - a >= 2:
                buckets[bucket]['second'].append(-math.log(rows[a + 1]['probabilities']['CONTEXT_TRUE'], 2))
            doc_words.add(word)
        position += len(rows)
    assert position == len(predictions)
    maxerr = 0.0
    for kind, phase_rows in buckets.items():
        assert word_counts[kind] == result['counts'][kind]['runs'] == result['counts'][kind]['first_events']
        assert len(phase_rows['second']) == result['counts'][kind]['second_events']
        for phase, values in phase_rows.items():
            maxerr = max(maxerr, abs(math.fsum(values) - result['loss_bits'][kind][phase]))
    assert maxerr < 1e-8
    output = {'verdict': 'PASS', 'prediction_rows': position, 'max_loss_bits_error': maxerr,
              'word_counts': word_counts}
    (HERE / 'INDEPENDENT_AUDIT.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: output[k] for k in ('verdict', 'prediction_rows', 'max_loss_bits_error')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
