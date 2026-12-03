"""Descriptive oracle availability of complete Hangul runs at word onset."""
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / '_glim_context_routes_20260919'
PRIOR = ROOT / '_glim_full_lm_error_mass_20260930' / 'RESULT.json'
EOS = 0x110000
KINDS = ('SAME_DOC_PRIOR', 'FIT_PRIOR', 'PREV_TEST_DOC_ONLY', 'NEVER_SEEN')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runs(text):
    tag = [False] * len(text)
    for m in re.finditer(r'<[^>]*>', text):
        for i in range(m.start(), m.end()):
            tag[i] = True
    i = 0
    while i < len(text):
        if not tag[i] and 0xAC00 <= ord(text[i]) <= 0xD7A3:
            start = i
            i += 1
            while i < len(text) and not tag[i] and 0xAC00 <= ord(text[i]) <= 0xD7A3:
                i += 1
            yield start, i, text[start:i]
        else:
            i += 1


def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def main():
    paths = {name: SOURCE / name for name in ('FIT.jsonl', 'TEST.jsonl', 'PREDICTIONS.json')}
    fit = records(paths['FIT.jsonl'])
    test = records(paths['TEST.jsonl'])
    predictions = json.loads(paths['PREDICTIONS.json'].read_text(encoding='utf8'))
    earlier = json.loads(PRIOR.read_text(encoding='utf8'))
    fit_words = {word for para in fit for _, _, word in runs(para['text'])}
    counts = {k: {'runs': 0, 'first_events': 0, 'second_events': 0} for k in KINDS}
    loss = {k: {'first': [], 'second': []} for k in KINDS}
    current_doc = None
    same_doc = set()
    prior_test = set()
    at = 0
    for para in test:
        doc, text = para['document_id'], para['text']
        if doc != current_doc:
            if current_doc is not None:
                prior_test.update(same_doc)
            same_doc = set()
            current_doc = doc
        h = (-2, -1)
        for y in [ord(c) for c in text] + [EOS]:
            row = predictions[at]
            assert row['doc'] == doc and row['h'] == list(h) and row['y'] == y, at
            h = (h[1], y)
            at += 1
        base = at - len(text) - 1
        for start, end, word in runs(text):
            kind = ('SAME_DOC_PRIOR' if word in same_doc else
                    'FIT_PRIOR' if word in fit_words else
                    'PREV_TEST_DOC_ONLY' if word in prior_test else 'NEVER_SEEN')
            counts[kind]['runs'] += 1
            counts[kind]['first_events'] += 1
            loss[kind]['first'].append(-math.log2(predictions[base + start]['probabilities']['CONTEXT_TRUE']))
            if end - start >= 2:
                counts[kind]['second_events'] += 1
                loss[kind]['second'].append(-math.log2(predictions[base + start + 1]['probabilities']['CONTEXT_TRUE']))
            same_doc.add(word)
    assert at == len(predictions)
    sums = {k: {phase: math.fsum(vals) for phase, vals in loss[k].items()} for k in KINDS}
    first_n = sum(counts[k]['first_events'] for k in KINDS)
    second_n = sum(counts[k]['second_events'] for k in KINDS)
    first_bits = math.fsum(sums[k]['first'] for k in KINDS)
    second_bits = math.fsum(sums[k]['second'] for k in KINDS)
    assert first_n == earlier['counts']['HANGUL_1']
    assert second_n == earlier['counts']['HANGUL_2']
    assert abs(first_bits - earlier['loss_bits']['CONTEXT_TRUE']['HANGUL_1']) < 1e-8
    assert abs(second_bits - earlier['loss_bits']['CONTEXT_TRUE']['HANGUL_2']) < 1e-8
    total_bits = first_bits + second_bits
    unseen_bits = sums['NEVER_SEEN']['first'] + sums['NEVER_SEEN']['second']
    result = {
        'kind': 'READ_ONLY_COMPLETE_RUN_PRIOR_AVAILABILITY',
        'source_sha256': {name: sha(path) for name, path in paths.items()},
        'prior_audit_sha256': sha(PRIOR),
        'fit_documents': len({p['document_id'] for p in fit}),
        'test_documents': len({p['document_id'] for p in test}),
        'fit_distinct_runs': len(fit_words),
        'test_prediction_rows': at,
        'counts': counts, 'loss_bits': sums,
        'first_events': first_n, 'second_events': second_n,
        'first_bits': first_bits, 'second_bits': second_bits,
        'never_seen_fraction_first_second_loss': unseen_bits / total_bits,
        'preregistered_verdict': 'EXACT_PRIOR_WORD_CANNOT_DIRECTLY_COVER_MAJORITY' if unseen_bits / total_bits >= 0.5 else 'PRIOR_WORD_PRESENT_FOR_MAJORITY_LOSS_BUT_QUERY_UNPROVEN',
    }
    (HERE / 'RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: result[k] for k in ('fit_documents', 'test_documents', 'first_events', 'second_events', 'never_seen_fraction_first_second_loss', 'preregistered_verdict')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
