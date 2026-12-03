"""Independent scan/replay of onset syllable prior-availability buckets."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / '_glim_context_routes_20260919'
EOS = 0x110000


def read_jsonl(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def spans(text):
    result = []
    i = 0
    while i < len(text):
        if text[i] == '<':
            close = text.find('>', i + 1)
            if close != -1:
                i = close + 1
                continue
        if 0xAC00 <= ord(text[i]) <= 0xD7A3:
            a = i
            while i < len(text) and 0xAC00 <= ord(text[i]) <= 0xD7A3:
                i += 1
            result.append((a, i, text[a:i]))
        else:
            i += 1
    return result


def decompose(c):
    offset = ord(c) - 44032
    return (offset // (21 * 28), offset // 28 % 21, offset % 28)


def main():
    reported = json.loads((HERE / 'RESULT.json').read_text(encoding='utf8'))
    input_paths = {name: SOURCE / name for name in ('FIT.jsonl', 'TEST.jsonl', 'PREDICTIONS.json')}
    assert {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in input_paths.items()} == reported['source_sha256']
    prior_path = ROOT / '_glim_word_onset_prior_availability_20260930' / 'RESULT.json'
    assert hashlib.sha256(prior_path.read_bytes()).hexdigest() == reported['prior_audit_sha256']
    prior = json.loads(prior_path.read_text(encoding='utf8'))
    fit = read_jsonl(input_paths['FIT.jsonl'])
    test = read_jsonl(input_paths['TEST.jsonl'])
    rows = json.loads(input_paths['PREDICTIONS.json'].read_text(encoding='utf8'))
    known_syllables = {c for item in fit for c in item['text'] if '가' <= c <= '힣'}
    known_words = {word for item in fit for _, _, word in spans(item['text'])}
    known_parts = [set(), set(), set()]
    for syllable in known_syllables:
        for j, value in enumerate(decompose(syllable)):
            known_parts[j].add(value)
    count = {word: {state: {phase: 0 for phase in ('first', 'second')} for state in ('FIT_SEEN', 'TEST_PRIOR', 'NEW_SYLLABLE')} for word in ('PRIOR_COMPLETE', 'NEVER_SEEN')}
    losses = {word: {state: {phase: [] for phase in ('first', 'second')} for state in ('FIT_SEEN', 'TEST_PRIOR', 'NEW_SYLLABLE')} for word in count}
    comp = {p: {'events': 0, 'all_parts_seen': 0, 'missing_cho': 0,
                'missing_jung': 0, 'missing_jong': 0} for p in ('first', 'second')}
    completed_counts = {key: 0 for key in prior['counts']}
    prior_docs = set()
    current_doc_words = set()
    previously_seen_syllables = set()
    current_doc = None
    row_offset = 0
    for item in test:
        text, doc = item['text'], item['document_id']
        if doc != current_doc:
            if current_doc is not None:
                prior_docs |= current_doc_words
            current_doc_words = set()
            current_doc = doc
        paragraph_rows = rows[row_offset:row_offset + len(text) + 1]
        assert len(paragraph_rows) == len(text) + 1
        history = [-2, -1]
        for j, actual in enumerate([ord(c) for c in text] + [EOS]):
            row = paragraph_rows[j]
            assert (row['doc'], row['h'], row['y']) == (doc, history, actual)
            history = [history[1], actual]
        spans_here = spans(text)
        starts = {a: (b, word) for a, b, word in spans_here}
        finishes = {b-1: word for a, b, word in spans_here}
        active = None
        for j, syllable in enumerate(text):
            if j in starts:
                b, word = starts[j]
                if word in current_doc_words:
                    prior_kind = 'SAME_DOC_PRIOR'
                elif word in known_words:
                    prior_kind = 'FIT_PRIOR'
                elif word in prior_docs:
                    prior_kind = 'PREV_TEST_DOC_ONLY'
                else:
                    prior_kind = 'NEVER_SEEN'
                completed_counts[prior_kind] += 1
                active = (j, b, 'NEVER_SEEN' if prior_kind == 'NEVER_SEEN' else 'PRIOR_COMPLETE')
            if active is not None and j < active[1] and j < active[0] + 2:
                phase = 'first' if j == active[0] else 'second'
                if syllable in known_syllables:
                    state = 'FIT_SEEN'
                elif syllable in previously_seen_syllables:
                    state = 'TEST_PRIOR'
                else:
                    state = 'NEW_SYLLABLE'
                group = active[2]
                count[group][state][phase] += 1
                losses[group][state][phase].append(-math.log(paragraph_rows[j]['probabilities']['CONTEXT_TRUE'], 2))
                if state == 'NEW_SYLLABLE':
                    comp[phase]['events'] += 1
                    known = [v in known_parts[k] for k, v in enumerate(decompose(syllable))]
                    comp[phase]['all_parts_seen'] += int(all(known))
                    for k, role in enumerate(('cho', 'jung', 'jong')):
                        comp[phase]['missing_' + role] += int(not known[k])
            previously_seen_syllables.add(syllable)
            if j in finishes:
                current_doc_words.add(finishes[j])
                active = None
        row_offset += len(paragraph_rows)
    assert row_offset == len(rows) == reported['prediction_rows']
    assert completed_counts == reported['prior_word_counts'] == {k: v['runs'] for k, v in prior['counts'].items()}
    assert known_syllables and len(known_syllables) == reported['fit_syllables']
    assert {name: len(known_parts[k]) for k, name in enumerate(('cho', 'jung', 'jong'))} == reported['fit_component_values']
    assert count == reported['counts']
    assert comp == reported['new_syllable_component_coverage']
    max_error = 0.0
    for word in count:
        for state in count[word]:
            for phase, seq in losses[word][state].items():
                max_error = max(max_error, abs(math.fsum(seq) - reported['loss_bits'][word][state][phase]))
    assert max_error < 1e-8
    total = math.fsum(math.fsum(seq) for group in losses.values() for by_phase in group.values() for seq in by_phase.values())
    novel = math.fsum(math.fsum(seq) for group in losses.values() for seq in group['NEW_SYLLABLE'].values())
    unseen_total = math.fsum(math.fsum(seq) for group in losses['NEVER_SEEN'].values() for seq in group.values())
    unseen_novel = math.fsum(math.fsum(seq) for seq in losses['NEVER_SEEN']['NEW_SYLLABLE'].values())
    assert abs(novel / total - reported['new_syllable_share_all_onset_loss']) < 1e-12
    assert abs(unseen_novel / unseen_total - reported['new_syllable_share_never_seen_word_onset_loss']) < 1e-12
    result = {'verdict': 'PASS', 'prediction_rows': row_offset,
              'max_loss_bits_error': max_error,
              'new_syllable_share_all_onset_loss': novel / total,
              'new_syllable_share_never_seen_word_onset_loss': unseen_novel / unseen_total}
    (HERE / 'INDEPENDENT_AUDIT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
