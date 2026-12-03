"""Read-only onset loss audit by prior syllable availability."""
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / '_glim_context_routes_20260919'
PRIOR = ROOT / '_glim_word_onset_prior_availability_20260930' / 'RESULT.json'
EOS = 0x110000
STATES = ('FIT_SEEN', 'TEST_PRIOR', 'NEW_SYLLABLE')
WORDS = ('PRIOR_COMPLETE', 'NEVER_SEEN')
PHASES = ('first', 'second')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def runs(text):
    tag = [False] * len(text)
    for m in re.finditer(r'<[^>]*>', text):
        for i in range(m.start(), m.end()):
            tag[i] = True
    i = 0
    while i < len(text):
        if not tag[i] and 0xAC00 <= ord(text[i]) <= 0xD7A3:
            a = i
            i += 1
            while i < len(text) and not tag[i] and 0xAC00 <= ord(text[i]) <= 0xD7A3:
                i += 1
            yield a, i, text[a:i]
        else:
            i += 1


def parts(char):
    n = ord(char) - 0xAC00
    return n // 588, (n % 588) // 28, n % 28


def main():
    paths = {name: SOURCE / name for name in ('FIT.jsonl', 'TEST.jsonl', 'PREDICTIONS.json')}
    fit = records(paths['FIT.jsonl'])
    test = records(paths['TEST.jsonl'])
    pred = json.loads(paths['PREDICTIONS.json'].read_text(encoding='utf8'))
    earlier = json.loads(PRIOR.read_text(encoding='utf8'))
    fit_syl = {c for para in fit for c in para['text'] if 0xAC00 <= ord(c) <= 0xD7A3}
    fit_words = {w for para in fit for _, _, w in runs(para['text'])}
    fit_parts = [set(), set(), set()]
    for c in fit_syl:
        for role, value in enumerate(parts(c)):
            fit_parts[role].add(value)

    values = {w: {s: {p: [] for p in PHASES} for s in STATES} for w in WORDS}
    new_component = {p: {'events': 0, 'all_parts_seen': 0, 'missing_cho': 0,
                         'missing_jung': 0, 'missing_jong': 0} for p in PHASES}
    earlier_word_counts = {k: 0 for k in earlier['counts']}
    doc = None
    doc_words = set()
    previous_doc_words = set()
    seen_test_syl = set()
    at = 0
    for para in test:
        current_doc, text = para['document_id'], para['text']
        if current_doc != doc:
            if doc is not None:
                previous_doc_words.update(doc_words)
            doc_words = set()
            doc = current_doc
        spans = list(runs(text))
        starts = {a: (b, w) for a, b, w in spans}
        open_word = None
        next_end = None
        prev = (-2, -1)
        for i, c in enumerate(text):
            row = pred[at]
            y = ord(c)
            assert (row['doc'], row['h'], row['y']) == (doc, list(prev), y), at
            prev = (prev[1], y)
            at += 1
            if i in starts:
                end, word = starts[i]
                kind = ('SAME_DOC_PRIOR' if word in doc_words else
                        'FIT_PRIOR' if word in fit_words else
                        'PREV_TEST_DOC_ONLY' if word in previous_doc_words else 'NEVER_SEEN')
                earlier_word_counts[kind] += 1
                open_word = (i, end, word, 'NEVER_SEEN' if kind == 'NEVER_SEEN' else 'PRIOR_COMPLETE')
                next_end = end
            if open_word and i < next_end and i - open_word[0] < 2:
                phase = PHASES[i - open_word[0]]
                state = 'FIT_SEEN' if c in fit_syl else 'TEST_PRIOR' if c in seen_test_syl else 'NEW_SYLLABLE'
                loss = -math.log2(row['probabilities']['CONTEXT_TRUE'])
                values[open_word[3]][state][phase].append(loss)
                if state == 'NEW_SYLLABLE':
                    rec = new_component[phase]
                    rec['events'] += 1
                    present = [v in fit_parts[j] for j, v in enumerate(parts(c))]
                    rec['all_parts_seen'] += all(present)
                    for j, label in enumerate(('cho', 'jung', 'jong')):
                        rec['missing_' + label] += not present[j]
            seen_test_syl.add(c)
            if open_word and i == next_end - 1:
                doc_words.add(open_word[2])
                open_word = None
        row = pred[at]
        assert (row['doc'], row['h'], row['y']) == (doc, list(prev), EOS), at
        at += 1
    assert at == len(pred)
    assert earlier_word_counts == {k: v['runs'] for k, v in earlier['counts'].items()}
    counts = {w: {s: {p: len(values[w][s][p]) for p in PHASES} for s in STATES} for w in WORDS}
    bits = {w: {s: {p: math.fsum(values[w][s][p]) for p in PHASES} for s in STATES} for w in WORDS}
    totals = {p: math.fsum(bits[w][s][p] for w in WORDS for s in STATES) for p in PHASES}
    first_prior = math.fsum(earlier['loss_bits'][k]['first'] for k in earlier['loss_bits'])
    second_prior = math.fsum(earlier['loss_bits'][k]['second'] for k in earlier['loss_bits'])
    assert abs(totals['first'] - first_prior) < 1e-8
    assert abs(totals['second'] - second_prior) < 1e-8
    for phase in PHASES:
        assert sum(counts[w][s][phase] for w in WORDS for s in STATES) == (earlier['first_events'] if phase == 'first' else earlier['second_events'])
    new_bits = math.fsum(bits[w]['NEW_SYLLABLE'][p] for w in WORDS for p in PHASES)
    unseen_word_bits = math.fsum(bits['NEVER_SEEN'][s][p] for s in STATES for p in PHASES)
    new_within_unseen = math.fsum(bits['NEVER_SEEN']['NEW_SYLLABLE'][p] for p in PHASES)
    global_share = new_bits / math.fsum(totals.values())
    unseen_share = new_within_unseen / unseen_word_bits
    result = {
        'kind': 'READ_ONLY_ONSET_SYLLABLE_SUPPORT',
        'source_sha256': {name: sha(path) for name, path in paths.items()},
        'prior_audit_sha256': sha(PRIOR),
        'fit_syllables': len(fit_syl),
        'fit_component_values': {name: len(fit_parts[j]) for j, name in enumerate(('cho', 'jung', 'jong'))},
        'prediction_rows': at,
        'prior_word_counts': earlier_word_counts,
        'counts': counts,
        'loss_bits': bits,
        'new_syllable_component_coverage': new_component,
        'first_second_total_bits': totals,
        'new_syllable_share_all_onset_loss': global_share,
        'new_syllable_share_never_seen_word_onset_loss': unseen_share,
        'preregistered_direction': 'DEPRIORITIZE_SYLLABLE_OOV_ONLY' if global_share < .05 and unseen_share < .10 else 'PRESERVE_SYLLABLE_OOV_CANDIDATE',
    }
    (HERE / 'RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: result[k] for k in ('fit_syllables', 'fit_component_values',
                                             'new_syllable_share_all_onset_loss',
                                             'new_syllable_share_never_seen_word_onset_loss',
                                             'preregistered_direction')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
