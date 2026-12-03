"""Independent raw event, causal binding, and saved-probability audit for B-9."""
import collections
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HANGUL = re.compile(r'(?<![가-힣])[가-힣]{2,16}(?![가-힣])')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding='utf8').splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paragraphs_by_document(rows):
    output = collections.OrderedDict()
    for row in rows:
        output.setdefault(row['document_id'], []).append(row)
    return output


def sentence_parts(text):
    start = 0
    for match in re.finditer(r'[.?!]+', text):
        yield start, text[start:match.end()]
        start = match.end()
    if start < len(text):
        yield start, text[start:]


def word_parts(text):
    return [(m.start(), m.end(), m.group()) for m in HANGUL.finditer(text)]


def source_candidates(words, families, counts):
    latest = {}
    for j, (_, _, word) in enumerate(words):
        if len(word) > 2 and word[-1] in families:
            root = word[:-1]
            latest[root] = (j, root, families[word[-1]], word[-1], word)
    for _, _, word in words:
        stem = word[:-1] if len(word) > 2 and word[-1] in families else word
        counts[stem] += 1
    chosen = sorted(latest.values())[-2:]
    if len(chosen) != 2:
        return None
    return [dict(root=root, family=fam, marker=marker, source_word=word,
                 position=position, prior_count=counts[root])
            for position, root, fam, marker, word in chosen]


def target_label(word, a, b, markers):
    options = []
    for y, root in ((1, a['root']), (2, b['root'])):
        if word == root or (len(word) == len(root) + 1 and word[:-1] == root
                            and word[-1] in markers):
            options.append((len(root), -y, y))
    return max(options)[2] if options else 0


def reconstruct(rows, families):
    markers = set(families)
    out = []
    n_sentences = n_sources = 0
    for doc, paragraphs in paragraphs_by_document(rows).items():
        prior = None
        counts = collections.Counter()
        for para in paragraphs:
            for offset, part in sentence_parts(para['text']):
                n_sentences += 1
                words = word_parts(part)
                if prior is not None:
                    n_sources += 1
                    for ordinal, (a, b, word) in enumerate(words[:3], 1):
                        y = target_label(word, prior[0], prior[1], markers)
                        out.append(dict(document_id=doc, paragraph_id=para['paragraph_id'],
                                        start=offset + a, end=offset + b, target=word,
                                        target_position=ordinal, y=y,
                                        a=prior[0], b=prior[1],
                                        exact_source_word_copy=bool(y and word in (
                                            prior[0]['source_word'], prior[1]['source_word']))))
                prior = source_candidates(words, families, counts)
    stats = dict(sentences=n_sentences, source_sentences=n_sources,
                 events=len(out), positives=sum(x['y'] != 0 for x in out),
                 documents=len(paragraphs_by_document(rows)))
    return out, stats


def keys(event, arm, swap=False):
    a, b = event['a'], event['b']
    def lb(n):
        return '2' if n < 3 else '3' if n == 3 else '4+'
    def cb(n):
        return '1' if n <= 1 else '2' if n == 2 else '3+'
    out = ['B|bias', 'B|target_pos=' + str(event['target_position']),
           'B|len_a=' + lb(len(a['root'])), 'B|len_b=' + lb(len(b['root'])),
           'B|count_a=' + cb(a['prior_count']), 'B|count_b=' + cb(b['prior_count'])]
    af, bf = (b['family'], a['family']) if swap else (a['family'], b['family'])
    if arm == 'UNBOUND':
        out.append('U|families=' + ','.join(map(str, sorted((af, bf)))))
    if arm == 'BOUND':
        out.extend(('D|a=' + str(af), 'D|b=' + str(bf),
                    'D|ordered=' + str(af) + ',' + str(bf)))
    return out


def probability(model, features):
    z = list(model['intercept'])
    for feature in features:
        weight = model['weights'].get(feature, (0, 0, 0))
        z = [a + b for a, b in zip(z, weight)]
    top = max(z)
    q = [math.exp(x - top) for x in z]
    return [x / sum(q) for x in q]


def loss(rows, arm):
    return sum(-math.log2(row['p'][arm][row['event']['y']]) for row in rows) / len(rows)


def conditional(rows, arm):
    positive = [r for r in rows if r['event']['y']]
    return sum(-math.log2(r['p'][arm][r['event']['y']] /
                          (r['p'][arm][1] + r['p'][arm][2])) for r in positive) / len(positive)


def main():
    lock = read(HERE / 'INPUT_LOCK.json')['files']
    for name, expected in lock.items():
        assert digest(ROOT / name) == expected, name
    selection = read(HERE / 'SELECTION.json')
    with zipfile.ZipFile(selection['source_archive']) as z:
        for split, meta in selection['members'].items():
            info = z.getinfo(meta['member'])
            assert info.file_size == meta['bytes'] and info.CRC == meta['crc32']
    pairs = read(ROOT / '_glim_relation_family_b_20260929' / 'MODEL_LOCK.json')['selected_pairs']
    family = {marker: i for i, row in enumerate(pairs) for marker in row}
    train_rows, eval_rows = lines(HERE / 'TRAIN.jsonl'), lines(HERE / 'EVAL.jsonl')
    train, train_stats = reconstruct(train_rows, family)
    test, eval_stats = reconstruct(eval_rows, family)
    assert train == read(HERE / 'TRAIN_EVENTS.json')
    assert test == read(HERE / 'EVAL_EVENTS.json')
    assert digest(HERE / 'MODELS.json') == read(HERE / 'MODEL_LOCK.json')['models_sha256']
    result = read(HERE / 'RESULT.json')
    assert result['train'] == train_stats and result['eval'] == eval_stats
    models = read(HERE / 'MODELS.json')
    saved = read(HERE / 'PREDICTIONS.json')
    assert len(saved) == len(test)
    train_text = ''.join(row['text'] for row in train_rows)
    max_delta = max_sum_error = 0.0
    for event, row in zip(test, saved):
        assert row['event'] == event
        assert row['strict'] == (event['a']['root'] not in train_text and
                                 event['b']['root'] not in train_text)
        for arm in ('RECENCY', 'UNBOUND', 'BOUND', 'SWAPPED'):
            source = 'BOUND' if arm == 'SWAPPED' else arm
            p = probability(models[source], keys(event, source, arm == 'SWAPPED'))
            max_delta = max(max_delta, max(abs(a-b) for a, b in zip(p, row['p'][arm])))
            max_sum_error = max(max_sum_error, abs(sum(row['p'][arm]) - 1))
    assert max_delta < 1e-12 and max_sum_error < 1e-12
    strict = [row for row in saved if row['strict']]
    positives = [row for row in strict if row['event']['y']]
    assert len(strict) == result['strict_events'] and len(positives) == result['strict_positive']
    if strict and positives:
        for arm in ('RECENCY', 'UNBOUND', 'BOUND', 'SWAPPED'):
            assert abs(loss(strict, arm) - result['strict_loss_bits'][arm]) < 1e-12
            assert abs(conditional(strict, arm) -
                       result['strict_positive_conditional_bits'][arm]) < 1e-12
    output = dict(status='PASS', training_events_checked=len(train),
                  evaluation_events_checked=len(test), predictions_checked=len(saved),
                  max_probability_error=max_delta, max_normalization_error=max_sum_error,
                  strict_events=len(strict), strict_positive=len(positives))
    with (HERE / 'INDEPENDENT_AUDIT.json').open('x', encoding='utf8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(json.dumps(output, ensure_ascii=False))


if __name__ == '__main__':
    main()
