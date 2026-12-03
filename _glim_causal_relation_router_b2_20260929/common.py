"""Causal prefix events and fixed, normalized B-2 distributions."""
import collections
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from glim_encoder import encode_syllable, decompose_syllable  # noqa: E402

TAU = 8.0
JONG_SLICE = slice(35, 40)
SHUFFLE_SEED = 20260929


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               separators=(',', ':')), encoding='utf8')


def unicode_jong(char):
    assert '가' <= char <= '힣'
    return int((ord(char)-0xAC00) % 28 != 0)


def glim_jong(char):
    bits = encode_syllable(char)
    assert bits is not None and len(bits) == 58
    return int(int(bits[JONG_SLICE], 2) > 0)


def shuffle_map():
    p = list(range(11172))
    random.Random(SHUFFLE_SEED).shuffle(p)
    return p


def classes(b1):
    family_order = [a+'|'+b for a,b in [p['suffixes'] for p in b1['pairs']]]
    suffix_to_family = {}
    for fam in family_order:
        for s in b1['models'][fam]['suffixes']:
            assert s not in suffix_to_family
            suffix_to_family[s] = fam
    label_order = ['STOP', 'OTHER'] + ['R:'+s for fam in family_order
                                      for s in b1['models'][fam]['suffixes']]
    assert len(label_order) == 10
    return family_order, suffix_to_family, label_order


def event_features(root, seen_count, previous, suffix_to_family):
    j = unicode_jong(root[-1])
    length = str(min(len(root), 4))
    rep = '1' if seen_count == 1 else '2+'
    gate = '|'.join((length, rep, str(j)))
    if previous is None:
        family = 'START'
    else:
        family = str(unicode_jong(previous[-1])) + '|' + \
                 str(int(previous[-1] in suffix_to_family))
    return {'gate': gate, 'family_context': family,
            'last_syllable': root[-1], 'root_jong': str(j)}


def extract_events(raw_path, occurrence_path, b1, limit):
    lines = [json.loads(x) for x in raw_path.read_text(encoding='utf8').splitlines()]
    assert len({x['document_id'] for x in lines}) <= 68
    assert sum(len(x['text']) for x in lines) <= 100000
    occurrences = read(occurrence_path)
    by_para = collections.defaultdict(list)
    for x in occurrences:
        by_para[(x['document_id'], x['paragraph_id'])].append(x)
    families, suffix_to_family, labels = classes(b1)
    seen = collections.defaultdict(collections.Counter)
    previous = {}
    events = []
    ordinal = collections.Counter()
    used_occurrences = 0
    for line in lines:
        doc, pid = line['document_id'], line['paragraph_id']
        items = sorted(by_para.pop((doc,pid), []), key=lambda x:x['start'])
        for item in items:
            word = item['word']
            assert line['text'][item['start']:item['end']] == word
            used_occurrences += 1
            for n in range(2, len(word)+1):
                root = word[:n]
                prior = seen[doc][root]
                if not prior:
                    continue
                if n == len(word):
                    label = 'STOP'
                elif n+1 == len(word) and word[-1] in suffix_to_family:
                    label = 'R:'+word[-1]
                else:
                    label = 'OTHER'
                f = event_features(root, prior, previous.get(doc), suffix_to_family)
                events.append({'document_id':doc, 'paragraph_id':pid,
                               'start':item['start'], 'end':item['end'],
                               'word':word, 'root':root, 'label':label,
                               'prior_count':prior, 'previous':previous.get(doc),
                               'ordinal_in_document':ordinal[doc], 'features':f})
                assert len(events) <= limit
            seen[doc][word] += 1
            previous[doc] = word
            ordinal[doc] += 1
    assert not by_para, 'Occurrence missing a source paragraph'
    assert used_occurrences == len(occurrences)
    return events, {'documents':len({x['document_id'] for x in lines}),
                    'raw_characters':sum(len(x['text']) for x in lines),
                    'eligible_words':len(occurrences), 'event_count':len(events)}


def count_table(events, key, labels):
    table = {}
    for e in events:
        f = e['features'][key] if key else e['root']
        row = table.setdefault(f, {label:0 for label in labels})
        row[e['label']] += 1
    return table


def prior_prob(counter, labels):
    den = sum(counter.get(x,0) for x in labels) + len(labels)
    return {x:(counter.get(x,0)+1)/den for x in labels}


def smooth_prob(table, key, base, labels):
    row = table.get(key, {})
    den = sum(row.get(x,0) for x in labels) + TAU
    return {x:(row.get(x,0)+TAU*base[x])/den for x in labels}


def variant_probs(b1, family, root, which, perm):
    m = b1['models'][family]
    char = root[-1]
    if which == 'NO_STRUCT':
        table, feature = 'majority', '*'
    elif which == 'TRUE' or which == 'NO_CONTEXT':
        table, feature = 'glim58_jong', str(glim_jong(char))
    elif which == 'JAMO':
        table, feature = 'jamo_jong', str(int(bool(decompose_syllable(char)[2])))
    elif which == 'UNICODE':
        table, feature = 'unicode_jong', str(unicode_jong(char))
    elif which == 'SHUFFLE':
        mapped = chr(0xAC00 + perm[ord(char)-0xAC00])
        table, feature = 'shuffle_jong', str(glim_jong(mapped))
    else:
        raise ValueError(which)
    counts = m['tables'][table].get(feature, m['tables']['majority']['*'])
    p0 = (counts[0]+1)/(sum(counts)+2)
    return {m['suffixes'][0]:p0, m['suffixes'][1]:1-p0}


def fit_router(events, b1):
    families, suffix_to_family, labels = classes(b1)
    routes = ['STOP','REL','OTHER']
    route_global = collections.Counter()
    family_global = collections.Counter()
    route_table = {}
    family_table = {}
    flat_gate = count_table(events,'gate',labels)
    flat_last = count_table(events,'last_syllable',labels)
    prefix_token = count_table(events,None,labels)
    global_labels = collections.Counter(e['label'] for e in events)
    for e in events:
        r = 'REL' if e['label'].startswith('R:') else e['label']
        route_global[r] += 1
        row = route_table.setdefault(e['features']['gate'], collections.Counter())
        row[r] += 1
        if r == 'REL':
            f = suffix_to_family[e['label'][2:]]
            family_global[f] += 1
            family_table.setdefault(e['features']['family_context'],collections.Counter())[f] += 1
    return {'families':families, 'labels':labels, 'routes':routes,
            'route_global':dict(route_global),
            'family_global':dict(family_global),
            'global_labels':dict(global_labels),
            'route_table':{k:dict(v) for k,v in route_table.items()},
            'family_table':{k:dict(v) for k,v in family_table.items()},
            'flat_gate':flat_gate, 'flat_last':flat_last,
            'prefix_token':prefix_token, 'train_events':len(events)}


def distribution(model, b1, event, name, perm):
    labels = model['labels']
    base = prior_prob(model['global_labels'],labels)
    if name == 'GLOBAL':
        result = base
    elif name in ('PREFIX_TOKEN','FLAT_GATE','FLAT_LAST_SYLLABLE'):
        table_name, key = {
            'PREFIX_TOKEN':('prefix_token', event['root']),
            'FLAT_GATE':('flat_gate',event['features']['gate']),
            'FLAT_LAST_SYLLABLE':('flat_last',event['features']['last_syllable']),
        }[name]
        result = smooth_prob(model[table_name], key, base, labels)
    else:
        rp0 = prior_prob(model['route_global'],model['routes'])
        rp = smooth_prob(model['route_table'],event['features']['gate'],rp0,model['routes'])
        fp0 = prior_prob(model['family_global'],model['families'])
        fp = fp0 if name == 'NO_CONTEXT' else smooth_prob(
            model['family_table'],event['features']['family_context'],fp0,model['families'])
        result = {'STOP':rp['STOP'], 'OTHER':rp['OTHER']}
        for family in model['families']:
            vp = variant_probs(b1,family,event['root'],name,perm)
            for suffix,p in vp.items():
                result['R:'+suffix] = rp['REL']*fp[family]*p
    assert set(result) == set(labels)
    assert all(math.isfinite(x) and x>0 for x in result.values())
    assert abs(sum(result.values())-1) < 1e-12
    return result
