"""Synthetic counterexamples only. Not a natural-language corpus."""
import core as c


def fixtures():
    result = {}
    source_a = ['가', '나', '거', '너']
    source_b = ['기', '니', '그', '느']
    context_a = ['고', '노', '구', '누']
    context_b = ['개', '내', '게', '네']
    for name in ('POSITIVE', 'CONFLICT'):
        splits = []
        for testing in (False, True):
            records = []
            sources = source_b if testing else source_a
            contexts = context_b if testing and name == 'POSITIVE' else context_a
            for ci, context in enumerate(contexts):
                for source in sources:
                    x, z = ord(context)-0xac00, ord(source)-0xac00
                    equal = x//588 == z//588
                    flip = name == 'CONFLICT' and x//28 % 21 == 13
                    target = '다' if equal != flip else '라'
                    for boundary in (32, 10):
                        records.append(dict(doc=(100 if testing else 0)+ci, context=context,
                                            source=source, target=target, boundary=boundary))
            assert len(records) == 32
            splits.append(records)
        result[name] = dict(FIT=splits[0], PROBE=splits[1])
    # Every input cell has exactly the same entire successor/boundary histogram.
    splits = []
    for testing in (False, True):
        rs = []
        for ci, context in enumerate(['구', '누'] if testing else ['고', '노']):
            for source in (['거', '너'] if testing else ['가', '나']):
                for target in ('다', '라'):
                    for boundary in (32, 10):
                        for repeat in range(2):
                            rs.append(dict(doc=(100 if testing else 0)+ci, context=context,
                                           source=source, target=target, boundary=boundary))
        assert len(rs) == 32
        splits.append(rs)
    result['NEGATIVE'] = dict(FIT=splits[0], PROBE=splits[1])
    return result


UNIVERSE = [('다', 32), ('다', 10), ('라', 32), ('라', 10), ('밖', c.EOS), ('', c.EOS)]


def parent(y, h):
    return 1/len(UNIVERSE) if y in [c.atom(w, b) for w, b in UNIVERSE] else 0.
