"""Same frozen full-symbol LM, three reversible nonembedding key encodings."""
from collections import Counter
import marshal
import zlib

EOS, START = 0x110000, 0x110001
M = 0x110000 - 0x800 + 1
LAYERS = (('U', 1), ('c1', 16), ('c2', 16), ('u', 32), ('RECENT', 32))
ALPHAS = dict(LAYERS)


class Encoding:
    def __init__(self, kind, codes=None):
        self.kind = kind
        if kind == 'GLIM':
            if len(codes) != 11172 or len(set(codes)) != 11172 or any(not 0 <= x < 1 << 58 for x in codes):
                raise ValueError('PHYSICAL_CODEC')
            self.table = tuple(codes)
            self.components = (tuple(codes[c * 588] >> 37 for c in range(19)),
                               tuple(codes[v * 28] >> 23 & ((1 << 14) - 1) for v in range(21)),
                               tuple(codes[t] & ((1 << 23) - 1) for t in range(28)))
            cs, vs, ts = self.components
            if any(code != (cs[i // 588] << 37 | vs[i // 28 % 21] << 23 | ts[i % 28])
                   for i, code in enumerate(codes)):
                raise ValueError('INDEPENDENT_PHYSICAL_FIELDS_REQUIRED')
        elif kind == 'PACKED_JAMO':
            self.table = tuple((i // 588 << 10) | (i // 28 % 21 << 5) | (i % 28) for i in range(11172))
        elif kind == 'INTEGER':
            self.table = tuple(range(11172))
        else:
            raise ValueError('ENCODING')

    def encode(self, y):
        # Han is nonnegative. Other Unicode scalars and sentinels are negative.
        return self.table[y - 0xAC00] if 0xAC00 <= y <= 0xD7A3 else -y - 1

    def fields(self, code):
        if code < 0:
            raise ValueError('NONHAN_FIELDS')
        if self.kind == 'GLIM':
            return code >> 37, code >> 23 & ((1 << 14) - 1), code & ((1 << 23) - 1)
        if self.kind == 'PACKED_JAMO':
            return code >> 10, code >> 5 & 31, code & 31
        return code // 588, code // 28 % 21, code % 28

    def keys(self, history):
        older, last, prefix, words = history
        keys = [('U', ()), ('c1', (last,)), ('c2', (older, last))]
        if len(words) >= 2 and len(prefix) <= 4 and all(x >= 0 for x in prefix):
            keys += [('u', prefix), ('RECENT', (words[-1], prefix))]
        return keys

    def advance(self, history, value):
        older, last, prefix, words = history
        if value == self.encode(EOS):
            return last, value, (), words
        if value < 0 and chr(-value - 1).isspace():
            return last, value, (), words[-1:] + (prefix,)
        return last, value, prefix + (value,), words


def convert_key(value, encoding):
    if isinstance(value, (tuple, list)):
        return tuple(convert_key(v, encoding) for v in value)
    return encoding.encode(value)


class FrozenLM:
    def __init__(self, encoding, parent_rows, source_rows, tau=64):
        self.encoding, self.tau = encoding, tau
        self.parent = {}
        for name, key, rows in parent_rows:
            counts = dict(rows)
            self.parent[name, key] = counts, sum(counts.values())
        self.sources = dict(source_rows)
        self.c, self.cv, self.n = {}, {}, {}
        for source, counts in self.sources.items():
            cs, cvs = Counter(), Counter()
            for glyph, n in counts.items():
                first, middle, _ = encoding.fields(glyph)
                cs[first] += n
                cvs[first, middle] += n
            self.c[source], self.cv[source], self.n[source] = cs, cvs, sum(counts.values())
        self.parent_marginals = {}
        for key, (counts, _) in self.parent.items():
            cs, cvs, han = Counter(), Counter(), 0
            for glyph, n in counts.items():
                if glyph >= 0:
                    first, middle, _ = encoding.fields(glyph)
                    cs[first] += n
                    cvs[first, middle] += n
                    han += n
            self.parent_marginals[key] = han, cs, cvs

    @classmethod
    def compile(cls, frozen, encoding):
        parent = []
        for name, key, counts in frozen['parent']:
            parent.append((name, convert_key(key, encoding),
                           tuple((encoding.encode(y), n) for y, n in counts)))
        sources = []
        for source, rows in enumerate(frozen['conditional_counts']):
            source_key = encoding.fields(encoding.encode(0xAC00 + source))[2]
            sources.append((source_key, dict((encoding.encode(y), n) for y, n in rows)))
        return cls(encoding, parent, sources, frozen['tau'])

    def probability(self, history, y):
        keys = self.encoding.keys(history)
        p = 1 / M
        for name, key in keys:
            counts, total = self.parent.get((name, key), ({}, 0))
            alpha = ALPHAS[name]
            p = (counts.get(y, 0) + alpha * p) / (total + alpha)
        if y < 0 or not history[2] or history[1] < 0:
            return p
        source = self.encoding.fields(history[1])[2]
        if not self.n[source]:
            return p
        first, middle, _ = self.encoding.fields(y)
        mh, mc, mcv = 11172 / M, 588 / M, 28 / M
        for name, key in keys:
            han, cs, cvs = self.parent_marginals.get((name, key), (0, {}, {}))
            _, total = self.parent.get((name, key), ({}, 0))
            alpha = ALPHAS[name]
            den = total + alpha
            mh = (han + alpha * mh) / den
            mc = (cs.get(first, 0) + alpha * mc) / den
            mcv = (cvs.get((first, middle), 0) + alpha * mcv) / den
        nc, ncv = self.c[source][first], self.cv[source][first, middle]
        pc = (nc + self.tau * mc / mh) / (self.n[source] + self.tau)
        pv = (ncv + self.tau * mcv / mc) / (nc + self.tau)
        pt = (self.sources[source].get(y, 0) + self.tau * p / mcv) / (ncv + self.tau)
        return .5 * p + .5 * mh * pc * pv * pt

    def encode_documents(self, docs):
        return [(name, tuple(self.encoding.encode(y) for y in ys)) for name, ys in docs]

    def predict(self, docs, check=lambda: None):
        result = []
        start = self.encoding.encode(START)
        for name, values in docs:
            history = (start, start, (), ())
            ps = []
            for i, value in enumerate(values):
                if i % 256 == 0:
                    check()
                ps.append(self.probability(history, value))
                history = self.encoding.advance(history, value)
            result.append((name, ps))
        check()
        return result

    def serialize(self):
        parent = [(name, key, tuple(counts.items())) for (name, key), (counts, _) in self.parent.items()]
        payload = (self.encoding.kind, self.encoding.components if self.encoding.kind == 'GLIM' else None, parent,
                   tuple((s, tuple(c.items())) for s, c in self.sources.items()), self.tau)
        return zlib.compress(marshal.dumps(payload, 4), 6)

    @classmethod
    def reload(cls, data):
        # Only locally produced, hash-checked primitive snapshots are loaded.
        kind, components, parent, sources, tau = marshal.loads(zlib.decompress(data))
        if kind == 'GLIM':
            cs, vs, ts = components
            codes = [(cs[i // 588] << 37) | (vs[i // 28 % 21] << 23) | ts[i % 28]
                     for i in range(11172)]
            encoding = Encoding(kind, codes)
        else:
            encoding = Encoding(kind)
        return cls(encoding, parent, [(s, dict(c)) for s, c in sources], tau)
