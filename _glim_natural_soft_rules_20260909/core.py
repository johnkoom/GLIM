"""Small count-based conditional-bit predictor. No IO or runs on import."""
import math
import random
import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import glim_encoder as g

N = 11172
EOS = 0x110000
U = 0x110000 - 0x800 + 1  # Every Unicode scalar plus a separate EOS.
SCALES = (.5, 1., 2.)
MIXES = (0., .0625, .125, .25, .5, 1.)
NAMES = ('BASE', 'TOKEN', 'TRUE58', 'JAMO15', 'ID14', 'SHUFFLE58', 'TRUE58_NO_RELATION')


def hangul(c):
    return 0xAC00 <= c <= 0xD7A3


def kind(c):
    return 0 if c < 0 else 1 if chr(c).isspace() else 2 if hangul(c) else 3


def events(rows):
    for r in rows:
        older = prev = -1
        for y in [*map(ord, r['text']), EOS]:
            yield kind(prev)*4+kind(older), prev, y, r['document_id']
            older, prev = prev, y


def lse(values):
    values = list(values)
    m = max(values)
    if m == -math.inf: return m
    return m + math.log(sum(math.exp(v-m) for v in values))


def onebits(x):
    while x:
        low = x & -x
        yield low.bit_length()-1
        x ^= low


class Codec:
    def __init__(self, name):
        self.name = name
        self.width = 14 if name == 'ID14' else 15 if name == 'JAMO15' else 58
        self.permutation = self.inverse = None
        if name == 'SHUFFLE58':
            self.permutation = list(range(N))
            random.Random(96094).shuffle(self.permutation)
            self.inverse = [0]*N
            for i,j in enumerate(self.permutation): self.inverse[j] = i
        if self.width == 58:
            self.parts = []
            for letters,slot,getter in ((g.CHOSUNG_LIST,16,g.get_consonant_bits),
                (g.JUNGSUNG_LIST,10,g.get_vowel_bits),(g.JONGSUNG_LIST,18,g.get_consonant_bits)):
                values = []
                for letter in letters:
                    s = getter(letter) if letter else ''
                    values.append((len(s)<<slot) | ((int(s,2)<<(slot-len(s))) if s else 0))
                self.parts.append(values)
            self.shifts = (37,23,0)
        elif self.width == 15:
            self.parts = [list(range(n)) for n in (19,21,28)]
            self.shifts = (10,5,0)
        else:
            self.parts, self.shifts = [], []
        self.features = [[tuple(bit+shift for bit in onebits(v)) for v in values]
                         for values,shift in zip(self.parts,self.shifts)]

    def roles(self, i):
        if self.permutation is not None: i = self.permutation[i]
        return i//588, i//28%21, i%28

    def encode(self, i):
        assert 0 <= i < N
        if self.width == 14: return i
        return sum(self.parts[k][r]<<self.shifts[k] for k,r in enumerate(self.roles(i)))

    def decode(self, code):
        if self.width == 14: return code if 0 <= code < N else None
        fields = ((code>>37, code>>23&16383, code&8388607) if self.width==58
                  else (code>>10,code>>5&31,code&31))
        try: r = [values.index(v) for values,v in zip(self.parts,fields)]
        except ValueError: return None
        i = r[0]*588+r[1]*28+r[2]
        return self.inverse[i] if self.inverse is not None else i

    def payload(self):
        data = (b''.join(struct.pack('<I',v) for p in self.parts for v in p)
                if self.width == 58 else b'')
        if self.permutation is not None:
            data += struct.pack('<'+str(N)+'H',*self.permutation)
            data += struct.pack('<'+str(N)+'H',*self.inverse)
        return data

    def normalizer(self, logits):
        if self.width != 14:
            weights = [[sum(logits[b] for b in bits) for bits in field] for field in self.features]
            return sum(lse(field) for field in weights), weights
        # Exact weighted binary digit DP for codes <= N-1, including leading zeros.
        loose, tight = -math.inf, 0.
        for b in range(13,-1,-1):
            new_loose = loose + lse((0.,logits[b]))
            if (N-1)>>b&1:
                new_loose = lse((new_loose,tight))
                tight += logits[b]
            loose = new_loose
        return lse((loose,tight)), None


class Base:
    def __init__(self):
        self.count = Counter()
        self.groups = [Counter() for _ in range(16)]
        self.n = 0
        self.ng = [0]*16
        self.h = 0
        self.hg = [0]*16

    def observe(self, group, y):
        self.count[y] += 1
        self.groups[group][y] += 1
        self.n += 1
        self.ng[group] += 1
        self.h += hangul(y)
        self.hg[group] += hangul(y)

    def prob(self, group, y):
        global_p = (self.count[y]+1/U)/(self.n+1)
        return (self.groups[group][y]+64*global_p)/(self.ng[group]+64)

    def hmass(self, group):
        global_h = (self.h+N/U)/(self.n+1)
        return (self.hg[group]+64*global_h)/(self.ng[group]+64)

    def state(self):
        return dict(count=dict(self.count), groups=[dict(c) for c in self.groups],
                    n=self.n, ng=self.ng, h=self.h, hg=self.hg)


class BitRules:
    def __init__(self, name):
        self.name = name
        self.codec = Codec(name)
        self.relation = name != 'TRUE58_NO_RELATION'
        self.counts = [[[0]*4 for _ in range(self.codec.width)] for _ in range(4)]

    def observe(self, group, x, y):
        a, b = self.codec.encode(x), self.codec.encode(y)
        for i,row in enumerate(self.counts[group]):
            row[2*((a>>i&1) if self.relation else 0)+(b>>i&1)] += 1

    def logits(self, group, x, scale):
        code = self.codec.encode(x)
        result = []
        for b,row in enumerate(self.counts[group]):
            start = 2*(code>>b&1) if self.relation else 0
            result.append(scale*math.log((row[start+1]+.5)/(row[start]+.5)))
        return result

    def prob(self, group, x, y, scale):
        odds = self.logits(group,x,scale)
        z,fields = self.codec.normalizer(odds)
        score = (sum(odds[b] for b in onebits(y)) if fields is None else
                 sum(fields[k][v] for k,v in enumerate(self.codec.roles(y))))
        p = math.exp(score-z)
        assert 0 < p <= 1+1e-12
        return min(p,1.)

    def state(self):
        return dict(name=self.name, width=self.codec.width, relation=self.relation, counts=self.counts)


class Token:
    def __init__(self):
        self.rows = {}
        self.n = Counter()

    def observe(self, group, x, y):
        key = group,x
        self.rows.setdefault(key,Counter())[y] += 1
        self.n[key] += 1

    def prob(self, group, x, y, base_h):
        key = group,x
        row = self.rows.get(key,{})
        return (row.get(y,0)+16*base_h)/(self.n[key]+16)

    def state(self):
        return [dict(group=k[0],x=k[1],n=self.n[k],counts=dict(v)) for k,v in sorted(self.rows.items())]


def predict(base, model, name, setting, event, force=False):
    group, prev, y, _ = event
    b = base.prob(group,y)
    if name == 'BASE' or not hangul(prev) or not hangul(y): return b
    mix = 1. if force else setting['mixes'][group%4]
    if mix == 0: return b
    h = base.hmass(group)
    x_id,y_id = prev-0xAC00,y-0xAC00
    q = (model.prob(group%4,x_id,y_id,b/h) if name=='TOKEN'
         else model.prob(group%4,x_id,y_id,setting['scale']))
    return (1-mix)*b+mix*h*q
