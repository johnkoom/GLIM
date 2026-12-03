"""Whole-symbol lexical and fixed conditional Han controls, independently fit."""
from collections import Counter
import math
from core import Parent, START, advance, parent_keys, ALPHABET, valid_symbol


class FixedConditional:
    """B114 fixed half mixture, Unicode group implementation.

    Source/target identities use the same reversible Hangul C/V/T partitions;
    this implementation needs independent agreement verification before use.
    """
    def __init__(self, documents, tau=64):
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError('POSITIVE_TAU')
        self.parent, self.tau = Parent(documents), tau
        self.counts = [Counter() for _ in range(28)]
        for _, ys in documents:
            history = (START, START, (), ())
            for y in ys:
                if history[2] and 0xAC00 <= history[1] <= 0xD7A3 and 0xAC00 <= y <= 0xD7A3:
                    self.counts[(history[1] - 0xAC00) % 28][y] += 1
                history = advance(history, y)
        self._compile()

    @classmethod
    def from_snapshot(cls, parent, counts, tau):
        result = cls.__new__(cls)
        result.parent, result.counts, result.tau = parent, counts, tau
        if not math.isfinite(tau) or tau <= 0 or len(counts) != 28:
            raise ValueError('FROZEN_CONDITIONAL_CONFIGURATION')
        if any(not 0xAC00 <= y <= 0xD7A3 for c in counts for y in c):
            raise ValueError('FROZEN_CONDITIONAL_TARGET')
        result._compile()
        return result

    def _compile(self):
        self.cs, self.cvs, self.ns = [], [], []
        for counts in self.counts:
            cs, cvs = Counter(), Counter()
            for y, n in counts.items():
                index = y - 0xAC00
                c, v = index // 588, index // 28 % 21
                cs[c] += n
                cvs[c, v] += n
            self.cs.append(cs)
            self.cvs.append(cvs)
            self.ns.append(sum(counts.values()))
        self.marginal_tables = {}
        for key, counts in self.parent.tables.items():
            cs, cvs, nh = Counter(), Counter(), 0
            for y, n in counts.items():
                if 0xAC00 <= y <= 0xD7A3:
                    index = y - 0xAC00
                    c, v = index // 588, index // 28 % 21
                    cs[c] += n
                    cvs[c, v] += n
                    nh += n
            self.marginal_tables[key] = nh, cs, cvs

    def probability(self, history, y):
        p = self.parent.probability(history, y)
        if not valid_symbol(y) or not 0xAC00 <= y <= 0xD7A3:
            return p
        if not history[2] or not 0xAC00 <= history[1] <= 0xD7A3:
            return p
        source = (history[1] - 0xAC00) % 28
        if not self.ns[source]:
            return p
        index = y - 0xAC00
        c, v = index // 588, index // 28 % 21
        mh, mc, mcv = 11172 / ALPHABET, 588 / ALPHABET, 28 / ALPHABET
        for name, key in parent_keys(history):
            nh, cs, cvs = self.marginal_tables.get((name, key), (0, {}, {}))
            alpha = self.parent.alphas[name]
            den = self.parent.totals.get((name, key), 0) + alpha
            mh = (nh + alpha * mh) / den
            mc = (cs.get(c, 0) + alpha * mc) / den
            mcv = (cvs.get((c, v), 0) + alpha * mcv) / den
        nc = self.cs[source][c]
        ncv = self.cvs[source][c, v]
        pc = (nc + self.tau * mc / mh) / (self.ns[source] + self.tau)
        pv = (ncv + self.tau * mcv / mc) / (nc + self.tau)
        pt = (self.counts[source].get(y, 0) + self.tau * p / mcv) / (ncv + self.tau)
        return .5 * p + .5 * mh * pc * pv * pt
