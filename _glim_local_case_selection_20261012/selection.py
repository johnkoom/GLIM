"""Completed local cases only; no next-target argument, training or corpus I/O."""
from collections import deque

class CaseIndex:
    def __init__(self, capacity=256, pair_cap=4096, length_cap=32, retrieval_cap=8):
        self.capacity=capacity; self.pair_cap=pair_cap
        self.length_cap=length_cap; self.retrieval_cap=retrieval_cap
        self.cases=deque(); self.pending=''; self.current=[]
        self.pairs=0; self.serial=0

    @staticmethod
    def skeleton(text):
        # Coalesce Han runs; retain every observed non-Han literal.
        out=[]; in_han=False
        for ch in text:
            if 0xAC00<=ord(ch)<=0xD7A3:
                if not in_han: out.append(('HAN',))
                in_han=True
            else:
                out.append(('LITERAL',ch)); in_han=False
        return tuple(out)

    def _finish_chunk(self, chunk, document):
        self.current.append(chunk)
        if len(self.current)>2: self.current.pop(0)
        if len(self.current)<2: return []
        case=''.join(self.current)
        if len(case)>self.length_cap: return []
        shape=self.skeleton(case)
        # Candidate selection sees completed cases, never a held-out next target.
        compatible=[row for row in self.cases
                    if row['document']!=document and row['shape']==shape]
        compatible.sort(key=lambda row:(abs(len(row['text'])-len(case)),-row['serial']))
        selected=compatible[:self.retrieval_cap]
        if self.pairs+len(selected)>self.pair_cap:
            raise RuntimeError('PAIR_CAP')
        self.pairs+=len(selected)
        pairs=[(row['text'],case) for row in selected]
        self.cases.append({'text':case,'document':document,
                           'shape':shape,'serial':self.serial})
        self.serial+=1
        if len(self.cases)>self.capacity: self.cases.popleft()
        return pairs

    def observe(self, symbol, document):
        # Must be called AFTER scoring symbol. None is document EOS only.
        if symbol is None:
            pairs=self._finish_chunk(self.pending,document) if self.pending else []
            self.pending=''; self.current=[]
            return pairs
        if len(symbol)!=1 or 0xD800<=ord(symbol)<=0xDFFF:
            raise ValueError('illegal scalar')
        self.pending+=symbol
        if symbol.isspace():
            chunk=self.pending; self.pending=''
            return self._finish_chunk(chunk,document)
        if len(self.pending)>self.length_cap:
            # Oversize raw span is retained until boundary but never compared.
            # Enforce a bound instead of quietly growing a memory reservoir.
            raise RuntimeError('LOCAL_SPAN_CAP')
        return []

    def snapshot(self):
        return {'cases':list(self.cases),'pending':self.pending,
                'current':list(self.current),'pairs':self.pairs,'serial':self.serial}
