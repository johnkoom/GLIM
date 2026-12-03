"""Prepared structural input predicates. No model training or corpus I/O."""
HAN_START=0xAC00
HAN_END=0xD7A3
EOS=0x110000

class GlyphBits:
    def __init__(self,book,representation,permutation=None):
        assert representation in ('TRUE','JAMO','SHUFFLE','TOKEN')
        self.book=book;self.kind=representation;self.permutation=permutation
        self.payload_width=58 if representation in ('TRUE','SHUFFLE') else 15 if representation=='JAMO' else 14
        self.width=self.payload_width+2
        if representation=='SHUFFLE':
            assert permutation is not None and sorted(permutation)==list(range(11172))

    def encode_observed(self,y):
        assert 0<=y<=EOS
        if HAN_START<=y<=HAN_END:
            z=y-HAN_START
            if self.kind=='SHUFFLE':z=self.permutation[z]
            if self.kind in ('TRUE','SHUFFLE'):
                value=(self.book['cho_values'][z//588]<<37)|(self.book['jung_values'][z//28%21]<<23)|self.book['jong_values'][z%28]
            elif self.kind=='JAMO':value=(z//588<<10)|(z//28%21<<5)|(z%28)
            else:value=z
            return value|(1<<self.payload_width)
        return (1<<(self.payload_width+1)) if y!=EOS and chr(y).isspace() else 0

    def field_position(self,bit):
        if bit>=self.payload_width:return 'HAN' if bit==self.payload_width else 'SPACE'
        if self.kind in ('TRUE','SHUFFLE'):return 'T' if bit<23 else 'V' if bit<37 else 'C'
        if self.kind=='JAMO':return 'T' if bit<5 else 'V' if bit<10 else 'C'
        return 'ORDINAL'
