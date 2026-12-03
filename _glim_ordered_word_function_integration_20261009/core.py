"""Prepared glyph-driven composition of two-bit Boolean function tables.

Each map encodes f(0) in bit0 and f(1) in bit1. No corpus access or fits.
The actual streaming state has three two-bit maps plus validity flags, not
just the four output classes. Boundaries and C-output eligibility are inherited.
"""
IDENTITY=2
SUMMARIES=('ORDERED','LAST','OR','XOR','LENGTH_PARITY')
PROJECTIONS=('COMPOSE','SOURCE','CONTEXT','PAIR','VALID_CONST')
CLASS_COUNTS={'COMPOSE':4,'SOURCE':4,'CONTEXT':4,'PAIR':16,'VALID_CONST':1}

def compose(later,earlier):
    """Truth table of later(earlier(q)); integer shifts/AND/OR only."""
    assert 0<=later<4 and 0<=earlier<4
    return ((later>>(earlier&1))&1)|(((later>>((earlier>>1)&1))&1)<<1)

class WordFunctions:
    def __init__(self,payload_width,first,second,summary='ORDERED',projection='COMPOSE'):
        assert 0<=first<payload_width and 0<=second<payload_width
        assert summary in SUMMARIES and projection in PROJECTIONS
        self.width=payload_width;self.first=first;self.second=second
        self.summary=summary;self.projection=projection
        self.older=None;self.source=None;self.reset_pending()

    def reset_pending(self):
        self.pending=IDENTITY if self.summary in ('ORDERED','LENGTH_PARITY') else 0
        self.started=False;self.valid=True

    def prediction_class(self):
        if self.older is None or self.source is None:return None
        if self.projection=='VALID_CONST':return 0
        if self.projection=='SOURCE':return self.source
        if self.projection=='CONTEXT':return self.older
        if self.projection=='PAIR':return 4*self.older+self.source
        return compose(self.source,self.older)

    def observe(self,code,is_eos=False):
        assert isinstance(code,int) and 0<=code<(1<<(self.width+2))
        if is_eos:
            # Inherited EOS clears unfinished prefix without committing a word.
            self.reset_pending();return
        han=(code>>self.width)&1;space=(code>>(self.width+1))&1
        assert not (han and space)
        if space:
            self.older,self.source=self.source,self.pending if self.started and self.valid else None
            # Empty words are retained as invalid, matching repeated whitespace.
            self.reset_pending();return
        self.started=True
        if not han:self.valid=False;return
        glyph=((code>>self.first)&1)|(((code>>self.second)&1)<<1)
        if self.summary=='ORDERED':self.pending=compose(glyph,self.pending)
        elif self.summary=='LENGTH_PARITY':self.pending=compose(1,self.pending)
        elif self.summary=='LAST':self.pending=glyph
        elif self.summary=='OR':self.pending|=glyph
        else:self.pending^=glyph

def walk(documents,descriptor):
    """Prediction-time classes; observed current glyph is consumed afterwards."""
    visits=[]
    for document in documents:
        state=WordFunctions(**descriptor);classes=[]
        for row in document:
            classes.append(state.prediction_class())
            state.observe(row['observed_code'],row['y']==0x110000)
        visits.append(classes)
    return visits

def grouped_counts(documents,visits,classes):
    by_doc=[[[0]*19 for _ in range(classes)] for _ in documents]
    for d,(document,groups) in enumerate(zip(documents,visits)):
        assert len(document)==len(groups)
        for row,q in zip(document,groups):
            c=row.get('c',-1)
            if c>=0 and q is not None:
                assert c<19 and 0<=q<classes;by_doc[d][q][c]+=1
    totals=[[sum(doc[q][c] for doc in by_doc) for c in range(19)] for q in range(classes)]
    return totals,by_doc

def probability(row,hist):
    if hist is None or row.get('c',-1)<0 or sum(hist)==0:return row['fixed_probability']
    n=sum(hist);pc=(hist[row['c']]+64*row['prior_c'])/(n+64)
    value=(row['lexical_probability']+row['han_mass']*pc*row['tail'])/2
    assert 0<value<=1;return value
