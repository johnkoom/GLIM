"""Prepared word-clock state driver. No file access or execution on import.

One selected bit of the last glyph of an all-Han word is the input feature.
This does not learn word-internal order or semantic roles. Empty chunks
preserve q but invalidate the two-word output population, matching the parser.
"""
EOS=0x110000
MODES=('RECURRENT','ONE_STEP','TWO_STEP')
EMPTY=3

def transition(state,event,table):
    assert state in (0,1) and event in (0,1,2,EMPTY) and 0<=table<64
    return state if event==EMPTY else (table>>(3*state+event))&1

class WordClock:
    def __init__(self,payload_width,bit,table,mode='RECURRENT'):
        assert payload_width in (15,58) and 0<=bit<payload_width
        assert 0<=table<64 and mode in MODES
        self.width=payload_width;self.bit=bit;self.table=table;self.mode=mode
        self.state=0;self.older_valid=False;self.source_valid=False;self.events=[]
        self.reset_pending()

    def reset_pending(self):
        self.started=False;self.valid=True;self.last_bit=0

    def prediction_class(self):
        return self.state if self.older_valid and self.source_valid else None

    def commit(self):
        is_valid=self.started and self.valid
        event=self.last_bit if is_valid else 2 if self.started else EMPTY
        self.events=(self.events+[event])[-2:]
        if self.mode=='RECURRENT':self.state=transition(self.state,event,self.table)
        else:
            self.state=0
            for previous in self.events[-(1 if self.mode=='ONE_STEP' else 2):]:
                self.state=transition(self.state,previous,self.table)
        self.older_valid,self.source_valid=self.source_valid,is_valid
        self.reset_pending()

    def observe(self,code,is_eos=False):
        assert isinstance(code,int) and 0<=code<(1<<(self.width+2))
        if is_eos:self.reset_pending();return
        han=(code>>self.width)&1;space=(code>>(self.width+1))&1
        assert not (han and space)
        if space:self.commit();return
        self.started=True
        if not han:self.valid=False;return
        self.last_bit=(code>>self.bit)&1

def walk(documents,descriptor):
    result=[]
    for document in documents:
        clock=WordClock(**descriptor);classes=[]
        for row in document:
            classes.append(clock.prediction_class())
            clock.observe(row['observed_code'],row['y']==EOS)
        result.append(classes)
    return result

def valid_word_codes(documents,width):
    """Input-only shortlist population: committed nonempty all-Han chunks."""
    result=[]
    for document in documents:
        started=False;valid=True;last=0
        for row in document:
            code=row['observed_code']
            if row['y']==EOS:started=False;valid=True;last=0;continue
            if (code>>(width+1))&1:
                if started and valid:result.append(last)
                started=False;valid=True;last=0
            else:
                started=True
                if (code>>width)&1:last=code
                else:valid=False
    return result
