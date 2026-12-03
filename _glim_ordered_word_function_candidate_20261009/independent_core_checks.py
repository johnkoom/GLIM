"""Unexecuted future core checker, no corpus or learning. Explicit call required."""
from core import compose,WordFunctions

def scalar_compose(later,earlier):
    out=[]
    for q in (0,1):
        mid=(earlier//(2**q))%2;out.append((later//(2**mid))%2)
    return out[0]+2*out[1]

def checks():
    checked=0
    for a in range(4):
        for b in range(4):
            assert compose(a,b)==scalar_compose(a,b)
            for c in range(4):
                assert compose(a,compose(b,c))==compose(compose(a,b),c);checked+=1
    # Equal first/last symbols, length and multiset; reordered middle differs.
    def word(seq):
        out=2
        for g in seq:out=compose(g,out)
        return out
    assert word([2,0,1,2])==3 and word([2,1,0,2])==0
    assert compose(3,0)==3 and compose(0,3)==0
    def reset_suffix(seq):
        last=None;parity=0
        for g in seq:
            if g in (0,3):last=g;parity=0
            elif g==1:parity=1-parity
        out=2 if last is None else last
        return 3-out if parity else out
    equivalent_cases=0
    def sequences(prefix,remaining):
        yield prefix
        if remaining:
            for g in range(4):yield from sequences(prefix+[g],remaining-1)
    for seq in sequences([],5):
        assert word(seq)==reset_suffix(seq);equivalent_cases+=1
    # Abstract payload symbols are exactly the 4 truth tables, Han flag bit2.
    state=WordFunctions(2,0,1)
    for g in (2,0,1,2):state.observe(4|g)
    state.observe(8);assert state.source==3 and state.older is None
    for g in (2,1,0,2):state.observe(4|g)
    state.observe(8);assert state.source==0 and state.older==3 and state.prediction_class()==0
    state.observe(8);assert state.prediction_class() is None
    # Non-Han contamination invalidates only that completed word; no repair.
    state.observe(4|2);state.observe(0);state.observe(8);assert state.source is None
    older,source=state.older,state.source
    state.observe(4|3);state.observe(0,True);assert (state.older,state.source)==(older,source)
    return {'compose_cases':16,'associativity_cases':checked,'reset_suffix_cases':equivalent_cases,'natural_fits':0}
