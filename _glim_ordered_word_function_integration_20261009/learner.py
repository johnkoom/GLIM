"""Prepared flat complete-capsule selection. No execution on import.

This is finite-state program selection in a fixed function language, not a
new algebra, free-form relation invention, or independent OOF evaluation.
"""
import math
from core import walk,grouped_counts,probability,CLASS_COUNTS
SHORTLIST=12
MAX_PAIRS=132
SUPPORT=64

def shortlist(documents,width):
    # Input-only scalar glyph partitions; no output C labels read here.
    codes=[r['observed_code'] for ys in documents for r in ys if (r['observed_code']>>width)&1]
    assert len(codes)<=25000
    seen=set();ranked=[]
    for bit in range(width):
        mask=sum(((code>>bit)&1)<<i for i,code in enumerate(codes))
        support=min(mask.bit_count(),len(codes)-mask.bit_count())
        if support<SUPPORT:continue
        # Complementing one truth-table coordinate changes the function law.
        # Equal FIT masks are a shortlist heuristic, not future equivalence.
        signature=mask
        if signature in seen:continue
        seen.add(signature);ranked.append((-support,bit))
    return [bit for _,bit in sorted(ranked)[:SHORTLIST]]

def credit(documents,descriptor):
    visits=walk(documents,descriptor)
    totals,by_doc=grouped_counts(documents,visits,CLASS_COUNTS[descriptor['projection']])
    loss=0.;doc_bits=[]
    for d,(document,groups) in enumerate(zip(documents,visits)):
        omitted=[[x-y for x,y in zip(hist,by_doc[d][q])] for q,hist in enumerate(totals)]
        subtotal=0.
        for row,q in zip(document,groups):
            subtotal-=math.log2(probability(row,None if q is None else omitted[q]))
        loss+=subtotal;doc_bits.append(subtotal)
    return loss,totals,by_doc,doc_bits

def description(descriptor):
    if descriptor['projection']=='VALID_CONST':return 0
    # Declared surrogate; not a prefix code or familywise significance bound.
    return 2*math.ceil(math.log2(descriptor['payload_width']))+3+3+2*CLASS_COUNTS[descriptor['projection']]

def fit(documents,width,summary='ORDERED',projection='COMPOSE'):
    """Choose an entire two-bit word-function/relationship/Read capsule at once."""
    assert 3<=len(documents)<=16 and sum(map(len,documents))<=25000
    assert width in (15,58)
    assert summary!='LENGTH_PARITY','Use the single fixed control, not bit-pair search'
    assert projection in ('COMPOSE','SOURCE','CONTEXT','PAIR')
    baseline={'payload_width':width,'first':0,'second':1,'summary':summary,'projection':'VALID_CONST'}
    base_loss,base_hist,base_doc,base_scores=credit(documents,baseline)
    bits=shortlist(documents,width);pairs=[(a,b) for a in bits for b in bits if a!=b]
    assert len(pairs)<=MAX_PAIRS
    search_penalty=math.log2(len(pairs)+1)
    trace=[];best=None
    for first,second in pairs:
        descriptor={'payload_width':width,'first':first,'second':second,'summary':summary,'projection':projection}
        loss,hist,doc_hist,doc_scores=credit(documents,descriptor)
        supports=[sum(h) for h in hist];occupied=[n for n in supports if n]
        supported=len(occupied)>=2 and min(occupied)>=SUPPORT
        gain=base_loss-loss;penalty=description(descriptor)+search_penalty
        trace.append({'descriptor':descriptor,'loss':loss,'gain_vs_VALID_CONST':gain,
            'penalty':penalty,'supports':supports,'supported':supported})
        if supported and gain>penalty and (best is None or loss+penalty<best[0]):
            best=(loss+penalty,descriptor,hist,doc_hist,loss,doc_scores)
    adopted=best is not None
    if adopted:_,chosen,hist,doc_hist,loss,doc_scores=best
    else:chosen,hist,doc_hist,loss,doc_scores=baseline,base_hist,base_doc,base_loss,base_scores
    return {'descriptor':chosen,'counts':hist,'counts_by_document':doc_hist,
      'doc_credit_bits':doc_scores,'credit_loss':loss,'adopted':adopted,
      'search_trace':trace,'candidate_evaluations':len(pairs),'shortlist':bits,
      'baseline_credit_bits':base_loss,'baseline_doc_bits':base_scores,
      'credit_scope':'Same documents select the capsule; emission counts alone are document-excluded. Not independent OOF.',
      'fit_executed':True,'natural_quality_proved':False,'whole_goal_achieved':False}

def fit_fixed_control(documents,width,projection='COMPOSE'):
    """One parity-only control: no unused bit addresses or search penalty."""
    assert width in (15,58) and projection in ('COMPOSE','SOURCE','CONTEXT','PAIR')
    descriptor={'payload_width':width,'first':0,'second':1,'summary':'LENGTH_PARITY','projection':projection}
    loss,hist,by_doc,scores=credit(documents,descriptor)
    return {'descriptor':descriptor,'counts':hist,'counts_by_document':by_doc,
       'doc_credit_bits':scores,'credit_loss':loss,'fixed_control':True,
       'candidate_evaluations':1,'search_penalty':0,'unused_bit_address_penalty':0,
       'fit_executed':True,'natural_quality_proved':False}

def frozen_loss(model,documents):
    visits=walk(documents,model['descriptor']);doc_bits=[];probabilities=[]
    for document,groups in zip(documents,visits):
        values=[probability(row,None if q is None else model['counts'][q]) for row,q in zip(document,groups)]
        doc_bits.append(sum(-math.log2(p) for p in values));probabilities.extend(values)
    return {'bits':sum(doc_bits),'doc_bits':doc_bits,'probability':probabilities,
      'classes_before_observation':visits}
