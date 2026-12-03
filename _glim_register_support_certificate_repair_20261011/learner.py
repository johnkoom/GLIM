"""Prepared whole-table selection; no import-time fitting or corpus access."""
import math
from core import walk,valid_word_codes,MODES

SHORTLIST=12
MIN_INPUT_BALANCE=64
MAX_TABLE_EVALUATIONS=12*64

def validate_rows(documents,width):
    """Verify target-independent word-start eligibility from prior raw glyphs.

    c is the current output label. Eligibility is constructed before consuming
    that output; the adapter must supply the same pretarget boolean.
    """
    for document in documents:
        prefix_length=0;history=[];recent_han=0
        for row in document:
            y=row['y'];code=row['observed_code'];assert 0<=y<=0x110000
            assert not 0xD800<=y<=0xDFFF
            han=0xAC00<=y<=0xD7A3
            space=y!=0x110000 and chr(y).isspace()
            assert ((code>>width)&1)==han and ((code>>(width+1))&1)==space
            eligible=recent_han>=2 and prefix_length==0 and len(history)==2 and all(history)
            assert type(row['parent_word_start_eligible']) is bool
            assert row['parent_word_start_eligible']==eligible,'PRETARGET_PARENT_ELIGIBILITY_MISMATCH'
            expected=(y-0xAC00)//588 if han and eligible else -1
            assert row['c']==expected,'OUTPUT_C_SCOPE_MISMATCH'
            assert math.isfinite(row['fixed_probability']) and 0<row['fixed_probability']<=1
            if y==0x110000:prefix_length=0
            elif space:history=(history+[prefix_length>0])[-2:];prefix_length=0
            else:prefix_length+=1
            if han:recent_han=min(2,recent_han+1)

def shortlist(documents,width):
    codes=valid_word_codes(documents,width);ranked=[];seen=set()
    assert len(codes)<=25000
    for bit in range(width):
        mask=sum(((code>>bit)&1)<<index for index,code in enumerate(codes))
        balance=min(mask.bit_count(),len(codes)-mask.bit_count())
        if balance<MIN_INPUT_BALANCE or mask in seen:continue
        seen.add(mask);ranked.append((-balance,bit))
    return [bit for _,bit in sorted(ranked)[:SHORTLIST]]

def probability(row,histogram):
    if row.get('c',-1)<0 or histogram is None or not sum(histogram):
        return row['fixed_probability']
    c=row['c'];pc=(histogram[c]+64*row['prior_c'])/(sum(histogram)+64)
    value=(row['lexical_probability']+row['han_mass']*pc*row['tail'])/2
    assert 0<value<=1
    return value

def credit(documents,descriptor):
    # Public callers must validate_rows once before repeated capsule Credit.
    visits=walk(documents,descriptor)
    bydoc=[[[0]*19 for _ in range(2)] for _ in documents]
    for d,(document,groups) in enumerate(zip(documents,visits)):
        for row,q in zip(document,groups):
            if row.get('c',-1)>=0 and q is not None:bydoc[d][q][row['c']]+=1
    total=[[sum(document[q][c] for document in bydoc) for c in range(19)] for q in range(2)]
    bits=[]
    for d,(document,groups) in enumerate(zip(documents,visits)):
        omitted=[[x-y for x,y in zip(hist,bydoc[d][q])] for q,hist in enumerate(total)]
        bits.append(math.fsum(-math.log2(probability(row,None if q is None else omitted[q]))
                             for row,q in zip(document,groups)))
    return {'loss_bits':math.fsum(bits),'doc_bits':bits,'counts':total,
            'counts_by_document':bydoc,'descriptor':descriptor}

def fit(documents,width,mode='RECURRENT'):
    """Raw document-excluded loss selection, followed by separate frozen gates.

    No surrogate penalty or stepwise transition-edit admission. These documents
    select the program; this is exposed development Credit, not independent OOF.
    """
    assert width in (15,58) and mode in MODES
    assert 3<=len(documents)<=16 and sum(map(len,documents))<=25000
    validate_rows(documents,width)
    chosen={'payload_width':width,'bit':0,'table':0,'mode':mode}
    best=credit(documents,chosen);trace=[];bits=shortlist(documents,width)
    # ONE_STEP uses only the initial-state row of the table: eight unique maps.
    tables=range(8) if mode=='ONE_STEP' else range(64)
    for bit in bits:
        for table in tables:
            descriptor={'payload_width':width,'bit':bit,'table':table,'mode':mode}
            candidate=credit(documents,descriptor)
            trace.append({'descriptor':descriptor,'loss_bits':candidate['loss_bits'],
                          'state_supports':[sum(hist) for hist in candidate['counts']]})
            if candidate['loss_bits']<best['loss_bits']-1e-9:best=candidate
    assert len(trace)<=MAX_TABLE_EVALUATIONS
    best.update(search_trace=trace,candidate_evaluations=len(trace),shortlist=bits,
                selection='Raw credit minimum including strict-valid constant baseline',
                surrogate_penalty_used=False,independent_oof=False,fit_executed=True,
                natural_quality_proved=False,whole_goal_achieved=False)
    return best

def refit(model,documents):
    """Refit output counts only; never choose a different bit, table or mode."""
    validate_rows(documents,model['descriptor']['payload_width'])
    groups=walk(documents,model['descriptor']);counts=[[0]*19 for _ in range(2)]
    for document,visits in zip(documents,groups):
        for row,q in zip(document,visits):
            if row.get('c',-1)>=0 and q is not None:counts[q][row['c']]+=1
    return {'descriptor':dict(model['descriptor']),'counts':counts,
            'input_program_refitted':False,'whole_goal_achieved':False}

def frozen_loss(model,documents):
    validate_rows(documents,model['descriptor']['payload_width'])
    visits=walk(documents,model['descriptor']);doc_bits=[];values=[]
    for document,groups in zip(documents,visits):
        probabilities=[probability(row,None if q is None else model['counts'][q])
                       for row,q in zip(document,groups)]
        values.extend(probabilities);doc_bits.append(math.fsum(-math.log2(p) for p in probabilities))
    return {'loss_bits':math.fsum(doc_bits),'doc_bits':doc_bits,'probability':values}
