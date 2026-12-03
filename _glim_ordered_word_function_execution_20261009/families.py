"""Prepared complete-capsule search and stronger unpenalized controls.

Controls minimize document-excluded-count credit over the same bit shortlist.
Their search/parameter advantage is intentional and must be included in cost.
"""
import math
import learner
import additive
from core import grouped_counts,walk,CLASS_COUNTS

KINDS=('TRUE','JAMO','SHUFFLE')
CONTROL_FAMILIES=(('ORDERED','SOURCE'),('ORDERED','CONTEXT'),('ORDERED','PAIR'),
                  ('LAST','COMPOSE'),('OR','COMPOSE'),('XOR','COMPOSE'))
MAX_COUNT_CANDIDATES=3*(7*132+4+3)  # 2793 incl. same-pair fixed marginals.
MAX_ADDITIVE_FITS=3*3*7+3*3      # 72; PROP folds/full fits plus A refits.

def baseline(documents,width):
    descriptor={'payload_width':width,'first':0,'second':1,'summary':'ORDERED','projection':'VALID_CONST'}
    loss,hist,by_doc,scores=learner.credit(documents,descriptor)
    return {'descriptor':descriptor,'counts':hist,'counts_by_document':by_doc,
            'credit_loss':loss,'doc_credit_bits':scores,'type':'COUNT','is_baseline':True}

def fit_control(documents,width,summary,projection):
    """Raw-loss minimum, including VALID_CONST; no penalty/support rejection.

    This deliberately strengthens controls relative to the primary proposal.
    It is not independent OOF and does not prove an entire hypothesis family.
    """
    model=baseline(documents,width);best=model['credit_loss'];trace=[]
    bits=learner.shortlist(documents,width)
    pairs=[(a,b) for a in bits for b in bits if a!=b]
    assert len(pairs)<=132
    for first,second in pairs:
        descriptor={'payload_width':width,'first':first,'second':second,'summary':summary,'projection':projection}
        loss,hist,by_doc,scores=learner.credit(documents,descriptor)
        trace.append({'descriptor':descriptor,'loss_bits':loss,'supports':[sum(x) for x in hist]})
        if loss<best-1e-9:
            best=loss;model={'descriptor':descriptor,'counts':hist,'counts_by_document':by_doc,
                'credit_loss':loss,'doc_credit_bits':scores,'type':'COUNT','is_baseline':False}
    model.update(candidate_evaluations=len(pairs),search_trace=trace,
        control_selection='Raw credit minimum; no primary penalty or occupied-support gate',
        independent_oof=False)
    return model

def fit_count_families(documents,width):
    models={'VALID_CONST':baseline(documents,width)}
    primary=learner.fit(documents,width)
    primary['type']='COUNT';models['ORDERED_COMPOSE']=primary
    for projection in ('SOURCE','CONTEXT','PAIR'):
        descriptor=dict(primary['descriptor'],summary='ORDERED',projection=projection)
        loss,hist,by_doc,scores=learner.credit(documents,descriptor)
        models['MATCHED_'+projection]={'descriptor':descriptor,'counts':hist,
            'counts_by_document':by_doc,'credit_loss':loss,'doc_credit_bits':scores,
            'type':'COUNT','candidate_evaluations':1,'fixed_control':True,
            'selection_scope':'Same frozen primary bit pair; no additional search'}
    for summary,projection in CONTROL_FAMILIES:
        models[summary+'_'+projection]=fit_control(documents,width,summary,projection)
    for projection in ('COMPOSE','SOURCE','CONTEXT','PAIR'):
        model=learner.fit_fixed_control(documents,width,projection)
        model['type']='COUNT';models['LENGTH_PARITY_'+projection]=model
    return models

def additive_descriptors(models):
    # Same selected primary pair plus independently selected two marginal pairs.
    # At most three frozen descriptors; not exhaustive additive bit-pair search.
    descriptors=[];seen=set()
    for name in ('ORDERED_COMPOSE','ORDERED_SOURCE','ORDERED_CONTEXT'):
        descriptor=dict(models[name]['descriptor'],summary='ORDERED',projection='PAIR')
        key=(descriptor['first'],descriptor['second'])
        if key not in seen:seen.add(key);descriptors.append(descriptor)
    assert 1<=len(descriptors)<=3
    return descriptors

def refit_counts(model,documents):
    result=dict(model)
    visits=walk(documents,model['descriptor'])
    hist,by_doc=grouped_counts(documents,visits,CLASS_COUNTS[model['descriptor']['projection']])
    result.update(counts=hist,counts_by_document=by_doc,type='COUNT')
    return result

def score(model,documents):
    if model['type']=='ROOT':
        values=[r['fixed_probability'] for doc in documents for r in doc]
        doc_bits=[math.fsum(-math.log2(r['fixed_probability']) for r in doc) for doc in documents]
        return {'bits':math.fsum(doc_bits),'doc_bits':doc_bits,'probability':values}
    if model['type']=='ADDITIVE':return additive.frozen_loss(model,documents)
    return learner.frozen_loss(model,documents)

def confirmation(primary,documents,baseline_model):
    proposal=score(primary,documents);control=score(baseline_model,documents)
    root=score({'type':'ROOT'},documents);n=sum(map(len,documents))
    gains=[min(a,b)-p for a,b,p in zip(control['doc_bits'],root['doc_bits'],proposal['doc_bits'])]
    # Per-document minimum is stronger than choosing one whole-stream baseline.
    penalty=learner.description(primary['descriptor'])+math.log2(primary['candidate_evaluations']+1)
    eligible=bool(primary.get('adopted',False))
    accepted=bool(eligible and math.fsum(gains)/n>=.002 and math.fsum(gains)>penalty
                  and sum(x>1e-8 for x in gains)>=4)
    return {'accepted':accepted,'proposal_adopted':eligible,'gain_bits':math.fsum(gains),
        'gain_bpc':math.fsum(gains)/n,'doc_gains':gains,'penalty_bits':penalty,
        'refs':'Per-document minimum of frozen ROOT and VALID_CONST',
        'CONF_is_exposed_development':True,'independent_final_test':False}
