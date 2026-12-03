"""Prepared conditional relation register. No import-time fits or file I/O.

The first driver is supplied already learned and frozen. A separate persistent
program is selected with the first driver fixed. This increases joint state
capacity to four; its benefit is not automatically a GLIM-specific principle.
"""
import math
from copy import deepcopy
from core import walk,MODES
from learner import validate_rows,shortlist

TAU=64
MAX_CREDIT_CALLS=770

def validate_descriptor(descriptor,width):
    assert set(descriptor)=={'payload_width','bit','table','mode'}
    assert descriptor['payload_width']==width and width in (15,58)
    assert 0<=descriptor['bit']<width and 0<=descriptor['table']<64
    assert descriptor['mode'] in MODES

def counts(documents,local_descriptor,memory_descriptor=None):
    local_visits=walk(documents,local_descriptor)
    memory_visits=walk(documents,memory_descriptor) if memory_descriptor is not None else None
    local_by_doc=[[[0]*19 for _ in range(2)] for _ in documents]
    joint_by_doc=[[[[0]*19 for _ in range(2)] for _ in range(2)] for _ in documents]
    for d,document in enumerate(documents):
        for i,row in enumerate(document):
            l=local_visits[d][i];c=row['c']
            if c<0 or l is None:continue
            local_by_doc[d][l][c]+=1
            if memory_visits is not None:
                m=memory_visits[d][i]
                if m is not None:joint_by_doc[d][l][m][c]+=1
    local=[[sum(doc[l][c] for doc in local_by_doc) for c in range(19)] for l in range(2)]
    joint=[[[sum(doc[l][m][c] for doc in joint_by_doc) for c in range(19)] for m in range(2)] for l in range(2)]
    return local,joint,local_by_doc,joint_by_doc,local_visits,memory_visits

def probability(row,local_histogram,joint_histogram=None):
    """Read output labels only; never route on the current observed_code."""
    if row['c']<0 or local_histogram is None or not sum(local_histogram):
        return row['fixed_probability']
    c=row['c'];parent=(local_histogram[c]+TAU*row['prior_c'])/(sum(local_histogram)+TAU)
    child=parent
    if joint_histogram is not None and sum(joint_histogram):
        child=(joint_histogram[c]+TAU*parent)/(sum(joint_histogram)+TAU)
    value=.5*(row['lexical_probability']+row['han_mass']*child*row['tail'])
    assert math.isfinite(value) and 0<value<=1
    return value

def credit(documents,local_descriptor,memory_descriptor=None):
    """Callers validate rows once; first program is never updated here."""
    data=counts(documents,local_descriptor,memory_descriptor)
    local,joint,local_docs,joint_docs,lv,mv=data
    bits=[]
    for d,document in enumerate(documents):
        a=[[local[l][c]-local_docs[d][l][c] for c in range(19)] for l in range(2)]
        b=[[[joint[l][m][c]-joint_docs[d][l][m][c] for c in range(19)] for m in range(2)] for l in range(2)]
        losses=[]
        for i,row in enumerate(document):
            l=lv[d][i];m=mv[d][i] if mv is not None else None
            p=probability(row,None if l is None else a[l],None if l is None or m is None else b[l][m])
            losses.append(-math.log2(p))
        bits.append(math.fsum(losses))
    return {'loss_bits':math.fsum(bits),'doc_bits':bits,
      'local_descriptor':deepcopy(local_descriptor),'memory_descriptor':deepcopy(memory_descriptor),
      'local_counts':local,'joint_counts':joint,'local_counts_by_document':local_docs,
      'joint_counts_by_document':joint_docs,'first_program_updated':False}

def fit(documents,local_descriptor,width,mode='RECURRENT',input_blind=False):
    """Prepared one-additional-register whole-table selection, not executed.

    first descriptor must be frozen before this call. Row/parent provenance and
    the first-program fit/exposure record are caller responsibilities.
    """
    assert 3<=len(documents)<=16 and sum(map(len,documents))<=25000
    assert mode in MODES
    validate_rows(documents,width);validate_descriptor(local_descriptor,width)
    fixed=deepcopy(local_descriptor)
    base=credit(documents,fixed);best=base;trace=[];calls=1
    # Explicit same-hierarchy local-only re-calibration control.
    constant={'payload_width':width,'bit':0,'table':0,'mode':mode}
    calibrated=credit(documents,fixed,constant);calls+=1
    assert calibrated['local_counts']==base['local_counts']
    assert calibrated['local_counts_by_document']==base['local_counts_by_document']
    trace.append({'descriptor':constant,'loss_bits':calibrated['loss_bits'],'control':'SECOND_CONST'})
    if calibrated['loss_bits']<best['loss_bits']-1e-9:best=calibrated
    bits=[0] if input_blind else shortlist(documents,width)
    tables=range(8) if mode=='ONE_STEP' else range(64)
    for bit in bits:
        for table in tables:
            if input_blind:
                if (table&1)!=((table>>1)&1) or (mode!='ONE_STEP' and ((table>>3)&1)!=((table>>4)&1)):continue
            descriptor={'payload_width':width,'bit':bit,'table':table,'mode':mode}
            if descriptor==constant:continue
            candidate=credit(documents,fixed,descriptor);calls+=1
            assert candidate['local_counts']==base['local_counts']
            assert candidate['local_counts_by_document']==base['local_counts_by_document']
            trace.append({'descriptor':descriptor,'loss_bits':candidate['loss_bits'],
              'joint_supports':[[sum(hist) for hist in group] for group in candidate['joint_counts']]})
            if candidate['loss_bits']<best['loss_bits']-1e-9:best=candidate
    assert calls<=MAX_CREDIT_CALLS and fixed==local_descriptor
    best.update({'trace':trace,'credit_calls':calls,'input_shortlist':bits,
      'base_loss_bits':base['loss_bits'],'second_const_loss_bits':calibrated['loss_bits'],
      'input_blind_control':input_blind,'first_program_updated':False,
      'selection_exposed_development':True,'independent_oof':False,
      'natural_quality_proved':False,'whole_goal_achieved':False})
    return best

def refit(model,documents):
    """Keep both programs and supplied first-parent counts fixed.

    A new fit scope requires its common first parent to be frozen separately
    before constructing this model. This function never silently replaces it.
    """
    local=model['local_descriptor'];memory=model['memory_descriptor']
    validate_rows(documents,local['payload_width'])
    validate_descriptor(local,local['payload_width'])
    if memory is not None:validate_descriptor(memory,local['payload_width'])
    a,b,*_=counts(documents,local,memory)
    assert a==model['local_counts'],'FIRST_PARENT_COUNTS_SCOPE_MISMATCH'
    return {'local_descriptor':deepcopy(local),'memory_descriptor':deepcopy(memory),
      'local_counts':deepcopy(model['local_counts']),'joint_counts':b,
      'programs_refitted':False,'first_parent_counts_updated':False}

def frozen_loss(model,documents):
    local=model['local_descriptor'];memory=model['memory_descriptor']
    validate_rows(documents,local['payload_width'])
    validate_descriptor(local,local['payload_width'])
    if memory is not None:validate_descriptor(memory,local['payload_width'])
    lv=walk(documents,local);mv=walk(documents,memory) if memory is not None else None
    doc_bits=[];probabilities=[]
    for d,document in enumerate(documents):
        values=[]
        for i,row in enumerate(document):
            l=lv[d][i];m=mv[d][i] if mv is not None else None
            p=probability(row,None if l is None else model['local_counts'][l],
              None if l is None or m is None else model['joint_counts'][l][m])
            values.append(p)
        probabilities.extend(values);doc_bits.append(math.fsum(-math.log2(p) for p in values))
    return {'loss_bits':math.fsum(doc_bits),'doc_bits':doc_bits,'probabilities':probabilities}
