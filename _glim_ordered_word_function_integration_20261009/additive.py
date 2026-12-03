"""Prepared strong normalized emission control, no interaction parameters.

Integer word functions remain the input state. Float coefficients describe
only C-output log probabilities. Nothing is fitted or imported on module load.
"""
import math
from core import walk

RIDGE=1e-3  # Nats objective: RIDGE * sum(theta**2) / 2, fixed in advance.
MAX_ITER=160
MAX_FUN=220
BOUND=12.
PARAMETERS=7*18
STATIONARITY=1e-5  # Maximum projected gradient in nats at the retained solution.

def pair_descriptor(descriptor):
    return dict(descriptor,projection='PAIR')

def population(documents,descriptor,excluded=None):
    visits=walk(documents,pair_descriptor(descriptor));events=[];counts=[0]*19
    for d,(document,groups) in enumerate(zip(documents,visits)):
        if d==excluded:continue
        for row,q in zip(document,groups):
            if row.get('c',-1)<0 or q is None:continue
            assert len(row['prior_c_vector'])==19
            counts[row['c']]+=1;events.append((row,q%4,q//4))
    return events,counts,visits

def baseline_vector(row,counts):
    n=sum(counts)
    assert n>0
    values=[(counts[c]+64*row['prior_c_vector'][c])/(n+64) for c in range(19)]
    assert all(v>0 for v in values) and abs(math.fsum(values)-1)<1e-12
    return values

def probabilities(row,source,context,counts,coefficients):
    """Gauge: C18 and source/context class3 have zero effect.

    Eighteen shared intercepts plus three source and three context blocks.
    This parametrizes unrestricted additive logits under reference gauges.
    """
    assert 0<=source<4 and 0<=context<4 and len(coefficients)==PARAMETERS
    base=baseline_vector(row,counts)
    logits=[math.log(p) for p in base]
    for c in range(18):
        delta=coefficients[c]
        if source<3:delta+=coefficients[(1+source)*18+c]
        if context<3:delta+=coefficients[(4+context)*18+c]
        logits[c]+=delta
    maximum=max(logits);weights=[math.exp(x-maximum) for x in logits]
    z=math.fsum(weights);return [x/z for x in weights]

def probability(row,pair,model):
    if pair is None or row.get('c',-1)<0 or not sum(model['counts']):return row['fixed_probability']
    values=probabilities(row,pair%4,pair//4,model['counts'],model['coefficients'])
    value=(row['lexical_probability']+row['han_mass']*values[row['c']]*row['tail'])/2
    assert 0<value<=1;return value

def prepared_objective(events,counts,ridge=RIDGE):
    """Explicit call loads numpy; returns exact normalized-mixture NLL gradient.

    Per-event gradient is r*(p-onehot(C)), where r is the posterior
    responsibility of the structured branch, not a plain C-softmax loss.
    """
    import numpy as np
    assert events and len(events)<=25000 and ridge>=0
    rows=[x[0] for x in events]
    source=np.asarray([x[1] for x in events],dtype=np.int64)
    context=np.asarray([x[2] for x in events],dtype=np.int64)
    target=np.asarray([r['c'] for r in rows],dtype=np.int64)
    base=np.asarray([baseline_vector(r,counts) for r in rows],dtype=np.float64)
    lexical=np.asarray([r['lexical_probability'] for r in rows],dtype=np.float64)
    structured=np.asarray([r['han_mass']*r['tail'] for r in rows],dtype=np.float64)
    logbase=np.log(base);indices=np.arange(len(events))
    def objective(flat):
        theta=np.asarray(flat,dtype=np.float64).reshape(7,18)
        logits=logbase.copy();logits[:,:18]+=theta[0]
        for group in range(3):
            logits[source==group,:18]+=theta[1+group]
            logits[context==group,:18]+=theta[4+group]
        weights=np.exp(logits-logits.max(1)[:,None]);p=weights/weights.sum(1)[:,None]
        pc=p[indices,target];mixture=lexical+structured*pc
        nll=float(-np.log(mixture/2).sum())+ridge/2*float((theta*theta).sum())
        grad=p.copy();grad[indices,target]-=1
        grad*=((structured*pc)/mixture)[:,None]
        out=np.empty_like(theta);out[0]=grad[:,:18].sum(0)
        for group in range(3):
            out[1+group]=grad[source==group,:18].sum(0)
            out[4+group]=grad[context==group,:18].sum(0)
        out+=ridge*theta
        assert math.isfinite(nll) and np.all(np.isfinite(out))
        return nll,out.reshape(-1)
    return objective

def fit_head(documents,descriptor,excluded=None):
    """One fixed-descriptor head fit; no bit search or heldout model selection.

    Fold exclusion removes this head's counts/parameters only. Input bit
    shortlisting and lexical cross-fold parents are not independent OOF.
    """
    import numpy as np
    from scipy.optimize import minimize
    assert 3<=len(documents)<=16 and sum(map(len,documents))<=25000
    events,counts,_=population(documents,descriptor,excluded)
    zeros=[0.]*PARAMETERS
    if not events:
        return {'descriptor':pair_descriptor(descriptor),'counts':counts,'coefficients':zeros,
            'head_fitted':False,'reason':'NO_VALID_TRAIN_EVENTS','excluded_document_index':excluded}
    objective=prepared_objective(events,counts)
    initial,_=objective(zeros)
    result=minimize(objective,np.zeros(PARAMETERS),method='L-BFGS-B',jac=True,
        bounds=[(-BOUND,BOUND)]*PARAMETERS,
        options={'maxiter':MAX_ITER,'maxfun':MAX_FUN,'ftol':1e-12,'gtol':1e-7,'maxls':20})
    candidate=list(map(float,result.x));final,gradient=objective(candidate)
    # A small loss change (FTOL) alone can report success before stationarity.
    vector=np.asarray(candidate,dtype=np.float64)
    projected_gradient=vector-np.clip(vector-gradient,-BOUND,BOUND)
    stationarity=float(np.max(np.abs(projected_gradient)))
    # Do not quietly report an unconverged fit as an adequate strong control.
    complete=bool(result.success and final<=initial+1e-9 and stationarity<=STATIONARITY)
    return {'descriptor':pair_descriptor(descriptor),'counts':counts,
        'coefficients':candidate if complete else zeros,'head_fitted':True,
        'optimizer_complete':complete,'optimizer_success':bool(result.success),
        'optimizer_message':str(result.message),'objective_initial_nats':initial,
        'attempted_coefficients':candidate,'objective_attempted_nats':final,
        'objective_retained_nats':final if complete else initial,
        'iterations':int(result.nit),'function_calls':int(result.nfev),
        'max_raw_gradient':max(abs(float(x)) for x in gradient),'parameter_count':PARAMETERS,
        'max_projected_gradient':stationarity,'stationarity_tolerance_nats':STATIONARITY,
        'global_optimum_proved':False,
        'ridge_nats':RIDGE,'coefficient_bound':BOUND,'excluded_document_index':excluded,
        'incomplete_control_blocks_interaction_claim':not complete,
        'independent_oof':False,'fit_executed':True}

def credit(documents,descriptor):
    """Fit a head excluding each scored document, for one frozen descriptor.

    Not independent OOF for descriptor selection or inherited lexical priors.
    An incomplete optimizer blocks interpretation of an interaction advantage.
    """
    visits=walk(documents,pair_descriptor(descriptor));models=[];doc_bits=[]
    for d,(document,groups) in enumerate(zip(documents,visits)):
        model=fit_head(documents,descriptor,d);models.append(model)
        doc_bits.append(math.fsum(-math.log2(probability(row,q,model)) for row,q in zip(document,groups)))
    complete=all(m.get('optimizer_complete',False) for m in models)
    return {'loss_bits':math.fsum(doc_bits),'doc_bits':doc_bits,'fold_models':models,
        'control_complete':complete,'interaction_claim_allowed':False,
        'independent_oof':False,'head_fits':len(models)}

def frozen_loss(model,documents):
    visits=walk(documents,model['descriptor']);doc_bits=[];values=[]
    for document,groups in zip(documents,visits):
        p=[probability(row,q,model) for row,q in zip(document,groups)]
        values.extend(p);doc_bits.append(math.fsum(-math.log2(x) for x in p))
    return {'bits':math.fsum(doc_bits),'doc_bits':doc_bits,'probability':values}
