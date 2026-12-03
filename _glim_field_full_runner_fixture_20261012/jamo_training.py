"""Bounded optimizer and frozen artifact for the independent Jamo objective."""
import hashlib,json,math
from pathlib import Path
import numpy as np
from jamo_reference import JamoObjective,PARAMETERS

def fit_jamo(prepared):
    model=JamoObjective();current=model.evaluate(prepared)
    trace=[current['loss_bits_plus_penalty']];evaluations=1;reason='ITERATION_CAP'
    for _ in range(16):
        g=current['gradient'];norm=float(np.linalg.norm(g))
        if not math.isfinite(norm):raise ValueError('NONFINITE_GRADIENT')
        if norm<=1e-10:reason='STATIONARY';break
        direction=g/max(1.,norm);old=model.theta.copy();accepted=False
        for trial in range(4):
            rate=.5**trial;model.theta=old-rate*direction
            candidate=model.evaluate(prepared);evaluations+=1
            if candidate['loss_bits_plus_penalty']<=current['loss_bits_plus_penalty']-1e-4*rate*float(g@direction):
                current=candidate;trace.append(current['loss_bits_plus_penalty']);accepted=True;break
        if not accepted:model.theta=old;reason='LINE_SEARCH_REJECTED';break
    return model,{'trace':trace,'gradient_evaluations':evaluations,'termination':reason,
                  'trainable_parameters':PARAMETERS,'fixed_initialization':'ZERO','truncated':False}

def freeze_jamo(path,model,provenance):
    if model.theta.shape!=(PARAMETERS,) or not np.isfinite(model.theta).all():raise ValueError('MODEL')
    raw=json.dumps({'schema':1,'kind':'JAMO','ridge':model.ridge,'theta':model.theta.tolist(),
                    'provenance':provenance},sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    with Path(path).open('xb') as stream:stream.write(raw)
    return hashlib.sha256(raw).hexdigest()

def reload_jamo(path,digest):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('HASH_MISMATCH')
    payload=json.loads(raw)
    if payload['schema']!=1 or payload['kind']!='JAMO':raise ValueError('SCHEMA_KIND')
    model=JamoObjective(payload['ridge']);model.theta=np.asarray(payload['theta'],dtype=np.float64)
    if model.theta.shape!=(PARAMETERS,) or not np.isfinite(model.theta).all():raise ValueError('PARAMETERS')
    return model,payload['provenance']
