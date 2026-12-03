"""Bounded fitting and complete-document scoring; import performs no run."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from learner import Objective, feature_pair, sigmoid
from fixed_read import FixedSourceObjective

KINDS = ('LEARNED_WRITE', 'CONSTANT_WRITE', 'CURRENT_WORD', 'LAST_HAN', 'NO_MEMORY')

def make_objective(kind, ridge=.001):
    if kind not in KINDS:
        raise ValueError('MODEL_KIND')
    if kind in ('CURRENT_WORD', 'LAST_HAN', 'NO_MEMORY'):
        return FixedSourceObjective(ridge=ridge, learn_write=False)
    return Objective(ridge=ridge, learn_write=kind == 'LEARNED_WRITE', fixed_eta=.5)

def sources_for(prepared, kind):
    if kind == 'NO_MEMORY':
        return [[0] * len(doc['records']) for doc in prepared]
    column = {'CURRENT_WORD': 'current_word_sources', 'LAST_HAN': 'last_han_sources'}[kind]
    return [doc[column] for doc in prepared]

def evaluate_gradient(model, prepared, kind):
    episodes = [doc['records'] for doc in prepared]
    if isinstance(model, FixedSourceObjective):
        return model.loss_gradient_fixed(episodes, sources_for(prepared, kind))
    return model.loss_gradient(episodes)

def fit(prepared, kind, steps=16, backtracks=4, ridge=.001):
    """One fixed initialization. Caps are fixed before any evaluation.

    Each iteration has at most backtracks candidate gradients. Rejection ends
    fitting instead of spawning another seed or expanding the search budget.
    """
    if not 1 <= steps <= 16 or not 1 <= backtracks <= 4:
        raise ValueError('REGISTERED_SEARCH_CAP')
    model = make_objective(kind, ridge)
    current = evaluate_gradient(model, prepared, kind)
    trace = [float(current['loss_bits_plus_penalty'])]
    evaluations = 1
    reason = 'ITERATION_CAP'
    active = 317 if kind == 'LEARNED_WRITE' else 127
    for _ in range(steps):
        gradient = np.asarray(current['gradient'], dtype=np.float64).copy()
        gradient[active:] = 0
        norm = float(np.linalg.norm(gradient))
        if not math.isfinite(norm):
            raise ValueError('NONFINITE_GRADIENT')
        if norm <= 1e-10:
            reason = 'STATIONARY'; break
        direction = gradient / max(1., norm)
        original = model.theta.copy()
        accepted = False
        for trial in range(backtracks):
            rate = .5 ** trial
            model.theta = original - rate * direction
            candidate = evaluate_gradient(model, prepared, kind)
            evaluations += 1
            if candidate['loss_bits_plus_penalty'] <= current['loss_bits_plus_penalty'] - 1e-4 * rate * float(gradient @ direction):
                current = candidate
                trace.append(float(current['loss_bits_plus_penalty']))
                accepted = True; break
        if not accepted:
            model.theta = original
            reason = 'LINE_SEARCH_REJECTED'; break
    return model, {'trace': trace, 'gradient_evaluations': evaluations,
                   'termination': reason, 'trainable_parameters': active,
                   'fixed_initialization': 'ZERO', 'truncated': False}

def score(model, prepared, kind):
    """Unpenalized raw NLL, including all non-Han symbols and final EOS.

    Model parameters remain unchanged. Posterior/Write use an observation only
    after its probability has been computed; state resets only at document end.
    """
    if kind not in KINDS or not np.isfinite(model.theta).all():
        raise ValueError('MODEL')
    fixed = sources_for(prepared, kind) if kind in KINDS[2:] else None
    result = []
    for index, doc in enumerate(prepared):
        records = doc['records']
        if not records or records[-1][0] != ('EOS',) or any(r[0] == ('EOS',) for r in records[:-1]):
            raise ValueError('COMPLETE_DOCUMENT_EOS_REQUIRED')
        if len(records) > 4096 or len(prepared) > 13:
            raise RuntimeError('SCORE_CAP_NO_TRUNCATION')
        if fixed is not None and len(fixed[index]) != len(records):
            raise ValueError('SOURCE_ALIGNMENT')
        b = np.zeros(29); b[0] = 1.; history = (); bits = 0.; parent_bits = 0.
        for t, (atom, jong, p, routes) in enumerate(records):
            s = np.asarray(routes, dtype=np.float64)
            if s.shape != (29,) or not np.isfinite(s).all() or np.any(s <= 0) or np.any(s > 1) or s[0] != p:
                raise ValueError('FROZEN_ROUTES')
            if jong is None and np.any(s != p):
                raise ValueError('NONHAN_PARENT_PRESERVATION')
            if jong is not None and (type(jong) != int or not 0 <= jong < 28):
                raise ValueError('JONG_RANGE')
            xr, xw = feature_pair(history, atom)
            rho = sigmoid(float(model.theta[:127] @ xr))
            emission = rho * p + (1 - rho) * s
            if fixed is None:
                q = float(b @ emission)
            else:
                source = fixed[index][t]
                if type(source) != int or not 0 <= source < 29:
                    raise ValueError('SOURCE_RANGE')
                q = float(emission[source])
            if not 0 < q <= 1 or not math.isfinite(q):
                raise ValueError('PROBABILITY')
            bits -= math.log2(q); parent_bits -= math.log2(p)
            if fixed is None:
                posterior = b * emission / q
                eta = sigmoid(float(model.theta[127:] @ xw)) if kind == 'LEARNED_WRITE' else .5
                b = posterior if jong is None else (1 - eta) * posterior
                if jong is not None: b[jong + 1] += eta
                if abs(float(b.sum()) - 1) > 1e-10:
                    raise ValueError('STATE_NORMALIZATION')
            history = (history + (atom,))[-2:]
        result.append({'doc': doc['doc'], 'events': len(records),
                       'raw_bits': bits, 'parent_bits': parent_bits})
    events = sum(row['events'] for row in result)
    if not events: raise ValueError('EMPTY_SCORE')
    bits = sum(row['raw_bits'] for row in result)
    return {'documents': result, 'events': events, 'raw_bits': bits,
            'bpc_including_eos': bits / events, 'truncated': False}

def freeze(path, model, kind, provenance):
    """Exclusive-create JSON artifact; never overwrite a frozen model."""
    if kind not in KINDS or model.theta.shape != (317,) or not np.isfinite(model.theta).all():
        raise ValueError('MODEL')
    if kind != 'LEARNED_WRITE' and np.any(model.theta[127:] != 0):
        raise ValueError('UNUSED_WRITE_PARAMETERS')
    payload = {'schema': 1, 'kind': kind, 'ridge': model.ridge,
               'theta': model.theta.tolist(), 'provenance': provenance}
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    with Path(path).open('xb') as stream: stream.write(raw)
    return hashlib.sha256(raw).hexdigest()

def reload(path, expected_hash, expected_kind):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('FROZEN_HASH_MISMATCH')
    payload = json.loads(raw)
    if payload['schema'] != 1 or payload['kind'] != expected_kind:
        raise ValueError('FROZEN_SCHEMA_KIND')
    model = make_objective(expected_kind, payload['ridge'])
    model.theta = np.asarray(payload['theta'], dtype=np.float64)
    if model.theta.shape != (317,) or not np.isfinite(model.theta).all():
        raise ValueError('FROZEN_PARAMETERS')
    if expected_kind != 'LEARNED_WRITE' and np.any(model.theta[127:] != 0):
        raise ValueError('UNUSED_WRITE_PARAMETERS')
    return model, payload['provenance']
