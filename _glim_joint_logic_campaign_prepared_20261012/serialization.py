"""JSON-only model freeze/reload; no retraining or executable deserialization."""
from collections import Counter, defaultdict
from core import Codec, Model, Parent, Program, Store, valid_symbol
from representations import JamoCodec, IntegerCodec


def immutable(value):
    return tuple(immutable(x) for x in value) if isinstance(value, list) else value


def counts_from_rows(rows):
    result = Counter()
    for y, n in rows:
        if not valid_symbol(y) or type(n) is not int or n <= 0 or y in result:
            raise ValueError('INVALID_OR_DUPLICATE_FROZEN_COUNT')
        result[y] = n
    return result


def parent_payload(parent):
    return [[name, key, sorted(counts.items())]
            for (name, key), counts in sorted(parent.tables.items(), key=lambda item: repr(item[0]))]


def parent_reload(rows):
    result = Parent([])
    for name, key, counts in rows:
        identity = name, immutable(key)
        if name not in Parent.alphas or identity in result.tables:
            raise ValueError('INVALID_PARENT_LAYER_OR_DUPLICATE_KEY')
        result.tables[identity] = counts_from_rows(counts)
    result.totals = {key: sum(c.values()) for key, c in result.tables.items()}
    return result


def freeze(model):
    codec = model.codec
    if type(codec) is Codec:
        encoding = {'type': 'NATIVE', 'codes': codec.codes}
    elif type(codec) is JamoCodec:
        encoding = {'type': 'JAMO'}
    elif type(codec) is IntegerCodec:
        encoding = {'type': 'INTEGER'}
    else:
        raise ValueError('UNKNOWN_ENCODING')
    return {'schema': 'glim.joint.symbolic.model.v1', 'program': model.program.payload(),
            'encoding': encoding, 'tau': model.tau, 'reset': model.reset,
            'one_step': model.one_step, 'parent': parent_payload(model.parent),
            'counts': [[state, sorted(c.items())] for state, c in sorted(model.counts.items())]}


def reload(payload):
    if payload['schema'] != 'glim.joint.symbolic.model.v1':
        raise ValueError('SCHEMA')
    p = payload['program']
    program = Program(p['width'], tuple(Store(**r) for r in p['stores']),
                      p['read_mask'], p['obs_width']).validate()
    encoding = payload['encoding']
    codecs = {'JAMO': JamoCodec, 'INTEGER': IntegerCodec}
    codec = Codec(encoding['codes']) if encoding['type'] == 'NATIVE' else codecs[encoding['type']]()
    if program.obs_width != codec.width:
        raise ValueError('ENCODING_PROGRAM_WIDTH')
    import math
    tau = payload['tau']
    if not math.isfinite(tau) or tau <= 0 or type(payload['reset']) is not bool or type(payload['one_step']) is not bool:
        raise ValueError('FROZEN_CONFIGURATION')
    model = Model.__new__(Model)
    model.program, model.codec, model.tau = program, codec, tau
    model.reset, model.one_step = payload['reset'], payload['one_step']
    model.parent = parent_reload(payload['parent'])
    model.counts = defaultdict(Counter)
    for state, counts in payload['counts']:
        if type(state) is not int or not 0 <= state < 1 << program.width or state & ~program.read_mask or state in model.counts:
            raise ValueError('INVALID_FROZEN_STATE')
        model.counts[state] = counts_from_rows(counts)
    model.totals = {s: sum(c.values()) for s, c in model.counts.items()}
    return model
