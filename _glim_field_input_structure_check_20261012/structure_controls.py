"""Structure controls; no corpus reads, imports of runners, or fitting."""
import hashlib
import json
import random
from routes import FieldCodec

SHUFFLE_SEED = 20261012

def shuffled_book(native_book):
    """One fixed glyph permutation, preserving the legal field product.

    Do not pass this book into the original parent namespace. Only the route
    groups and controller observations change; raw parent counts stay frozen.
    """
    codes = list(native_book['native58'])
    FieldCodec({'native58': codes})
    random.Random(SHUFFLE_SEED).shuffle(codes)
    FieldCodec({'native58': codes})
    digest = hashlib.sha256(json.dumps(codes, separators=(',', ':')).encode()).hexdigest()
    return {'native58': codes}, {'seed': SHUFFLE_SEED, 'permutation_sha256': digest,
                                  'parent_namespace_changed': False}

def jamo_records(prepared, native_codec):
    """Decode observations to Unicode-derived C/V/T, retaining frozen routes.

    This is input adaptation only. The separate JamoObjective implements its
    own feature extraction and complete-document filtering/derivatives.
    """
    decode = {code: 0xAC00 + i for i, code in enumerate(native_codec.codes)}
    output = []
    for doc in prepared:
        converted = []
        for atom, source, p, routes in doc['records']:
            if type(atom) == int:
                if atom not in decode:
                    raise ValueError('UNKNOWN_NATIVE_CODE')
                scalar = decode[atom]; index = scalar - 0xAC00
                if native_codec.source(scalar) != source:
                    raise ValueError('NATIVE_SOURCE_MISMATCH')
                value = ('J', index // 588, (index // 28) % 21, index % 28)
            else:
                if source is not None:
                    raise ValueError('NONHAN_SOURCE')
                value = atom
            converted.append((value, source, p, tuple(routes)))
        output.append(dict(doc, records=converted))
    return output

def assert_same_parent(native, shuffled):
    """Verify every document, event and raw-parent probability before fit."""
    if len(native) != len(shuffled): raise ValueError('DOCUMENT_ALIGNMENT')
    for left, right in zip(native, shuffled):
        if left['doc'] != right['doc'] or len(left['records']) != len(right['records']):
            raise ValueError('DOCUMENT_ALIGNMENT')
        for a, b in zip(left['records'], right['records']):
            if a[2] != b[2]: raise ValueError('PARENT_R_CHANGED')
            if (a[0] == ('EOS',)) != (b[0] == ('EOS',)):
                raise ValueError('EOS_ALIGNMENT')
            if a[1] is None and (a[0] != b[0] or a[3] != b[3]):
                raise ValueError('NONHAN_CHANGED')
