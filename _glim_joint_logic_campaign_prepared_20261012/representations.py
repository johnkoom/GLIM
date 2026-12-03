"""Information-equivalent Han representations; no corpus access on import."""
from core import Codec, EOS, valid_symbol


class JamoCodec:
    width = 71

    def observation(self, y):
        if not valid_symbol(y):
            raise ValueError('INVALID_SCALAR')
        if 0xAC00 <= y <= 0xD7A3:
            index = y - 0xAC00
            c, v, t = index // 588, index // 28 % 21, index % 28
            return (1 << c) | (1 << (19 + v)) | (1 << (40 + t)) | (1 << 68)
        if y == EOS:
            return 1 << 70
        return (1 << 69) if chr(y).isspace() else 0


class IntegerCodec:
    width = 17

    def observation(self, y):
        if not valid_symbol(y):
            raise ValueError('INVALID_SCALAR')
        if 0xAC00 <= y <= 0xD7A3:
            return y - 0xAC00 | (1 << 14)
        if y == EOS:
            return 1 << 16
        return (1 << 15) if chr(y).isspace() else 0


def feature_bank(codec, documents):
    """Remove only constants; retain duplicate predicates to avoid hidden tying.

    Search opportunities, literal counts and compute can differ across encodings;
    this is not an equal effective-capacity claim.
    """
    values = [codec.observation(y) for _, ys in documents for y in ys]
    if not values:
        raise ValueError('EMPTY_FEATURE_TRAINING')
    some, every = 0, (1 << codec.width) - 1
    for value in values:
        some |= value
        every &= value
    variable = some & ~every
    return [bit for bit in range(codec.width) if variable >> bit & 1]
