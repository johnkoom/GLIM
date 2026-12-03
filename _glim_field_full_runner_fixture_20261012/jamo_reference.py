"""Independent C/V/T one-hot learner. Does not import GLIM learner/training.

It implements the same statistical 29-state memory family with different
observed features. Numeric posterior arrays are not glyph embedding tables.
"""
import math
import numpy as np

READ = 147
WRITE = 220
PARAMETERS = READ + WRITE

def observed_features(value):
    result = [0.] * 73
    if value is None: category = 0
    elif isinstance(value, tuple) and len(value) == 4 and value[0] == 'J':
        _, c, v, t = value
        if any(type(x) != int for x in (c, v, t)) or not (0 <= c < 19 and 0 <= v < 21 and 0 <= t < 28):
            raise ValueError('JAMO_RANGE')
        result[c] = 1.; result[19+v] = 1.; result[40+t] = 1.; category = 1
    elif value == ('EOS',): category = 3
    elif isinstance(value, tuple) and len(value) == 2 and value[0] == 'U':
        category = 2 if chr(value[1]).isspace() else 4
    else: raise ValueError('JAMO_OBSERVATION')
    result[68+category] = 1.
    return result

def controller_features(previous, current):
    last = previous[-1] if previous else None
    older = previous[-2] if len(previous) >= 2 else None
    tail = observed_features(last) + observed_features(older)
    return np.asarray([1.] + tail), np.asarray([1.] + observed_features(current) + tail)

def probability(z):
    if z >= 0: return 1. / (1. + math.exp(-z))
    e = math.exp(z); return e / (1. + e)

class JamoObjective:
    def __init__(self, ridge=.001):
        self.ridge = ridge
        self.theta = np.zeros(PARAMETERS, dtype=np.float64)

    def evaluate(self, prepared, derivatives=True):
        if not 0 < len(prepared) <= 13: raise ValueError('DOCUMENT_COUNT')
        if self.theta.shape != (PARAMETERS,) or not np.isfinite(self.theta).all():
            raise ValueError('PARAMETERS')
        gradient = np.zeros(PARAMETERS) if derivatives else None
        documents = []
        for doc in prepared:
            rows = doc['records']
            if not rows or rows[-1][0] != ('EOS',) or any(r[0] == ('EOS',) for r in rows[:-1]):
                raise ValueError('COMPLETE_DOCUMENT_EOS_REQUIRED')
            if len(rows) > 4096: raise RuntimeError('EVENT_CAP_NO_TRUNCATION')
            weights = np.zeros(29); weights[0] = 1.
            sensitivities = np.zeros((29, PARAMETERS)) if derivatives else None
            history = []; bits = 0.
            for value, target_source, parent, routes in rows:
                legal = np.asarray(routes, dtype=np.float64)
                if legal.shape != (29,) or not np.isfinite(legal).all() or np.any(legal <= 0) or np.any(legal > 1) or legal[0] != parent:
                    raise ValueError('LEGAL_ROUTES')
                is_han = isinstance(value, tuple) and value[0] == 'J'
                if is_han:
                    if type(target_source) != int or not 0 <= target_source < 28: raise ValueError('SOURCE_RANGE')
                elif target_source is not None or np.any(legal != parent):
                    raise ValueError('NONHAN_PARENT')
                read_x, write_x = controller_features(history, value)
                read = probability(float(self.theta[:READ] @ read_x))
                write = probability(float(self.theta[READ:] @ write_x))
                if not 0 < read < 1 or not 0 < write < 1: raise ValueError('CONTROLLER_SATURATION')
                emissions = read * parent + (1-read) * legal
                normalizer = float(weights @ emissions)
                if not 0 < normalizer <= 1 or not math.isfinite(normalizer): raise ValueError('NORMALIZER')
                posterior = weights * emissions / normalizer
                if derivatives:
                    read_derivative = np.zeros(PARAMETERS)
                    read_derivative[:READ] = read * (1-read) * read_x
                    emission_derivative = (parent-legal)[:,None] * read_derivative[None,:]
                    normalizer_derivative = sensitivities.T @ emissions + weights @ emission_derivative
                    posterior_derivative = (sensitivities * emissions[:,None] + weights[:,None] * emission_derivative) / normalizer
                    posterior_derivative -= posterior[:,None] * (normalizer_derivative/normalizer)[None,:]
                    gradient -= normalizer_derivative / (normalizer * math.log(2))
                if is_han:
                    weights = (1-write) * posterior
                    weights[target_source+1] += write
                    if derivatives:
                        write_derivative = np.zeros(PARAMETERS)
                        write_derivative[READ:] = write * (1-write) * write_x
                        sensitivities = (1-write) * posterior_derivative - posterior[:,None] * write_derivative[None,:]
                        sensitivities[target_source+1] += write_derivative
                else:
                    weights = posterior
                    if derivatives: sensitivities = posterior_derivative
                if abs(float(weights.sum())-1) > 1e-10: raise ValueError('STATE_NORMALIZATION')
                if derivatives and (not np.isfinite(sensitivities).all() or np.max(np.abs(sensitivities.sum(axis=0))) > 1e-8):
                    raise ValueError('SENSITIVITY_NORMALIZATION')
                bits -= math.log2(normalizer)
                history = (history + [value])[-2:]
            documents.append({'doc': doc['doc'], 'events': len(rows), 'raw_bits': bits})
        raw_bits = math.fsum(row['raw_bits'] for row in documents)
        result = {'documents': documents, 'raw_bits': raw_bits,
                  'events': sum(row['events'] for row in documents), 'truncated': False}
        if derivatives:
            result['loss_bits_plus_penalty'] = raw_bits + .5 * self.ridge * float(self.theta @ self.theta)
            result['gradient'] = gradient + self.ridge * self.theta
        return result
