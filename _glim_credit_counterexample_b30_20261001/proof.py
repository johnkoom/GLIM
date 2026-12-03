"""Eight-atom exact probability calculation; no model fitting or natural data."""
import hashlib
import json
import math
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def marginal(rows, indices):
    out = defaultdict(Fraction)
    for row, probability in rows:
        out[tuple(row[i] for i in indices)] += probability
    return out


def entropy(rows, indices):
    return -sum(float(p)*math.log2(float(p))
                for p in marginal(rows, indices).values())


def information(rows, left, right, context=()):
    return (entropy(rows, left+context)+entropy(rows, right+context)
            -entropy(rows, context)-entropy(rows, left+right+context))


def independent_predictive_gain(rows, candidate):
    # Build conditional probabilities directly, without entropy/marginal helpers.
    r_total, ry_total, rc_total, rcy_total = [defaultdict(Fraction) for _ in range(4)]
    for (x, e, z, y), p in rows:
        r, c = (x, e), (x if candidate == 'DUP' else z)
        r_total[r] += p
        ry_total[r, y] += p
        rc_total[r, c] += p
        rcy_total[r, c, y] += p
    gain = 0.0
    for (x, e, z, y), p in rows:
        r, c = (x, e), (x if candidate == 'DUP' else z)
        parent = ry_total[r, y] / r_total[r]
        augmented = rcy_total[r, c, y] / rc_total[r, c]
        gain += float(p)*math.log2(float(augmented/parent))
    return gain


def main():
    started = time.perf_counter()
    cases = {}
    for name in ('RESIDUAL', 'NULL'):
        rows = []
        for x in range(2):
            for e in range(2):
                for z in range(2):
                    p = Fraction(1, 4)*(Fraction(1, 10) if e else Fraction(9, 10))
                    y = x ^ (e & z) if name == 'RESIDUAL' else x
                    rows.append(((x, e, z, y), p))
        assert sum(p for _, p in rows) == 1 and len(rows) == 8
        result = {}
        for candidate, i in (('DUP', 0), ('RES', 2)):
            result[candidate] = {
                'unconditional_information_bits': information(rows, (3,), (i,)),
                'parent_conditional_information_bits': information(rows, (3,), (i,), (0, 1)),
                'independent_expected_predictive_gain_bits': independent_predictive_gain(rows, candidate),
            }
            a = result[candidate]
            assert abs(a['parent_conditional_information_bits']-
                       a['independent_expected_predictive_gain_bits']) < 1e-12
        cases[name] = result
    h = lambda p: -p*math.log2(p)-(1-p)*math.log2(1-p)
    residual = cases['RESIDUAL']
    assert abs(residual['DUP']['unconditional_information_bits']-(1-h(.05))) < 1e-12
    assert abs(residual['RES']['unconditional_information_bits']) < 1e-12
    assert abs(residual['DUP']['parent_conditional_information_bits']) < 1e-12
    assert abs(residual['RES']['parent_conditional_information_bits']-.1) < 1e-12
    assert all(abs(v['independent_expected_predictive_gain_bits']) < 1e-12
               for v in cases['NULL'].values())
    result = dict(status='PASS_COUNTEREXAMPLE', cases=cases,
                  atoms_per_case=8, learned_parameters=0, natural_documents=0,
                  seconds=time.perf_counter()-started,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  claim='Selection objectives can disagree; not a natural GLIM performance result.')
    (HERE/'RESULT.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
