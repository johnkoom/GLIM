"""Finite representation proof; no corpus, fitting, or benchmark."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from glim_encoder import encode_syllable


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    protected = [ROOT/'glim_encoder.py', ROOT/'GLIM_DEFAULT_GOAL.md']
    hashes = {str(p): digest(p) for p in protected}
    start = {'protected': hashes, 'contract_sha256': digest(HERE/'CONTRACT.md'),
             'proof_sha256': digest(Path(__file__)), 'natural_training': False}
    (HERE/'START.json').write_text(json.dumps(start, indent=2), encoding='utf8')
    chars = [chr(c) for c in range(0xAC00, 0xD7A4)]
    codes = {c: int(encode_syllable(c), 2) for c in chars}
    inverse = {v: c for c, v in codes.items()}
    assert len(inverse) == 11172
    a, b = ['가', '너'], ['거', '나']
    def bit_sums(items, anchor=0):
        return [sum(((codes[c] ^ anchor) >> i) & 1 for c in items) for i in range(58)]
    assert bit_sums(a) == bit_sums(b)
    assert Counter(a) != Counter(b)
    for anchor in codes.values():
        assert bit_sums(a, anchor) == bit_sums(b, anchor)
    # Each role contains its length field as well as payload; replace them together.
    definitions = [(37, 21, '가', '나'), (23, 14, '가', '거')]
    rules = []
    for shift, width, ca, cb in definitions:
        mask = ((1 << width)-1) << shift
        rules.append((mask, codes[ca] & mask, codes[cb] & mask))
    def bit_apply(code, chosen):
        for i in chosen:
            mask, va, vb = rules[i]
            value = code & mask
            if value == va:
                code = (code & ~mask) | vb
            elif value == vb:
                code = (code & ~mask) | va
        return code
    # Independent reference uses Unicode role indices, not canonical codes or masks.
    def scalar_apply(c, chosen):
        n = ord(c)-0xAC00
        cho, jung, jong = n//588, (n%588)//28, n%28
        if 0 in chosen:
            cho = 2 if cho == 0 else 0 if cho == 2 else cho
        if 1 in chosen:
            jung = 4 if jung == 0 else 0 if jung == 4 else jung
        return chr(0xAC00+cho*588+jung*28+jong)
    checked = []
    for chosen in [(0,), (1,), (0,1)]:
        outputs = []
        mass = Counter()
        original_mass = 0
        for i,c in enumerate(chars):
            out_code = bit_apply(codes[c], chosen)
            out = inverse[out_code]
            assert out == scalar_apply(c, chosen)
            assert bit_apply(out_code, chosen) == codes[c]
            outputs.append(out)
            weight = i%17+1
            mass[out] += weight
            original_mass += weight
        assert len(set(outputs)) == 11172
        assert sum(mass.values()) == original_mass
        checked.append({'roles':chosen, 'legal_bijective_involution':True,
                        'scalar_matches':11172, 'integer_mass':original_mass})
    transformed = Counter(inverse[bit_apply(codes[c], (0,))] for c in a)
    assert transformed == Counter(b)
    assert transformed != Counter(a)
    assert all(digest(p) == hashes[str(p)] for p in protected)
    result = {'status':'PASS_REPRESENTATION_ONLY',
              'same_marginals_different_joint':{'left':a, 'right':b,
                  'xor_anchors_checked':11172, 'bit_columns':58},
              'transforms':checked, 'total_scalar_comparisons':33516,
              'identity_differs_from_transport':True,
              'protected_hashes_unchanged':True,
              'natural_learning_tested':False, 'speed_advantage_tested':False,
              'originality_proven':False, 'stage2_percent':83}
    (HERE/'RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
