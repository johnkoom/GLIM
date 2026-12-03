"""Independent serializer and truth-table recomputation for RESULT.json."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import glim_encoder as ge


def serialize_field(payload, width, length_width):
    assert len(payload) <= width
    return format(len(payload), f'0{length_width}b') + payload + '0' * (width - len(payload))


def main():
    result = json.loads((HERE / 'RESULT.json').read_text(encoding='utf8'))
    assert result['encoder_sha256'] == hashlib.sha256((ROOT / 'glim_encoder.py').read_bytes()).hexdigest()
    assert result['goal_sha256'] == hashlib.sha256((ROOT / 'GLIM_DEFAULT_GOAL.md').read_bytes()).hexdigest()
    cho = {x: serialize_field(ge.CONSONANT_BITS[x], 16, 5) for x in ge.CHOSUNG_LIST}
    jung = {x: serialize_field(ge.VOWEL_BITS[x], 10, 4) for x in ge.JUNGSUNG_LIST}
    jong = {'': serialize_field('', 18, 5)}
    jong.update({x: serialize_field(ge.get_consonant_bits(x), 18, 5)
                 for x in ge.JONGSUNG_LIST if x})
    assert (len(cho), len(jung), len(jong)) == (19, 21, 28)
    direct_codes = []
    encoder_mismatches = 0
    for ci, cfield in enumerate(cho.values()):
        for ji, jfield in enumerate(jung.values()):
            for ki, kfield in enumerate(jong.values()):
                char = chr(0xAC00 + ci * 588 + ji * 28 + ki)
                direct = cfield + jfield + kfield
                direct_codes.append(direct)
                encoder_mismatches += direct != ge.encode_syllable(char)
    assert len(direct_codes) == 11172
    bitvectors = [bytes(int(code[p]) for code in direct_codes) for p in range(58)]
    constants = [p for p, v in enumerate(bitvectors) if len(set(v)) == 1]
    exact = {v for p, v in enumerate(bitvectors) if p not in constants}
    partitions = {min(v, bytes(1 - x for x in v)) for v in exact}
    bit_roles = {}
    role_lists = (ge.CHOSUNG_LIST, ge.JUNGSUNG_LIST, ge.JONGSUNG_LIST)
    for p in range(58):
        if p in constants:
            continue
        dependent = []
        for ri, values in enumerate(role_lists):
            # For each selected role value, all combinations of the other roles must agree.
            if all(len({int(code[p]) for index, code in enumerate(direct_codes)
                        if (index // 588 if ri == 0 else (index // 28) % 21 if ri == 1 else index % 28) == vi}) == 1
                   for vi in range(len(values))):
                dependent.append(('cho', 'jung', 'jong')[ri])
        bit_roles[str(p)] = dependent
    checks = {
        'encoder_mismatches': encoder_mismatches,
        'unique_codewords': len(set(direct_codes)),
        'constant_positions': constants,
        'nonconstant_positions': len(bit_roles),
        'unique_exact_nonconstant_predicates': len(exact),
        'unique_nonconstant_partitions_mod_complement': len(partitions),
        'bit_roles': bit_roles,
        'field_lookup_payload_bits': sum(map(len, cho.values())) + sum(map(len, jung.values())) + sum(map(len, jong.values())),
    }
    for key, actual in checks.items():
        if key == 'encoder_mismatches':
            assert actual == 0
        else:
            assert actual == result[key], key
    assert result['all_nonconstant_bits_single_role_local']
    assert result['full_code_reconstruction_errors'] == 0
    output = {'verdict': 'PASS', 'independent_serializer_checks': checks,
              'all_syllables_checked': len(direct_codes)}
    (HERE / 'INDEPENDENT_AUDIT.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'verdict': 'PASS', 'all_syllables_checked': len(direct_codes),
                      'encoder_mismatches': encoder_mismatches}, ensure_ascii=False))


if __name__ == '__main__':
    main()
