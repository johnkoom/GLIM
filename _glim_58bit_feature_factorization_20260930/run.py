"""Exact feature-partition audit; no natural data or model training."""
import hashlib
import json
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import glim_encoder as ge


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    chars = [chr(c) for c in range(0xAC00, 0xD7A4)]
    codes = [ge.encode_syllable(c) for c in chars]
    roles = [ge.decompose_syllable(c) for c in chars]
    assert len(chars) == 11172
    assert all(c is not None and len(c) == 58 for c in codes)
    assert len(set(codes)) == len(codes)

    widths = [ge.CHO_LEN_BITS + ge.CHO_SLOT_BITS,
              ge.JUNG_LEN_BITS + ge.JUNG_SLOT_BITS,
              ge.JONG_LEN_BITS + ge.JONG_SLOT_BITS]
    assert widths == [21, 14, 23] and sum(widths) == 58
    starts = [0, widths[0], widths[0] + widths[1]]

    bitvectors = [bytes(int(c[p]) for c in codes) for p in range(58)]
    constants = [p for p, v in enumerate(bitvectors) if v.count(1) in (0, len(v))]
    exact_groups = {}
    complement_groups = {}
    bit_roles = {}
    for p, vector in enumerate(bitvectors):
        if p in constants:
            continue
        exact_groups.setdefault(vector, []).append(p)
        inverted = bytes(1 - v for v in vector)
        complement_groups.setdefault(min(vector, inverted), []).append(p)
        matches = []
        for role_idx, name in enumerate(('cho', 'jung', 'jong')):
            mapping = {}
            for role, bit in zip(roles, vector):
                old = mapping.setdefault(role[role_idx], bit)
                if old != bit:
                    break
            else:
                matches.append(name)
        bit_roles[str(p)] = matches

    # Each field table is learned only from the corresponding role value.
    field_tables = []
    for role_idx, values in enumerate((ge.CHOSUNG_LIST, ge.JUNGSUNG_LIST, ge.JONGSUNG_LIST)):
        table = {}
        lo, hi = starts[role_idx], starts[role_idx] + widths[role_idx]
        for role, code in zip(roles, codes):
            field = code[lo:hi]
            old = table.setdefault(role[role_idx], field)
            assert old == field
        assert len(table) == len(values)
        field_tables.append(table)

    reconstruct_errors = sum(
        ''.join(field_tables[i][role[i]] for i in range(3)) != code
        for role, code in zip(roles, codes)
    )
    report = {
        'kind': 'EXACT_REPRESENTATION_AUDIT',
        'input': {'syllables': len(chars), 'glim_bits_per_syllable': 58,
                  'jamo_role_sizes': [19, 21, 28], 'field_widths': widths},
        'encoder_sha256': sha256(ROOT / 'glim_encoder.py'),
        'goal_sha256': sha256(ROOT / 'GLIM_DEFAULT_GOAL.md'),
        'unique_codewords': len(set(codes)),
        'constant_positions': constants,
        'nonconstant_positions': len(bit_roles),
        'unique_exact_nonconstant_predicates': len(exact_groups),
        'unique_nonconstant_partitions_mod_complement': len(complement_groups),
        'exact_duplicate_groups': [v for v in exact_groups.values() if len(v) > 1],
        'same_partition_groups': [v for v in complement_groups.values() if len(v) > 1],
        'bit_roles': bit_roles,
        'all_nonconstant_bits_single_role_local': all(len(v) == 1 for v in bit_roles.values()),
        'field_lookup_entries': [len(t) for t in field_tables],
        'field_lookup_payload_bits': sum(len(v) for t in field_tables for v in t.values()),
        'full_code_reconstruction_errors': reconstruct_errors,
    }
    (HERE / 'RESULT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: report[k] for k in (
        'unique_codewords', 'nonconstant_positions', 'unique_exact_nonconstant_predicates',
        'unique_nonconstant_partitions_mod_complement',
        'all_nonconstant_bits_single_role_local', 'full_code_reconstruction_errors')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
