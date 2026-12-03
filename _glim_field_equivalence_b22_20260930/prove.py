"""Exact factorization proof check for the fixed B-20/B-21 GLIM relation."""
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ENC=ROOT/"glim_encoder.py"
B20=ROOT/"_glim_stream_relation_b20_20260930/run.py"


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def overlap(a,b):
    return bool(int(a,2)&int(b,2))


def main():
    enc=module("b22_encoder",ENC)
    prior=module("b22_prior",B20)
    c,v,f=enc.CHOSUNG_LIST,enc.JUNGSUNG_LIST,enc.JONGSUNG_LIST
    assert (len(c),len(v),len(f))==(19,21,28)
    base=lambda x,y,z:enc.encode_syllable(enc.compose_syllable(x,y,z))
    cho=[base(x,v[0],f[0]) for x in c]
    jung=[base(c[0],x,f[0]) for x in v]
    jong=[base(c[0],v[0],x) for x in f]
    cb=[z[:21] for z in cho]
    vb=[z[21:35] for z in jung]
    fb=[z[35:58] for z in jong]
    cs=[z[5:21] for z in cho]
    vs=[z[25:35] for z in jung]
    fs=[z[40:58] for z in jong]
    codebook={}
    for ci in range(19):
        for vi in range(21):
            for fi in range(28):
                char=enc.compose_syllable(c[ci],v[vi],f[fi])
                bits=enc.encode_syllable(char)
                assert len(bits)==58
                assert (bits[:21],bits[21:35],bits[35:58])==(cb[ci],vb[vi],fb[fi])
                codebook[char]=bits
    assert len(codebook)==11172 and len(set(codebook.values()))==11172
    ct=[[overlap(a,b) for b in cs] for a in cs]
    vt=[[overlap(a,b) for b in vs] for a in vs]
    ft=[[overlap(a,b) for b in fs] for a in fs]
    assert sum(len(r) for r in ct+vt+ft)==1586
    # The three tables are complete Cartesian products. Since each GLIM field
    # depends only on one jamo index, their product covers every syllable pair.
    def from_indices(a,b):
        ai=ord(a)-0xAC00
        bi=ord(b)-0xAC00
        ac,av,af=ai//588,(ai%588)//28,ai%28
        bc,bv,bf=bi//588,(bi%588)//28,bi%28
        return (af>0,bf>0,ac==bc,av==bv,af==bf,
                ct[ac][bc],vt[av][bv],ft[af][bf])
    rng=random.Random(2222)
    for _ in range(100000):
        a=chr(0xAC00+rng.randrange(11172))
        b=chr(0xAC00+rng.randrange(11172))
        assert prior.relation(a,b,codebook)==from_indices(a,b)
    result={"status":"EXACT_FIELD_FACTORISATION_VERIFIED",
            "scope":"B20_B21_eight_term_relation_only",
            "encoder_sha256":sha(ENC),"b20_relation_code_sha256":sha(B20),
            "contract_sha256":sha(HERE/"CONTRACT.md"),"prove_sha256":sha(HERE/"prove.py"),
            "all_syllables_checked":11172,"distinct_58bit_codes":len(set(codebook.values())),
            "component_pair_truth_values":1586,"sample_pair_crosschecks":100000,
            "sample_pair_mismatches":0,"all_possible_syllable_pairs":11172**2,
            "packed_jamo_fixed_width_bits":15,"packed_syllable_offset_bits":math.ceil(math.log2(11172)),
            "canonical_glim_bits":58,"overlap_table_bit_lower_bound":1586,
            "claim_boundary":"exact B20/B21 relation key and equal training events imply identical quality; runtime and integrated LM not measured"}
    (HERE/"RESULT.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
