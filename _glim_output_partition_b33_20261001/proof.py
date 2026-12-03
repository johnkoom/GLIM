"""Exact legal codeword query quotient and a frozen-parent output limitation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import hashlib,itertools,json,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
OLD=[1,18,23,34,38,53]; LEGAL=0x110000-2048+1


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    start=time.perf_counter(); lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    strings=[encode_syllable(chr(0xac00+i)) for i in range(11172)]; values=[int(s,2) for s in strings]
    X=np.asarray([[(v>>i)&1 for i in range(58)] for v in values],dtype=np.uint8)
    direct=np.asarray([[int(c) for c in reversed(s)] for s in strings],dtype=np.uint8)
    assert np.array_equal(X,direct) and len(set(values))==11172
    witness=[ord(c)-0xac00 for c in ('가','거')]
    assert values[witness[0]]!=values[witness[1]] and np.array_equal(X[witness[0],OLD],X[witness[1],OLD])
    oldcode=X[:,OLD]@np.asarray([1<<i for i in range(6)]); sizes=np.bincount(oldcode,minlength=64)
    reps=[]; rules=[]; equivalences={}
    for bit in range(58):
        column=X[:,bit]
        if np.all(column==column[0]): rules.append(dict(bit=bit,forced=int(column[0]))); continue
        raw=column.tobytes(); opposite=(1-column).tobytes(); key=min(raw,opposite)
        if key not in equivalences: equivalences[key]=bit; reps.append(bit)
        representative=equivalences[key]; complement=bool(column[0]!=X[0,representative])
        assert np.array_equal(column,X[:,representative]^int(complement))
        rules.append(dict(bit=bit,representative=representative,complement=complement))
    rebuilt=np.empty_like(X)
    for rule in rules:
        rebuilt[:,rule['bit']]=rule['forced'] if 'forced' in rule else X[:,rule['representative']]^int(rule['complement'])
    assert np.array_equal(rebuilt,direct)
    signatures=[tuple(row) for row in X[:,reps]]; assert len(set(signatures))==11172
    distinguishing=[bit for bit in reps if X[witness[0],bit]!=X[witness[1],bit]]; assert distinguishing
    for reference in (0,witness[1],11171):
        for rule in rules:
            original=direct[:,rule['bit']]^direct[reference,rule['bit']]
            compact=np.zeros(11172,dtype=np.uint8) if 'forced' in rule else X[:,rule['representative']]^X[reference,rule['representative']]
            assert np.array_equal(original,compact)
    # Positive distribution over every legal scalar+EOS, accounted by legal bit partitions.
    uniform_rest=.02/(LEGAL-2); parent_han=np.full(11172,uniform_rest); parent_han[witness]=.49
    nonhan_mass=(LEGAL-11172)*uniform_rest; reference=0
    flags=X[:,OLD]^X[reference,OLD]; flagcode=flags@np.asarray([1<<i for i in range(6)])
    group_mass=np.bincount(flagcode,weights=parent_han,minlength=64); group_mass[0]+=nonhan_mass
    assert abs(group_mass.sum()-1)<1e-12 and np.all(parent_han>0) and nonhan_mass>0
    class_flags=np.asarray([[(c>>i)&1 for i in range(6)] for c in range(64)])
    coefficients=np.asarray(list(itertools.product((-1.,0.,1.),repeat=6)))
    norm_group=np.exp(coefficients@class_flags.T)@group_mass
    norm_direct=np.exp(coefficients@flags.T)@parent_han+nonhan_mass
    assert np.allclose(norm_group,norm_direct,atol=1e-10,rtol=1e-12)
    pa=.49*np.exp(coefficients@flags[witness[0]])/norm_group
    pb=.49*np.exp(coefficients@flags[witness[1]])/norm_group
    assert np.array_equal(pa,pb) and np.all(pa>0) and np.all(pa<=.5+1e-12)
    # An arbitrary mixture of two permitted predictions also keeps the witness odds.
    assert np.array_equal(.3*pa+.7*pa[::-1],.3*pb+.7*pb[::-1])
    codec=dict(representatives=reps,rules=rules); (HERE/'CODEC_QUERY_REGISTRY.json').write_text(json.dumps(codec,indent=2),encoding='utf8')
    report=dict(status='PASS_READ_LIMIT_AND_CODEC_QUOTIENT',canonical_glyphs=11172,raw_bits=58,old_query_bits=OLD,
        old_signature_classes=int((sizes>0).sum()),old_collision_glyphs=int(sizes[sizes>1].sum()),old_largest_class=int(sizes.max()),
        forced_coordinates=sum('forced' in r for r in rules),compiled_distinct_query_count=len(reps),compiled_representatives=reps,
        lossless_compiled_signatures=11172,full_codeword_reconstruction='PASS',all_alias_target_reference_XOR_equivalence='PASS',
        witness=dict(glyphs=['가','거'],old_signature=X[witness[0],OLD].tolist(),retained_distinguishing_coordinates=distinguishing,
                     equal_parent_odds_preserved=True,tested_theta_vectors=len(coefficients),max_witness_probability=float(pa.max()),legal_output_count=LEGAL),
        independent_string_integer_and_direct_mass_checks='PASS',registry_sha256=sha(HERE/'CODEC_QUERY_REGISTRY.json'),seconds=time.perf_counter()-start,
        claim='Current six-output-query expressiveness limit and lossless legal query equivalence; no natural LM or efficiency win.')
    (HERE/'RESULT.json').write_text(json.dumps(report,indent=2),encoding='utf8'); print(json.dumps(report))


if __name__=='__main__': main()
