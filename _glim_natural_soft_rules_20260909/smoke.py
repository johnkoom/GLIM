"""Exact checks before any natural-model fit or evaluation."""
import hashlib
import json
import math
import random
from pathlib import Path
from core import Base, BitRules, Codec, N, U, EOS, events, lse, onebits, predict, g

HERE = Path(__file__).resolve().parent


def main():
    assert not (HERE/'SMOKE.json').exists()
    for p in HERE.glob('*.py'): compile(p.read_text(encoding='utf8'),str(p),'exec')
    rng = random.Random(96092)
    maxerr = 0.
    for name in ('TRUE58','JAMO15','ID14','SHUFFLE58'):
        codec = Codec(name)
        book = [codec.encode(i) for i in range(N)]
        assert len(set(book)) == N
        assert all(codec.decode(code)==i for i,code in enumerate(book))
        if name=='TRUE58':
            assert all(g.encode_syllable(chr(0xAC00+i)) == format(code,'058b') for i,code in enumerate(book))
        features = [tuple(onebits(code)) for code in book]
        for _ in range(6):
            odds = [rng.uniform(-3,3) for _ in range(codec.width)]
            fast,_ = codec.normalizer(odds)
            reference = lse(sum(odds[b] for b in bits) for bits in features)
            maxerr = max(maxerr,abs(fast-reference))
            assert abs(fast-reference) < 1e-11
    rows = [dict(document_id=str(i),paragraph_id=str(i),text=t) for i,t in enumerate(
        ('가나다 간다.','가 갔다!','뿕각 A🙂','끝',''))]
    ev = list(events(rows))
    assert len(ev) == sum(len(r['text'])+1 for r in rows)
    assert sum(e[2]==EOS for e in ev)==len(rows)
    base = Base()
    for group,prev,y,_ in ev: base.observe(group,y)
    unseen = 0x10FFFF
    assert unseen not in base.count
    for group in range(16):
        mass = sum(base.prob(group,y) for y in base.count)+(U-len(base.count))*base.prob(group,unseen)
        assert abs(mass-1)<1e-12 and base.prob(group,unseen)>0 and base.prob(group,EOS)>0
    merges = 0
    for name in ('TRUE58','JAMO15','ID14','SHUFFLE58','TRUE58_NO_RELATION'):
        m, left, right = [BitRules(name) for _ in range(3)]
        observations = [(rng.randrange(4),rng.randrange(N),rng.randrange(N)) for _ in range(100)]
        for i,o in enumerate(observations):
            m.observe(*o)
            (left if i%2 else right).observe(*o)
        combined = [[[a+b for a,b in zip(x,y)] for x,y in zip(p,q)]
                    for p,q in zip(left.counts,right.counts)]
        assert m.counts == combined
        merges += 1
        probs = [m.prob(2,13,i,1.) for i in range(N)]
        assert min(probs)>0 and abs(sum(probs)-1)<1e-10
        # Full distribution mass: only the Hangul conditional changes.
        context = 10
        h = base.hmass(context)
        for mix in (0.,.5,1.):
            hp = sum((1-mix)*base.prob(context,0xAC00+i)+mix*h*p for i,p in enumerate(probs))
            for i in range(0,N,173):
                actual = predict(base,m,name,dict(scale=1.,mixes=[mix]*4),
                                 (context,0xAC00+13,0xAC00+i,'x'))
                expected = (1-mix)*base.prob(context,0xAC00+i)+mix*h*probs[i]
                assert abs(actual-expected)<1e-12
            assert abs(hp-h)<1e-10
            assert abs(hp+(1-h)-1)<1e-10
    result = dict(status='PASS_EXACT_SMALL_MODEL_CHECKS', codec_roundtrips=4*N,
        canonical_encoder_matches=N, full_enumerated_normalizers=24,
        max_log_normalizer_error=maxerr, merged_frequency_tables=merges,
        full_support_positive_normalized_models=5, raw_and_eos_event_count=len(ev),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    (HERE/'SMOKE.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__': main()
