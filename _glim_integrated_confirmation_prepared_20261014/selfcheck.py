"""Fixed synthetic integration checks only; no natural document evaluation."""
import json, math
from campaign import HERE, ARMS, load_assets, load_model, records, score, jamo_records, assert_same_parent, compare

def main():
    c = json.loads((HERE / 'CONTRACT.json').read_text(encoding='utf-8'))
    parent, native, mixed, ns, counts = load_assets(c)
    raw = [(1, [*map(ord, '가각 나낙 가갂 123\n끝.'), 0x110000]),
           (2, [*map(ord, '새 값 낯선字 ㄱ ᄀ!'), 0x110000])]
    a = records(raw, parent, counts['native'], native, ns)
    b = records(raw, parent, counts['shuffle'], mixed, ns)
    assert_same_parent(a, b); j = jamo_records(a, native)
    output = {}
    for name in ARMS:
        model, kind = load_model(name, c)
        before = model.theta.copy()
        result = model.evaluate(j, derivatives=False) if name == 'JAMO' else score(model, b if name == 'SHUFFLE' else a, kind)
        assert (model.theta == before).all()
        assert result['events'] == sum(len(ys) for _, ys in raw)
        assert all(math.isfinite(d['raw_bits']) and d['raw_bits'] >= 0 for d in result['documents'])
        output[name] = result
    identity = compare(output['NATIVE']['documents'], output['NATIVE']['documents'])
    assert identity['delta_bpc'] == 0 and identity['bootstrap_95'] == [0., 0.]
    load_assets(c)
    print('PASS: eight frozen arms, full synthetic documents/EOS/non-Han, unchanged parameters, aligned comparisons; no natural scoring.')

if __name__ == '__main__': main()
