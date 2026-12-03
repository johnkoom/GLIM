"""Independent branch Counters and string-bit extraction; no timing retuning."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as x


def main():
    x.verify_hashes()
    lock = x.read(x.p.PARENT/'MODEL_LOCK.json')
    warm, test, rawtest = x.p.inputs(lock)
    fs = x.p.Features(lock, 'TRUE')
    code = {int(c): format(v, '058b') for c, v in lock['true_codes'].items()}
    bank = [[Counter() for _ in range(4)] for _ in lock['pairs']]
    totals = [[0]*4 for _ in bank]
    shared = x.FactoredBatchShared(fs.pairs, len(fs.keys))
    checked = states = 0
    for stage, events in (('WARM', warm), ('FINAL', test)):
        for h, y in events:
            f = tuple(int(code[h[position]][57-bit]) for position, bit in fs.keys)
            branches = [2*int(code[h[0]][57-a])+int(code[h[1]][57-b]) for a, b in lock['pairs']]
            expected = [(bank[j][g][y], totals[j][g]) for j, g in enumerate(branches)]
            assert shared.query_all(f, y) == expected
            checked += len(expected)
            for j, g in enumerate(branches):
                bank[j][g][y] += 1
                totals[j][g] += 1
            shared.update(f, y)
        original = x.read(x.p.PARENT/f'{stage}_STATE.json')
        for j, rows in enumerate(bank):
            for g, row in enumerate(rows):
                assert dict(row) == {int(k): v for k, v in original['groups']['TRUE'][j][g].items()}
                assert totals[j][g] == sum(row.values())
                states += 1
        assert x.p.statecheck(shared, original) > 0
    # The inherited update and single-query implementations have not been replaced.
    assert x.FactoredBatchShared.update is x.p.Factored.update
    assert x.FactoredBatchShared.query is x.p.Factored.query
    assert x.DirectBatch.update is x.p.Direct.update
    result = x.read(x.HERE/'RESULT.json')
    assert result['hh_events'] == len(warm)+len(test) == 20022
    assert checked == 20022*64
    assert result['query_dictionary_gets']['FACTORED_BATCH_SHARED'] == 20022*(1+75+64)
    # Verify lossless frozen full probability independently against the historical direct model.
    st = x.p.reader.State(x.read(x.p.PARENT/'WARM_STATE.json'))
    be = x.FactoredBatchShared(fs.pairs, len(fs.keys))
    for f, y in fs.encode(warm):
        be.update(f, y)
    rt = x.p.reader.Router(lock, 'TRUE_DIRECT')
    reference = x.read(x.p.PREV/'FROZEN_REFERENCE.json')
    probs = x.p.full_read(st, be, rt, rt.encode(rawtest), True)
    assert probs == reference
    x.verify_hashes()
    out = dict(status='PASS', independent_preupdate_candidate_checks=checked,
        independent_histograms=states, frozen_probability_checks=len(probs),
        maximum_probability_error=0, original_write_and_single_read_unchanged=True,
        protected_files_unchanged=True)
    x.dump('INDEPENDENT_AUDIT.json', out)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
