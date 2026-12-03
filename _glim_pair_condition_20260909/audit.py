"""Independent branch histogram/probability audit; never imports run.py."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from glim_encoder import encode_syllable


def read(n):
    return json.loads((HERE/n).read_text(encoding='utf8'))


def main():
    start = time.perf_counter()
    result, lock, data, tests, started = [read(n) for n in (
        'RESULT.json', 'MODEL_LOCK.json', 'TRAIN_CAL.json', 'TEST.json', 'START.json')]
    codes = [int(encode_syllable(chr(0xAC00+i)), 2) for i in range(11172)]
    assert len(set(codes)) == 11172
    signatures, expected = set(), []
    for bit in range(58):
        column = bytes((code >> bit) & 1 for code in codes)
        if len(set(column)) == 1 or column in signatures:
            continue
        signatures.add(column)
        expected.append(bit)
    assert expected == lock['bits']
    k = len(expected)
    table = np.array([[(code >> b) & 1 for b in expected] for code in codes], dtype=np.int64)
    hist_cells = 0
    probability_checks = 0
    max_bits_error = 0.
    scores = {}
    for key, dataset in data.items():
        sets = [set((x,z) for x,z,y in group) for group in (dataset['train'], dataset['cal'], tests[key])]
        assert [len(s) for s in sets] == [4096,1024,2048]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        for n in (64,256,1024,4096):
            a = np.asarray(dataset['train'][:n], dtype=np.int64)
            u, v, y = table[a[:,0]], table[a[:,1]], a[:,2]
            pair_counts = np.zeros((k,k,4,2), dtype=np.int64)
            single_counts = np.zeros((2*k,2,2), dtype=np.int64)
            for i in range(k):
                single_counts[i] = np.bincount(2*u[:,i]+y, minlength=4).reshape(2,2)
                single_counts[k+i] = np.bincount(2*v[:,i]+y, minlength=4).reshape(2,2)
                for j in range(k):
                    pair_counts[i,j] = np.bincount(4*u[:,i]+2*v[:,j]+y, minlength=8).reshape(4,2)
            model = lock['model'][f'{key}_{n}']
            for kind, counts in [('pair',pair_counts), ('single',single_counts)]:
                probs = (counts+.5)/(counts.sum(-1,keepdims=True)+1)
                loss = -(counts*np.log2(probs)).sum(axis=(-1,-2))
                selected = tuple(int(x) for x in np.unravel_index(np.argmin(loss), loss.shape))
                assert list(selected) == model[kind]['indices']
                assert counts[selected].tolist() == model[kind]['counts']
                assert np.max(np.abs(probs[selected]-np.asarray(model[kind]['probabilities']))) < 1e-15
                assert abs(float(loss[selected])-model[kind]['train_bits']) < 1e-9
                hist_cells += counts.size
            bc = np.bincount(y, minlength=2)
            assert bc.tolist() == model['base']['counts']
            bc_probs = (bc+.5)/(n+1)
            assert np.max(np.abs(bc_probs-model['base']['probabilities'])) < 1e-15
            group_scores = {}
            for groupname, group in [('cal',dataset['cal']), ('test',tests[key])]:
                g = np.asarray(group,dtype=np.int64)
                gu, gv, gy = table[g[:,0]], table[g[:,1]], g[:,2]
                vals = {}
                for kind in ('base','single','pair'):
                    if kind == 'base':
                        probs = np.tile(bc_probs,(len(g),1))
                    else:
                        idx = model[kind]['indices']
                        if kind == 'single':
                            states = gu[:,idx[0]] if idx[0]<k else gv[:,idx[0]-k]
                        else:
                            states = 2*gu[:,idx[0]]+gv[:,idx[1]]
                        counts = np.asarray(model[kind]['counts'])[states]
                        probs = (counts+.5)/(counts.sum(1,keepdims=True)+1)
                    assert np.all(probs>0) and np.max(np.abs(probs.sum(1)-1))<1e-12
                    vals[kind] = float(-np.log2(probs[np.arange(len(g)),gy]).sum())
                    probability_checks += probs.size
                group_scores[groupname] = vals
            for kind in ('single','pair'):
                pick = kind if group_scores['cal'][kind] < group_scores['cal']['base'] else 'base'
                assert pick == model['selected'][kind]
            for kind in ('base','single','pair'):
                max_bits_error=max(max_bits_error,abs(group_scores['cal'][kind]-model['cal_bits'][kind]))
            scores[f'{key}_{n}'] = {kind:value/2048 for kind,value in group_scores['test'].items()}
    pg, ng = [], []
    for row in result['rows']:
        key=f"{row['dataset']}_{row['n']}"
        actual=scores[key]
        for kind,val in actual.items():
            max_bits_error=max(max_bits_error,abs(val-row['raw_target_bits'][kind])*2048)
        for kind in ('single','pair'):
            assert abs(actual[row['selected'][kind]]-row['selected_target_bits'][kind])<1e-12
        if row['n']==4096:
            single=actual[row['selected']['single']]
            pair=actual[row['selected']['pair']]
            if row['dataset'].startswith('SIGNAL'):
                pg.append(single-pair>=.05)
            else:
                ng.append(pair-actual['base']<=.02)
    assert pg==result['positive_seed_gates'] and ng==result['null_seed_gates']
    assert max_bits_error<1e-8
    for p,digest in started['protected'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((HERE/'MODEL_LOCK.json').read_bytes()).hexdigest()==result['model_lock_sha256']
    assert sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())<8*1024**2
    audit=dict(status='PASS', candidate_histogram_cells_recomputed=hist_cells,
               probability_values_checked=probability_checks, max_total_bits_error=max_bits_error,
               positive_gates=pg, null_gates=ng, train_cal_test_pair_overlap=0,
               protected_hashes_unchanged=True, run_imported=False,
               elapsed_internal_seconds=time.perf_counter()-start)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:
        json.dump(audit,f,indent=2)
    print(json.dumps(audit))


if __name__=='__main__':
    main()
