"""Remaining-budget selected-model audit; explicitly not full candidate/rank coverage."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;R=HERE.parent
s=importlib.util.spec_from_file_location('b67_independent',HERE/'audit.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
o=a.o

def main():
    r=json.loads((HERE/'RESULT.json').read_text());lock=json.loads((HERE/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);assert r['models_sha256']==o.sha(HERE/'MODELS.json');assert r['features_sha256']==o.sha(HERE/'FEATURES.npz');features=np.load(HERE/'FEATURES.npz',allow_pickle=False)
    encoder=a.base.trial.prev.c.old.old.encode_syllable;glyph=np.arange(11172);book=np.asarray([int(encoder(chr(0xac00+i)),2) for i in range(11172)],dtype=np.uint64);roles=(glyph//588,glyph//28%21,glyph%28);desc=json.loads((HERE/'FEATURE_DESCRIPTOR.json').read_text());rng=np.random.default_rng(6401);perms=[rng.permutation(n) for n in (19,21,28)];assert desc['permutations']==[p.tolist() for p in perms];mapped=perms[0][roles[0]]*588+perms[1][roles[1]]*28+perms[2][roles[2]]
    for family in a.FAMILIES:
        columns=[]
        for d in desc['features'][family]:
            if d['type']=='BIT':columns.append(((book if family=='TRUE' else book[mapped])//np.uint64(1<<d['bit'])%np.uint64(2)).astype(np.int8))
            else:columns.append(((roles[d['role']]//(1<<d['value']))%2).astype(np.int8) if d['type']=='JAMO_BIN' else (roles[d['role']]==d['value']).astype(np.int8))
        assert np.array_equal(np.stack(columns,axis=1),features[family])
    data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];inp=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in inp['programs'][0]['entries'] if e['support']['eligible']];events={e['index']:e for e in a.base.ref.ref.make_events(data,ta,eligible)};old=json.loads((R/'_glim_nested_source_credit_b63_20261003/RESULT.json').read_text());oldmap={(e['parent'],e['index']):e for e in old['entries']};parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);dm={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];count=0
    for row in r['entries']:
        original=oldmap[row['parent'],row['index']];e=events[row['index']];k=e['program']['field'];group=parts['frame_'+str(k)][(e['first']-0xac00).astype(int)];allowed=np.isin(group,[s['frame'] for s in original['pair_states'][0]]);context=(data['c1'][e['rows']]-0xac00).astype(int);src=(context%28>0).astype(int);assert np.array_equal(src,(e['phi']>0).astype(int));fold=np.asarray([dm[int(d)] for d in data['doc'][e['rows']]]);ak=e['rows'].astype(np.uint64)*np.uint64(a.RADIX)+e['first'];bk=e['rows'].astype(np.uint64)*np.uint64(a.RADIX)+e['second'];ai=np.searchsorted(q,ak);bi=np.searchsorted(q,bk);assert np.array_equal(q[ai],ak) and np.array_equal(q[bi],bk);p,z_=arc['PRE_'+row['parent']][ai],arc['PRE_'+row['parent']][bi];b,z=p/(p+z_),z_/(p+z_)
        for protocol in a.PROTOCOLS:
            for family in a.FAMILIES:
                for j in (0,1):
                    m=row['models'][protocol][family][j];leaf=np.zeros(len(context),dtype=int) if m['feature']<0 else features[family][context,m['feature']]^m['invert'];train=allowed&(fold==j);held=allowed&(fold!=j);case=dict(b=b[train],z=z[train],t=e['t'][train],source=src[train],frame=group[train],glyph=context[train]);expected=a.fit(case,leaf[train],np.asarray(m['reachable'],dtype=bool),m['feature'],m['invert'])
                    for key in ('leaf_G','leaf_H','w'):assert np.max(np.abs(np.asarray(expected[key])-np.asarray(m[key])))<1e-7
                    assert expected['leaf_N']==m['leaf_N'];a.close(expected['Q'],m['Q']);v=np.asarray(m['w'])[leaf[held],src[held]];a.close(a.real_gain(b[held],z[held],e['t'][held],v),row['held_folds'][j][protocol][family]);count+=1
                a.close(row['gains'][protocol][family],math.fsum(f[protocol][family] for f in row['held_folds']))
    assert count==2112 and len(r['entries'])==132
    out=dict(status='SELECTED_MODELS_PASS_FULL_AUDIT_INCOMPLETE',all4_full_native_features=True,all132_raw_cases_2112_selected_GHN_coeff_actual_held_scores=True,candidate_pool_ranking_complete=False,full_packet_dense_isolation_coverage_complete=False,result_sha256=o.sha(HERE/'RESULT.json'),scope='Selected-model prediction audit only. Does not replace the contract full candidate selection audit.');(HERE/'AUDIT_SELECTED.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))

if __name__=='__main__':main()
