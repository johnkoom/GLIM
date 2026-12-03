"""Training-document/count provenance for the prepared natural pipeline.

This is an accidental-misuse guard, not a security boundary for arbitrary code.
Importing this module does not access corpus files or fit inherited statistics.
"""
import hashlib
import json
from dataclasses import dataclass
import adapter

def digest_array(array):
    header=json.dumps({'shape':list(array.shape),'dtype':str(array.dtype)},sort_keys=True).encode('ascii')
    return hashlib.sha256(header+b'\0'+array.tobytes(order='C')).hexdigest()

def ids_for(phase,c=None):
    if phase=='PROP':return tuple(sorted(adapter.PROP))
    if phase=='CONF':return tuple(sorted(adapter.CONF))
    if phase=='A':return tuple(sorted(adapter.PROP+adapter.CONF))
    assert phase=='B' and c is not None
    return tuple(sorted(c.chain.B))

def enforce(train_ids,target_ids,phase,c=None):
    """Exact training/target sets; no subset or merely-disjoint substitute."""
    train=tuple(sorted(train_ids));target=tuple(sorted(target_ids))
    assert len(train)==len(set(train)) and len(target)==len(set(target))
    expected=ids_for('PROP' if phase in ('PROP','CONF') else 'A',c)
    assert train==expected,'INHERITED_COUNT_TRAIN_DOCUMENT_MISMATCH'
    assert target==ids_for(phase,c),'TARGET_DOCUMENT_SET_MISMATCH'
    if phase in ('CONF','B'):assert set(train).isdisjoint(target),'COUNT_TARGET_LEAK'

@dataclass(frozen=True)
class Counts:
    phase: str
    train_ids: tuple
    data: object
    pool: object
    source: object
    words: object
    manifest: dict

    def verify(self):
        assert self.phase in ('PROP','A')
        assert self.train_ids==ids_for(self.phase)
        assert tuple(self.manifest['train_doc_ids'])==self.train_ids
        for name in ('pool','source','words'):
            value=getattr(self,name)
            assert not value.flags.writeable,'INHERITED_COUNTS_NOT_READ_ONLY'
            assert digest_array(value)==self.manifest['arrays'][name]['sha256'],'INHERITED_COUNT_MUTATED'

def fit(c,rows,base,phase,guard):
    assert phase in ('PROP','A'),'CONF_AND_B_MUST_NOT_FIT_INHERITED_COUNTS'
    guard.require(phase+'_OPEN')
    train_ids=tuple(sorted({int(r[0]) for r in rows}))
    enforce(train_ids,train_ids,phase,c)
    data,pool,source,words=adapter.fit_inherited_counts(c,rows,base)
    assert tuple(map(int,data['docs']))==train_ids
    values={name:value.copy() for name,value in (('pool',pool),('source',source),('words',words))}
    arrays={}
    for name,value in values.items():
        assert value.shape[0]==len(train_ids) and c.np.all(value>=0)
        value.setflags(write=False)
        arrays[name]={'shape':list(value.shape),'dtype':str(value.dtype),'sha256':digest_array(value)}
    manifest={'phase':phase,'train_doc_ids':list(train_ids),'fit_raw_symbols':len(rows),
        'raw_metadata_sha256':digest_array(adapter.metadata(c,rows)),
        'base_scalar_sha256':digest_array(base),'arrays':arrays,
        'fit_is_new_current_run_work':True,'parent_fit_is_reused':True}
    bundle=Counts(phase,train_ids,data,values['pool'],values['source'],values['words'],manifest)
    bundle.verify();return bundle

def save(c,bundle,io):
    bundle.verify();name=bundle.phase+'_INHERITED_COUNTS.npz'
    io.save_npz(name,pool=bundle.pool,source=bundle.source,words=bundle.words)
    io.save(bundle.phase+'_COUNT_PROVENANCE.json',dict(bundle.manifest,artifact_sha256=io.sha(io.H/name)))
    return [name,bundle.phase+'_COUNT_PROVENANCE.json']

def build(c,rows,base,bundle,phase,guard):
    guard.require(phase+'_OPEN');bundle.verify()
    target_ids=tuple(sorted({int(r[0]) for r in rows}))
    enforce(bundle.train_ids,target_ids,phase,c)
    assert bundle.phase==('PROP' if phase in ('PROP','CONF') else 'A')
    if phase=='PROP':
        assert digest_array(adapter.metadata(c,rows))==bundle.manifest['raw_metadata_sha256']
        assert digest_array(base)==bundle.manifest['base_scalar_sha256']
        data=bundle.data;pool=bundle.pool;source=bundle.source
    else:
        data=c.words_data(rows,base);pool=bundle.pool.sum(0);source=bundle.source.sum(0)
    return adapter.build(c,rows,base,data,pool,source,bundle.words,phase,excluded=phase=='PROP')
