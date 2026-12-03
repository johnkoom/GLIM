"""Prepared adapter to inherited legal parent; corpus accessed only by explicit calls."""
import importlib.util
from pathlib import Path
import io_contract as io

def inherited():
    sp=importlib.util.spec_from_file_location('transition_parent',io.ROOT/'_glim_joint_role_stage_b135_20261007'/'core.py')
    c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
    book=io.load(io.ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
    c.old.codec=book;c.chain.CODE=book['native58'];c.chain.FIELDS=book['legal_fields']
    c.old.perm=io.load(io.ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
    return c,book,c.old.perm

def documents(c,ids):
    # NPZ container includes all old rows; only selected document text is formed.
    with c.np.load(io.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
        doc=z['doc'];target=z['y'];out={int(d):list(map(int,target[doc==d])) for d in sorted(ids)}
    assert all(ys and ys[-1]==c.chain.EOS and ys.count(c.chain.EOS)==1 for ys in out.values())
    return out

def metadata(c,rows):return c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in rows])

def raw(c,docs,ids):return c.parent.rows(docs,set(ids))

def fit_inherited_counts(c,rows,base=None):
    d=c.words_data(rows,base)
    pool=c.helper.glyph_tables(d,True)
    source=c.old.old.tables(d)
    words=c.word_counts(rows,d)
    return d,pool,source,words

def build(c,rows,base,d,pool,source,words,excluded=False,allow_query_grid=False):
    view=c.prepare(rows,d,pool,source,words,excluded)
    fixed=base[:,0].copy();fixed[view['active_idx']]=view['active_sep'];fixed[view['idx']]=view['q']
    data=[{'doc':int(r[0]),'position':int(r[1]),'y':int(r[2]),'c':-1,'fixed_probability':float(fixed[i])} for i,r in enumerate(rows)]
    for j,index in enumerate(view['idx']):
        lexical,h,rc,cv=map(float,view['base'][j]);assert h>0
        parts=view['parts'][j]
        data[int(index)].update(c=int(view['c'][j]),lexical_probability=lexical,han_mass=h,
            prior_c=rc/h,tail=float(parts[1]*parts[2]))
    grouped={}
    for row in data:grouped.setdefault(row['doc'],[]).append(row)
    result=[grouped[d] for d in sorted(grouped)]
    assert sum(map(len,result))==len(rows)
    if not allow_query_grid:assert all([r['position'] for r in ys]==list(range(len(ys))) for ys in result)
    assert all(0<r['fixed_probability']<=1 for ys in result for r in ys)
    return result

def encode(docs,encoder):
    return [[dict(row,observed_code=encoder.encode_observed(row['y'])) for row in ys] for ys in docs]

def deployment_base(c,rows):
    raw_parent=c.chain.parent.parent_unjson(io.load(c.parent.P/'PARENT.json'))
    projected=c.chain.prepare_parent(raw_parent)
    return c.parent.base_prob(rows,projected)
