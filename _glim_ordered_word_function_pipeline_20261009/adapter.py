"""Prepared inherited ROOT/C-prior adapter. No corpus I/O on import.

PROP priors exclude the scored document. CONF uses the frozen PROP parent.
A/B use the frozen full-A parent. No parent is fitted by this adapter.
"""
import importlib.util
import json
import hashlib
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
PROP=(0,9,13,24,28,32)
CONF=(38,49,53,69,80,84,88)
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))

def inherited():
    path=ROOT/'_glim_joint_role_stage_b135_20261007'/'core.py'
    spec=importlib.util.spec_from_file_location('ordered_function_parent',path)
    c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    book=load(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
    c.old.codec=book;c.chain.CODE=book['native58'];c.chain.FIELDS=book['legal_fields']
    c.old.perm=load(ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
    return c,book,c.old.perm

def documents(c,ids):
    # The inherited NPZ container also contains B. Only selected text is formed.
    with c.np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
        out={int(d):list(map(int,z['y'][z['doc']==d])) for d in sorted(ids)}
    assert all(ys and ys[-1]==c.chain.EOS and ys.count(c.chain.EOS)==1 for ys in out.values())
    return out

def raw(c,docs,ids):return c.parent.rows(docs,set(ids))

def metadata(c,rows):
    return c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in rows])

def fit_inherited_counts(c,rows,base):
    # The supplied phase-specific base is mandatory; no hidden parent fallback.
    d=c.words_data(rows,base)
    return d,c.helper.glyph_tables(d,True),c.old.old.tables(d),c.word_counts(rows,d)

def parent_path(phase,doc=None):
    if phase=='PROP':
        assert doc in PROP
        return ROOT/'_glim_parent_excluded_credit_b128_20261007'/('PARENT_EXCLUDE_'+str(doc)+'.json')
    if phase=='CONF':
        return ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json'
    assert phase in ('A','B')
    return ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json'

def projected_parent(c,phase,doc=None):
    path=parent_path(phase,doc)
    encoded=path.read_bytes()
    raw_parent=c.chain.parent.parent_unjson(json.loads(encoded.decode('utf-8-sig')))
    projected=c.chain.prepare_parent(raw_parent)
    return projected,{'path':str(path),'sha256':hashlib.sha256(encoded).hexdigest(),
                      'phase':phase,'heldout_doc':doc if phase=='PROP' else None}

def c_prior_vector(c,projected,state):
    """All nineteen C probabilities from pretarget state only.

    Same layer recurrence as B114.prior; no current glyph or C label is input.
    """
    parent=c.chain.parent
    h=11172*parent.UNIFORM
    masses=[588*parent.UNIFORM]*19
    enabled=parent.state_active(state)
    for name,alpha in parent.LAYERS:
        if name in ('u','RECENT') and not enabled:continue
        _,n,nh,cho,_=projected[name].get(parent.state_key(state,name),({},0,0,{},{}))
        h=(nh+alpha*h)/(n+alpha)
        masses=[(cho.get(k,0)+alpha*masses[k])/(n+alpha) for k in range(19)]
    values=[x/h for x in masses]
    assert h>0 and all(0<x<=1 for x in values)
    assert abs(math.fsum(values)-1)<1e-12
    return values,h

def phase_base(c,rows,phase):
    """Reuse the recorded credit scalars; verify metadata before use."""
    ids={r[0] for r in rows}
    if phase in ('PROP','CONF'):
        assert ids==set(PROP if phase=='PROP' else CONF)
        with c.np.load(ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PRIORS.npz') as z:
            label='rows_g' if phase=='PROP' else 'rows_conf'
            assert c.np.array_equal(metadata(c,rows),z[label])
            return z['excluded' if phase=='PROP' else 'confirm'].copy()
    assert phase in ('A','B')
    assert ids==set(PROP+CONF if phase=='A' else c.chain.B)
    projected,_=projected_parent(c,phase)
    return c.parent.base_prob(rows,projected)

def build(c,rows,base,d,pool,source,words,phase,excluded=False,allow_query_grid=False):
    """Retain ROOT outside strict word-function validity; attach full C prior.

    Full-vector identity checks are prepared here and have not been executed.
    Parent files are loaded sequentially, never all six PROP parents at once.
    """
    assert excluded==(phase=='PROP')
    allowed=set(PROP if phase=='PROP' else CONF if phase=='CONF' else PROP+CONF if phase=='A' else c.chain.B)
    assert phase in ('PROP','CONF','A','B') and {r[0] for r in rows}<=allowed
    assert base.shape==(len(rows),4)
    view=c.prepare(rows,d,pool,source,words,excluded)
    fixed=base[:,0].copy();fixed[view['active_idx']]=view['active_sep'];fixed[view['idx']]=view['q']
    data=[{'doc':int(r[0]),'position':int(r[1]),'y':int(r[2]),'c':-1,
           'fixed_probability':float(fixed[i])} for i,r in enumerate(rows)]
    indexed={int(index):j for j,index in enumerate(view['idx'])}
    ids=sorted({r[0] for r in rows});provenance=[]
    batches=[(doc,[i for i,r in enumerate(rows) if r[0]==doc]) for doc in ids] if phase=='PROP' else [(None,list(range(len(rows))))]
    for doc,indices in batches:
        projected,record=projected_parent(c,phase,doc);provenance.append(record)
        for index in indices:
            j=indexed.get(index)
            if j is None:continue
            vector,h=c_prior_vector(c,projected,rows[index][4])
            lexical,han,rc,_=map(float,view['base'][j]);cho=int(view['c'][j])
            assert abs(h-han)<1e-12
            assert abs(vector[cho]-rc/han)<1e-12,'FULL_C_PRIOR_SCALAR_IDENTITY'
            # Verify the whole inherited four-scalar row, not only its C mass.
            scalar=c.chain.prior(projected,rows[index][4],rows[index][2])
            assert max(abs(float(x)-float(y)) for x,y in zip(scalar,base[index]))<1e-12
            parts=view['parts'][j]
            data[index].update(c=cho,lexical_probability=lexical,han_mass=han,
                prior_c=rc/han,prior_c_vector=vector,tail=float(parts[1]*parts[2]))
        del projected
    grouped={}
    for row in data:grouped.setdefault(row['doc'],[]).append(row)
    result=[grouped[doc] for doc in sorted(grouped)]
    assert sum(map(len,result))==len(rows)
    if not allow_query_grid:assert all([r['position'] for r in ys]==list(range(len(ys))) for ys in result)
    assert all(0<r['fixed_probability']<=1 for ys in result for r in ys)
    return result,provenance

def encode(docs,encoder):
    return [[dict(row,observed_code=encoder.encode_observed(row['y'])) for row in ys] for ys in docs]
