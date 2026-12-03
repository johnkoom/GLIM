"""Production full-Han output queries at two registered frozen B contexts."""
import adapter
from core import probability as count_probability
import additive

def build(c,rows,a_counts,models,states,names,io,guard):
    guard.require('B_OPEN');a_counts.verify()
    # Select from pretarget context, without inspecting the current glyph.
    positions=[i for i,r in enumerate(rows) if len(r[3])==2 and r[5]
               and len(r[4][3])==2 and all(r[4][3])
               and all(c.chain.han(ord(ch)) for word in r[4][3] for ch in word)][:2]
    assert len(positions)==2
    symbols=list(range(44032,55204))+[0,10,120,1114112]
    matrices=[];bases=[];fixed=[];tails=[];vectors=[];metadata=[]
    projected,_=adapter.projected_parent(c,'B')
    for raw_index in positions:
        original=rows[raw_index]
        grid=[(original[0],original[1],y,original[3],original[4],original[5]) for y in symbols]
        base=c.parent.base_prob(grid,projected);data=c.words_data(grid,base)
        prepared,_=adapter.build(c,grid,base,data,a_counts.pool.sum(0),a_counts.source.sum(0),
            a_counts.words,'B',allow_query_grid=True)
        flat=[r for doc in prepared for r in doc];values=[]
        for column,name in enumerate(names):
            model=models[name];q=int(states[raw_index,column]);q=None if q<0 else q
            assert model['type']=='ROOT' or q is not None,'DENSE_MODEL_STATE_INACTIVE'
            if model['type']=='ROOT':out=[r['fixed_probability'] for r in flat]
            elif model['type']=='ADDITIVE':out=[additive.probability(r,q,model) for r in flat]
            else:out=[count_probability(r,None if q is None else model['counts'][q]) for r in flat]
            assert abs(sum(out[:11172])-float(base[0,1]))<1e-9,'DENSE_HAN_MASS'
            assert all(abs(out[j]-float(base[j,0]))<1e-14 for j in range(11172,len(symbols)))
            values.append(out)
        matrices.append(values);bases.append(base);fixed.append([r['fixed_probability'] for r in flat])
        tails.append([r.get('tail',0.) for r in flat]);vectors.append(flat[0]['prior_c_vector'])
        metadata.append([raw_index,original[0],original[1]])
    io.save_npz('DENSE_CHECKS.npz',probability=c.np.asarray(matrices),base=c.np.asarray(bases),
        fixed=c.np.asarray(fixed),tail=c.np.asarray(tails),prior_c_vector=c.np.asarray(vectors),
        contexts=c.np.asarray(metadata),symbols=c.np.asarray(symbols))
