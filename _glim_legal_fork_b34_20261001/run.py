"""Legal full-glyph Read proof, supplied-source Credit, sparse mass callback."""
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
import core
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_entries():
    counts=Counter()
    for address in (0,1,4):
        for k in range(80): counts[address,0xac00+(k*137+address*53)%11172]+=(k+address)%7+1
        for y,n in ((ord('가'),100),(ord('거'),120),(32,30),(0x110000,10)): counts[address,y]+=n
    return [[a,y,n] for (a,y),n in sorted(counts.items())]


def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(i['path']))==i['sha256'] for i in lock['files'])
    registry=json.loads((ROOT/'_glim_output_partition_b33_20261001/CODEC_QUERY_REGISTRY.json').read_text(encoding='utf8'))
    book=[int(encode_syllable(chr(0xac00+i)),2) for i in range(11172)]; codec=core.Codec(book,registry); codec.save(HERE/'CODEC.npz')
    for glyph in range(11172):
        path=codec.path(glyph); restored,full=codec.decode([side for _,side in path]); assert restored==glyph and full==book[glyph]
    for choices in ([],[2]*50,[0]*100):
        try: codec.decode(choices)
        except ValueError: pass
        else: raise AssertionError('Invalid branch stream accepted')
    a,b=ord('가')-0xac00,ord('거')-0xac00; fork=codec.fork_between(a,b)
    assert codec.nodes[fork,core.F['bit']]==29
    active=[int(i) for i in np.flatnonzero(codec.nodes[:,core.F['glyph']]<0)]
    selected=active[:7]+([fork] if fork not in active[:7] else [])
    values=(.15,-.2,.35,-.4,.55,-.6,.75,-.8)
    maps={'ZERO':{},'WITNESS':{fork:1.},'NESTED':dict(zip(selected,values))}
    uniform=np.full(11172,1/core.LEGAL); pair=np.full(11172,.02/(core.LEGAL-2)); pair[[a,b]]=.49
    tail=np.exp(np.linspace(-500,0,11172)); tail=.7*tail/tail.sum()
    parents={'UNIFORM':uniform,'PAIR':pair,'TAIL':tail}; outside={'UNIFORM':(core.LEGAL-11172)/core.LEGAL,'PAIR':(core.LEGAL-11172)*.02/(core.LEGAL-2),'TAIL':.3}
    archived_parents={}; reads={}; parent_checks={}; sample=np.unique(np.append(np.linspace(0,11171,30,dtype=int),[a,b])).tolist()
    for name,parent in parents.items():
        archived_parents[name]=parent; archived_parents[name+'_outside']=np.asarray([outside[name]])
        assert abs(parent.sum()+outside[name]-1)<1e-12
        parent_checks[name]={}
        for mode,theta in maps.items():
            q,incoming,masses=codec.read(parent,theta); reads[name+'_'+mode]=q
            assert np.all(q>0) and abs(q.sum()+outside[name]-1)<1e-12
            qm=codec.masses(q); assert np.allclose(qm,incoming,atol=1e-13,rtol=1e-12)
            maximum_point_error=0.
            point_values={}
            for glyph in sample:
                p=codec.point(glyph,masses,theta); maximum_point_error=max(maximum_point_error,abs(p/q[glyph]-1))
                point_values[str(glyph)]=p
            assert maximum_point_error<1e-10
            if mode=='ZERO': assert np.max(np.abs(q/parent-1))<1e-12
            if mode=='WITNESS':
                row=codec.nodes[fork]; inside=np.zeros(11172,dtype=bool); inside[codec.order[row[core.F['lo']]:row[core.F['hi']]]]=True
                assert np.max(np.abs(q[~inside]/parent[~inside]-1))<1e-12
                assert abs(q[inside].sum()-parent[inside].sum())<1e-12
            parent_checks[name][mode]=dict(sum_with_outside=float(q.sum()+outside[name]),min_Han_probability=float(q.min()),max_point_relative_error=maximum_point_error,point_probabilities=point_values)
    # Supplied synthetic marker; both legal glyphs lie inside the same witness prefix.
    mass=codec.masses(pair); row=codec.nodes[fork]; p1=float(mass[row[core.F['right']]]/mass[fork]); sa=dict(codec.path(a))[fork]; sb=dict(codec.path(b))[fork]
    assert (sa,sb)==(1,0)
    records=[]
    for source in (0,1):
        favored=a if source==0 else b; other=b if source==0 else a
        records.extend([(source,favored)]*990+[(source,other)]*10)
    N=np.zeros(2,dtype=np.int64); G=np.zeros(2); H=np.zeros(2)
    for source,glyph in records:
        side=sa if glyph==a else sb; N[source]+=1; G[source]+=side-p1; H[source]+=p1*(1-p1)
    coefficients=core.learn_moments(N,G,H); assert np.array_equal(coefficients,[1.,-1.])
    source_reads=[codec.read(pair,{fork:float(v)})[0] for v in coefficients]
    for source,q in enumerate(source_reads): reads['SOURCE_'+str(source)]=q
    baseline=-sum(math.log2(pair[glyph]) for _,glyph in records)/len(records)
    corrected=-sum(math.log2(source_reads[source][glyph]) for source,glyph in records)/len(records)
    improvement=baseline-corrected; assert improvement>=.25
    assert source_reads[0][a]>source_reads[0][b] and source_reads[1][b]>source_reads[1][a]
    parts=[]
    for start in range(0,len(records),500):
        pn=np.zeros(2,dtype=np.int64); pg=np.zeros(2); ph=np.zeros(2)
        for source,glyph in records[start:start+500]:
            pn[source]+=1; pg[source]+=(sa if glyph==a else sb)-p1; ph[source]+=p1*(1-p1)
        parts.append((pn,pg,ph))
    assert np.array_equal(N,sum(p[0] for p in parts)) and np.allclose(G,sum(p[1] for p in parts),atol=1e-10,rtol=0) and np.allclose(H,sum(p[2] for p in parts),atol=1e-10,rtol=0)
    nullN=np.asarray([1000,1000]); nullG=np.asarray([500-1000*p1]*2); nullH=np.asarray([1000*p1*(1-p1)]*2); nulltheta=core.learn_moments(nullN,nullG,nullH)
    assert np.max(np.abs(nulltheta))<1e-12
    for source,v in enumerate(nulltheta):
        q=codec.read(pair,{fork:float(v)})[0]; reads['NULL_'+str(source)]=q; assert np.max(np.abs(q/pair-1))<1e-12
    entries=synthetic_entries(); (HERE/'SPARSE_LEDGER.json').write_text(json.dumps(entries,indent=2),encoding='utf8')
    keys=np.asarray([address*core.RADIX+y for address,y,n in entries],dtype=np.uint64); counts=np.asarray([n for address,y,n in entries],dtype=np.int64)
    index=core.SparseRangeIndex(keys,counts,codec)
    np.savez(HERE/'RANGE_INDEX.npz',key=index.key,prefix=index.prefix)
    nodes=codec.nodes; index_checks={}; demanded=[]
    for address in (0,1,2,4,9):
        dense=np.zeros(11172,dtype=np.int64); total=0
        for ai,y,n in entries:
            if ai==address:
                total+=n
                if 0xac00<=y<=0xd7a3: dense[y-0xac00]+=n
        prefix=np.append(0,np.cumsum(dense[codec.order])); expected=prefix[nodes[:,core.F['hi']]]-prefix[nodes[:,core.F['lo']]]
        actual=index.query(address,nodes[:,core.F['lo']],nodes[:,core.F['hi']]); assert np.array_equal(actual,expected)
        index_checks[str(address)]=dict(all_node_queries=len(nodes),Han_count=int(actual[0]),all_output_count=total)
        smoothed=(dense+32/core.LEGAL)/(total+32); q,_,_=codec.read(smoothed,maps['NESTED'])
        nonHan_mass=(total-int(dense.sum())+32*(core.LEGAL-11172)/core.LEGAL)/(total+32)
        assert abs(smoothed.sum()+nonHan_mass-1)<1e-12 and abs(q.sum()+nonHan_mass-1)<1e-12
        for glyph in sample[:8]+[a,b]:
            cache={}
            def get_mass(ni):
                if ni not in cache:
                    node=nodes[ni]; lo=int(node[core.F['lo']]); hi=int(node[core.F['hi']])
                    cache[ni]=(int(index.query(address,lo,hi))+32*(hi-lo)/core.LEGAL)/(total+32)
                return cache[ni]
            predicted=codec.point_from_getter(glyph,get_mass,maps['NESTED'])
            assert abs(predicted/q[glyph]-1)<1e-10
            demanded.append(dict(address=address,glyph=glyph,probability=predicted,prefix_queries=len(cache)))
    empty=core.SparseRangeIndex([],[],codec); assert np.all(empty.query(9,nodes[:,core.F['lo']],nodes[:,core.F['hi']])==0)
    np.savez(HERE/'PARENTS.npz',**archived_parents); np.savez(HERE/'READS.npz',**reads)
    report=dict(status='PASS_LEGAL_FORK_COMPONENT',codec=dict(glyphs=11172,raw_bits=58,compiled_queries=len(codec.reps),nodes=len(nodes),forks=int((nodes[:,core.F['glyph']]<0).sum()),leaves=int((nodes[:,core.F['glyph']]>=0).sum()),logical_array_bytes=codec.logical_bytes(),serialized_bytes=(HERE/'CODEC.npz').stat().st_size,max_fork_path=max(len(codec.path(g)) for g in range(11172)),witness_fork=fork,witness_bit=int(nodes[fork,core.F['bit']])),
        maps={name:{str(k):v for k,v in theta.items()} for name,theta in maps.items()},parent_checks=parent_checks,point_samples=sample,
        source_fixture=dict(marker='supplied binary Z',observations=len(records),coefficients=coefficients.tolist(),parent_branch_p1=p1,N=N.tolist(),G=G.tolist(),H=H.tolist(),baseline_bits_per_glyph=baseline,read_bits_per_glyph=corrected,gain_bits_per_glyph=improvement,source_probabilities=[[float(q[a]),float(q[b])] for q in source_reads],NULL_theta=nulltheta.tolist(),compose_blocks=4),
        sparse_index=dict(records=len(entries),Han_entries=len(index.key),logical_bytes=index.logical_bytes(),checks=index_checks,on_demand_point_checks=demanded,empty_index='PASS'),
        hashes={name:sha(HERE/name) for name in ('CODEC.npz','PARENTS.npz','READS.npz','SPARSE_LEDGER.json','RANGE_INDEX.npz')},claim='Legal Reader expressiveness and supplied-source component; no natural relation discovery, same-quality efficiency or Transformer result.')
    (HERE/'RESULT.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:report[k] for k in ('status','codec','source_fixture')}))


if __name__=='__main__': main()
