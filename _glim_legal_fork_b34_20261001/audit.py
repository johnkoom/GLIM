"""Independent string-prefix, leaf-rescaling and Counter range-index audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
COL={k:i for i,k in enumerate(('lo','hi','mid','left','right','glyph','bit','cursor','guard_mask','guard_value','forced_mask','forced_value'))}
LEGAL=0x110000-2048+1; R=1<<21


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def local_read(parent,maps,nodes,order):
    output=parent.copy()
    # Parent-first local rescaling uses current leaf sums, independently of main top-down precomputed masses.
    for ni,coefficient in sorted(maps.items()):
        node=nodes[ni]; left=order[node[COL['lo']]:node[COL['mid']]]; right=order[node[COL['mid']]:node[COL['hi']]]
        m0=float(output[left].sum()); m1=float(output[right].sum()); total=m0+m1
        denominator=m0+m1*math.exp(coefficient)
        output[left]*=total/denominator; output[right]*=total*math.exp(coefficient)/denominator
    return output


def path_from_string(glyph,strings,nodes):
    ni=0; route=[]
    while nodes[ni,COL['glyph']]<0:
        bit=int(nodes[ni,COL['bit']]); side=int(strings[glyph][-1-bit]); route.append((ni,side))
        ni=int(nodes[ni,COL['right' if side else 'left']])
    assert nodes[ni,COL['glyph']]==glyph
    return route,ni


def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(i['path']))==i['sha256'] for i in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); assert result['status']=='PASS_LEGAL_FORK_COMPONENT'
    for name,value in result['hashes'].items(): assert sha(HERE/name)==value
    archive=np.load(HERE/'CODEC.npz',allow_pickle=False); nodes=archive['nodes']; order=archive['order']; rank=archive['rank']; reps=archive['reps'].tolist()
    registry=json.loads((ROOT/'_glim_output_partition_b33_20261001/CODEC_QUERY_REGISTRY.json').read_text(encoding='utf8'))
    strings=[encode_syllable(chr(0xac00+i)) for i in range(11172)]; integers=np.asarray([int(s,2) for s in strings],dtype=np.uint64)
    assert np.array_equal(archive['book'],integers) and reps==sorted(registry['representatives'],reverse=True)
    expected_order=np.asarray(sorted(range(11172),key=lambda i:tuple(strings[i][-1-b] for b in reps)))
    assert np.array_equal(order,expected_order) and np.array_equal(rank[order],np.arange(11172))
    visited=set(); leaves=set(); depths=[]
    def inspect(ni,members,cursor,mask,value,depth):
        assert ni not in visited; visited.add(ni); node=nodes[ni]
        assert np.array_equal(np.asarray(members),order[node[COL['lo']]:node[COL['hi']]])
        forcedmask=forcedvalue=0
        while cursor<len(reps):
            bit=reps[cursor]; digits={strings[glyph][-1-bit] for glyph in members}
            if len(digits)>1: break
            digit=int(next(iter(digits))); forcedmask|=1<<bit; forcedvalue|=digit<<bit; cursor+=1
        assert forcedmask==node[COL['forced_mask']] and forcedvalue==node[COL['forced_value']]
        mask|=forcedmask; value|=forcedvalue
        assert mask==node[COL['guard_mask']] and value==node[COL['guard_value']] and cursor==node[COL['cursor']]
        if len(members)==1:
            glyph=members[0]; assert cursor==len(reps) and node[COL['glyph']]==glyph and node[COL['bit']]==-1
            assert node[COL['left']]==node[COL['right']]==node[COL['mid']]==-1
            rebuilt=''
            flags={rule['bit']:(rule['forced'] if 'forced' in rule else ((value>>rule['representative'])&1)^int(rule['complement'])) for rule in registry['rules']}
            rebuilt=''.join(str(flags[bit]) for bit in reversed(range(58)))
            assert rebuilt==strings[glyph]; leaves.add(glyph); depths.append(depth); return
        assert node[COL['glyph']]==-1 and node[COL['bit']]==reps[cursor]
        bit=reps[cursor]; zero=[g for g in members if strings[g][-1-bit]=='0']; one=[g for g in members if strings[g][-1-bit]=='1']
        assert zero and one and len(zero)+len(one)==len(members) and node[COL['mid']]==node[COL['lo']]+len(zero)
        inspect(int(node[COL['left']]),zero,cursor+1,mask|(1<<bit),value,depth+1)
        inspect(int(node[COL['right']]),one,cursor+1,mask|(1<<bit),value|(1<<bit),depth+1)
    inspect(0,expected_order.tolist(),0,0,0,0)
    assert len(visited)==len(nodes)==22343 and len(leaves)==11172 and max(depths)==result['codec']['max_fork_path']
    logical=sum(archive[n].nbytes for n in ('nodes','book','order','rank','reps')); assert logical==result['codec']['logical_array_bytes']
    assert (HERE/'CODEC.npz').stat().st_size==result['codec']['serialized_bytes']
    maps={mode:{int(k):v for k,v in values.items()} for mode,values in result['maps'].items()}
    a,b=ord('가')-0xac00,ord('거')-0xac00; pa,_=path_from_string(a,strings,nodes); pb,_=path_from_string(b,strings,nodes)
    fork=next(ia for (ia,sa),(ib,sb) in zip(pa,pb) if sa!=sb); assert fork==result['codec']['witness_fork'] and nodes[fork,COL['bit']]==29
    archived_parents=np.load(HERE/'PARENTS.npz',allow_pickle=False); reads=np.load(HERE/'READS.npz',allow_pickle=False)
    u=np.full(11172,1/LEGAL); pair=np.full(11172,.02/(LEGAL-2)); pair[[a,b]]=.49
    tail=np.asarray([math.exp(-500+500*i/11171) for i in range(11172)]); tail=.7*tail/tail.sum()
    parents={'UNIFORM':u,'PAIR':pair,'TAIL':tail}; outside={'UNIFORM':(LEGAL-11172)/LEGAL,'PAIR':(LEGAL-11172)*.02/(LEGAL-2),'TAIL':.3}
    normalized_checks=0
    for name,parent in parents.items():
        assert np.allclose(parent,archived_parents[name],atol=1e-300,rtol=1e-12)
        assert abs(archived_parents[name+'_outside'][0]-outside[name])<1e-14
        for mode,coeffs in maps.items():
            q=local_read(parent,coeffs,nodes,order); main_q=reads[name+'_'+mode]
            assert np.all(q>0) and np.all(main_q>0) and np.max(np.abs(main_q/q-1))<1e-10
            assert abs(q.sum()+outside[name]-1)<1e-12; normalized_checks+=1
            saved=result['parent_checks'][name][mode]
            assert abs(q.min()/saved['min_Han_probability']-1)<1e-10
            for glyph in result['point_samples']:
                assert abs(saved['point_probabilities'][str(glyph)]/q[glyph]-1)<1e-10
            if mode=='ZERO': assert np.max(np.abs(q/parent-1))<1e-12
            if mode=='WITNESS':
                node=nodes[fork]; S=order[node[COL['lo']]:node[COL['hi']]]; outsideS=np.ones(11172,dtype=bool); outsideS[S]=False
                assert np.max(np.abs(q[outsideS]/parent[outsideS]-1))<1e-12 and abs(q[S].sum()-parent[S].sum())<1e-12
    # Independent arithmetic for supplied source Credit and full glyph losses.
    node=nodes[fork]; right=order[node[COL['mid']]:node[COL['hi']]]; S=order[node[COL['lo']]:node[COL['hi']]]
    b1=float(pair[right].sum()/pair[S].sum()); fixture=result['source_fixture']; assert abs(b1-fixture['parent_branch_p1'])<1e-14
    side_a=dict(pa)[fork]; side_b=dict(pb)[fork]
    N=np.asarray([1000,1000]); G=np.asarray([990*side_a+10*side_b-1000*b1,990*side_b+10*side_a-1000*b1]); H=np.asarray([1000*b1*(1-b1)]*2); theta=np.clip(G/(H+1),-1,1)
    assert np.array_equal(theta,[2*side_a-1,2*side_b-1]) and np.array_equal(N,fixture['N']) and np.allclose(G,fixture['G'],atol=1e-10,rtol=0) and np.allclose(H,fixture['H'],atol=1e-10,rtol=0)
    qs=[local_read(pair,{fork:float(v)},nodes,order) for v in theta]
    for source,q in enumerate(qs): assert np.max(np.abs(q/reads['SOURCE_'+str(source)]-1))<1e-10
    baseline=-math.log2(.49); improved=-(.99*math.log2(qs[0][a])+.01*math.log2(qs[0][b])+.99*math.log2(qs[1][b])+.01*math.log2(qs[1][a]))/2
    assert abs(baseline-fixture['baseline_bits_per_glyph'])<1e-12 and abs(improved-fixture['read_bits_per_glyph'])<1e-12 and baseline-improved>=.25
    assert abs(baseline-improved-fixture['gain_bits_per_glyph'])<1e-12
    ntheta=(500-1000*b1)/(1000*b1*(1-b1)+1); assert abs(ntheta)<1e-12
    for source in (0,1): assert abs(fixture['NULL_theta'][source]-ntheta)<1e-12 and np.max(np.abs(reads['NULL_'+str(source)]/pair-1))<1e-12
    assert fixture['compose_blocks']==4
    # Four independent histogram blocks reconstruct the same sufficient statistics.
    blocks=[(500,500*side_a),(500,490*side_a+10*side_b),(500,500*side_b),(500,490*side_b+10*side_a)]; combined_N=np.asarray([1000,1000]); combined_G=np.asarray([sum(t-n*b1 for n,t in blocks[:2]),sum(t-n*b1 for n,t in blocks[2:])]); combined_H=np.asarray([1000*b1*(1-b1)]*2)
    assert np.array_equal(combined_N,N) and np.allclose(combined_G,G,atol=1e-10,rtol=0) and np.allclose(combined_H,H,atol=1e-10,rtol=0)
    entries=json.loads((HERE/'SPARSE_LEDGER.json').read_text(encoding='utf8')); expected=Counter()
    for address in (0,1,4):
        for k in range(80): expected[address,0xac00+(k*137+address*53)%11172]+=(k+address)%7+1
        for y,n in ((ord('가'),100),(ord('거'),120),(32,30),(0x110000,10)): expected[address,y]+=n
    assert entries==[[ai,y,n] for (ai,y),n in sorted(expected.items())]
    index=np.load(HERE/'RANGE_INDEX.npz',allow_pickle=False)
    transformed=sorted((ai*R+int(rank[y-0xac00]),n) for (ai,y),n in expected.items() if 0xac00<=y<=0xd7a3)
    assert np.array_equal(index['key'],[k for k,n in transformed]) and np.array_equal(index['prefix'],np.append(0,np.cumsum([n for k,n in transformed])))
    reference_counts={}
    for address in (0,1,2,4,9):
        sums=np.zeros(len(nodes),dtype=np.int64); dense=np.zeros(11172); total=0
        for (ai,y),count in expected.items():
            if ai!=address: continue
            total+=count
            if 0xac00<=y<=0xd7a3:
                glyph=y-0xac00; route,leaf=path_from_string(glyph,strings,nodes); sums[leaf]+=count; dense[glyph]+=count
                for ni,side in route: sums[ni]+=count
        lo=address*R+nodes[:,COL['lo']]; hi=address*R+nodes[:,COL['hi']]
        actual=index['prefix'][np.searchsorted(index['key'],hi)]-index['prefix'][np.searchsorted(index['key'],lo)]
        assert np.array_equal(actual,sums)
        check=result['sparse_index']['checks'][str(address)]; assert check['all_node_queries']==len(nodes) and check['Han_count']==sums[0] and check['all_output_count']==total
        parent=(dense+32/LEGAL)/(total+32); corrected=local_read(parent,maps['NESTED'],nodes,order); nonHan=(total-dense.sum()+32*(LEGAL-11172)/LEGAL)/(total+32)
        assert abs(corrected.sum()+nonHan-1)<1e-12
        reference_counts[address]=(corrected,sums)
    assert result['sparse_index']['logical_bytes']==index['key'].nbytes+index['prefix'].nbytes and result['sparse_index']['empty_index']=='PASS'
    for check in result['sparse_index']['on_demand_point_checks']:
        address,glyph=check['address'],check['glyph']; expected_probability=reference_counts[address][0][glyph]
        assert abs(check['probability']/expected_probability-1)<1e-10
        route,_=path_from_string(glyph,strings,nodes); visited={0}
        for ni,side in route: visited.add(int(nodes[ni,COL['left']])); visited.add(int(nodes[ni,COL['right']]))
        assert check['prefix_queries']==len(visited)
    report=dict(status='PASS',codec_all_string_prefixes_leaves_forced_aliases='PASS',independent_leaf_rescaling_joint_normalization='PASS',normalized_parent_mode_cases=normalized_checks,synthetic_source_credit_NULL_compose='PASS',all_prefix_sparse_Count_queries='PASS',on_demand_points=len(result['sparse_index']['on_demand_point_checks']),result_sha256=sha(HERE/'RESULT.json'))
    (HERE/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8'); print(json.dumps(report))


if __name__=='__main__': main()
