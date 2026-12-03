"""Independent dense probability products and exact count reference, no main import."""
import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[n]='1'
import json,math,hashlib,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def cost(k,M,N,Q):
    if k==0: return 0.
    alphabet=math.log2(Q) if k==1 else math.log2(Q-1)+math.log2(math.factorial(Q)/(math.factorial(k)*math.factorial(Q-k)))
    parameters=2*k; addr=math.log2(M)+1+alphabet
    return addr+max(parameters*math.log2(3)+math.log2(N),parameters*math.log2(N)/2)+1

def read(parent,theta,nodes,rank):
    result=parent.copy(); logratio=np.zeros(11172)
    for ni,v in theta.items():
        lo,hi,mid=map(int,nodes[ni,:3]); left=(rank>=lo)&(rank<mid); right=(rank>=mid)&(rank<hi); b=parent[right].sum()/(parent[left].sum()+parent[right].sum()); normal=(1-b)+b*math.exp(v)
        result[left]/=normal; result[right]*=math.exp(v)/normal; logratio[left]-=math.log(normal); logratio[right]+=v-math.log(normal)
    assert np.all(result>0) and abs(result.sum()-.98)<1e-12; return result,logratio

def events(nodes,order,pool,per_source,null=False):
    rows=[]
    for z in (0,1):
        for j,ni in enumerate(pool):
            total=per_source//2; right=total//2 if null else total*(55 if z==0 else 45)//100
            rows.extend([(z,j,0,int(order[int(nodes[ni,0])]),total-right),(z,j,1,int(order[int(nodes[ni,2])]),right)])
    return rows

def inspect(parents,pool,nodes,rank,order,flags,null=False):
    fit=events(nodes,order,pool,10000,null); select=events(nodes,order,pool,4000,null); N=np.zeros((2,2),dtype=int); G=np.zeros((2,2)); H=np.zeros((2,2)); b=np.zeros((2,2))
    for z in (0,1):
        for j,ni in enumerate(pool):
            lo,hi,mid=map(int,nodes[ni,:3]); prob=parents[z][(rank>=mid)&(rank<hi)].sum()/parents[z][(rank>=lo)&(rank<hi)].sum(); group=flags[z]; b[group,j]=prob
            observations=[r for r in fit if r[0]==z and r[1]==j]; N[group,j]=sum(r[4] for r in observations); G[group,j]=sum(r[4]*(r[2]-prob) for r in observations); H[group,j]=sum(r[4]*prob*(1-prob) for r in observations)
    theta=np.minimum(1,np.maximum(-1,G/(H+1))); scores=[]
    for k in (0,1,2):
        for subset in itertools.combinations(range(2),k):
            prediction=[read(parents[z],{pool[j]:float(theta[flags[z],j]) for j in subset},nodes,rank)[0] for z in (0,1)]; gain=sum(c*math.log2(prediction[z][glyph]/parents[z][glyph]) for z,j,t,glyph,c in select); charge=cost(k,1190,20000,6); scores.append(dict(subset=list(subset),gain_bits=gain,cost_bits=charge,score_bits=gain-charge))
    return dict(N=N,G=G,H=H,b=b,theta=theta,scores=scores,selected=max(scores,key=lambda v:v['score_bits'])['subset'])

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files']); r=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); arc=np.load(HERE/'PROBABILITIES.npz',allow_pickle=False); assert sha(HERE/'PROBABILITIES.npz')==r['probability_archive_sha256']
    codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes,rank,order,book=codec['nodes'],codec['rank'],codec['order'],codec['book']; pool=[int(nodes[0,3]),int(nodes[0,4])]; assert pool==r['pool']; parent=np.zeros(11172)
    for ni in pool:
        lo,hi,mid=map(int,nodes[ni,:3]); left=(rank>=lo)&(rank<mid); right=(rank>=mid)&(rank<hi); parent[left]=.245/int(left.sum()); parent[right]=.245/int(right.sum())
    assert np.array_equal(parent,arc['parent']) and abs(parent.sum()+r['outside_mass']-1)<1e-12
    flags=[(int(book[ord(w[-2])-0xac00])>>44)&1 for w in ('가나다','가라다')]; assert flags==r['source_flags']
    for word,state in zip(r['source_words'],r['source_states']):
        binary=''.join(format(int(book[ord(ch)-0xac00]),'058b') for ch in word); assert [len(word),str(int(binary,2))]==state
    known=[read(parent,{ni:math.log(.55/.45)*(1 if z==0 else -1) for ni in pool},nodes,rank)[0] for z in (0,1)]
    for case,parents,null in (('valid',[parent,parent],False),('NULL',[parent,parent],True),('already_known',known,False)):
        test=inspect(parents,pool,nodes,rank,order,flags,null); saved=r[case]
        for key in ('N','G','H','b','theta'): assert np.allclose(test[key],saved[key],atol=1e-9,rtol=0)
        assert test['selected']==saved['selected']
        for a,b in zip(test['scores'],saved['scores']):
            assert a['subset']==b['subset'] and all(abs(a[k]-b[k])<1e-8 for k in ('gain_bits','cost_bits','score_bits'))
    assert r['valid']['selected']==[0,1] and r['NULL']['selected']==r['already_known']['selected']==[]
    old=max(math.log2(1190*6)+2*math.log2(3)+math.log2(20000)+1,math.log2(1190*6)+math.log2(20000)+1); assert abs(old-r['old_single_cost_bits'])<1e-12 and abs(cost(1,1190,20000,6)-old-1)<1e-12
    assert all(v['gain_bits']<old for v in r['valid']['scores'] if len(v['subset'])==1)
    maxerr=0.
    for z in (0,1):
        theta={pool[j]:r['valid']['theta'][flags[z]][j] for j in range(2)}; p,logs=read(parent,theta,nodes,rank); maxerr=max(maxerr,float(np.max(np.abs(p-arc['joint'+str(z)])))); assert np.max(np.abs(np.log(p/parent)-logs))<1e-12
        assert np.max(np.abs(known[z]-arc['known'+str(z)]))<1e-12
    nested={int(k):v for k,v in r['nested_theta'].items()}; p,logs=read(parent,nested,nodes,rank); maxerr=max(maxerr,float(np.max(np.abs(p-arc['nested'])))); assert maxerr<1e-12 and np.max(np.abs(np.log(p/parent)-logs))<1e-12
    zero=read(parent,{ni:0 for ni in pool},nodes,rank)[0]; assert np.max(np.abs(zero/parent-1))<1e-12
    # Fixed-parent integer counts halve exactly, so N/G/H sum; +1 prior is applied once.
    assert all(c%2==0 for z,j,t,glyph,c in events(nodes,order,pool,10000)); assert r['fixed_parent_moments_compose']
    gain=sum(c*math.log2(arc['joint'+str(1-z)][glyph]/parent[glyph]) for z,j,t,glyph,c in events(nodes,order,pool,4000)); assert abs(gain-r['swap_gain_bits'])<1e-8 and gain<0
    out=dict(status='PASS',provided_source_and_queries=True,independent_counts_cost_selection=True,dense_legal_joint_and_nested_path_sum=True,max_probability_error=maxerr,NULL_and_already_known_rejected=True,outside_bucket_preserved=True,result_sha256=sha(HERE/'RESULT.json')); (HERE/'AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
