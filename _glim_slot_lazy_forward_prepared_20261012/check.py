"""One fixed rational-equivalence diagnostic; no fitting or natural inputs."""
import itertools
import json
from fractions import Fraction as F
from pathlib import Path
from lazy_forward import Joint

HERE=Path(__file__).resolve().parent
A,B,C,D=42221288919400448,42221288920629248,42221288921689088,42221288921693184
HAN={A,B,C,D};SPACE=('U',32)
PARENT={x:F(1,5) for x in HAN|{SPACE}}
READ=((F(1,3),)*3,(F(1,2),F(1,2),F(0)),(F(1,4),F(0),F(3,4)))
WRITES=((F(1),F(0),F(0),F(0)),(F(0),F(1),F(0),F(0)),
        (F(0),F(0),F(1),F(0)),(F(0),F(0),F(0),F(1)))

def dense_step(belief,y,read,write):
    emission={}
    for state in belief:
        value=PARENT[y]
        if y in HAN:
            routes=[PARENT[y]/F(4,5)]+[PARENT[y]/F(4,5) if v is None else F(v==y) for v in state]
            value=F(4,5)*sum(w*r for w,r in zip(read,routes))
        emission[state]=value
    q=sum(belief[s]*emission[s] for s in belief)
    result={}
    for (u,v),prior in belief.items():
        destinations=((u,v),(y,v) if y in HAN else (u,v),
                      (u,y) if y in HAN else (u,v),(v,u))
        for dest,w in zip(destinations,write):
            if w: result[dest]=result.get(dest,F(0))+prior*emission[u,v]*w/q
    return q,result

def main():
    sequences=[s for length in range(1,4) for s in itertools.product((A,B,SPACE),repeat=length)]
    sequences.append((A,B,SPACE,C,D,A,SPACE,B))
    trajectories=steps=0
    for profile in range(3):
        for sequence in sequences:
            fast=Joint();dense={(None,None):F(1)}
            for t,y in enumerate(sequence):
                read=READ[t%3]
                write=((F(1,4),)*4 if profile==0 else WRITES[t%4] if profile==1
                       else (F(1,8),F(1,4),F(1,8),F(1,2)))
                q,dense=dense_step(dense,y,read,write)
                actual=fast.observe(y,PARENT[y],F(4,5),read,write,y in HAN)
                assert actual==q, 'Q_MISMATCH'
                for i,u in enumerate(fast.names):
                    assert fast.row(i)==sum(v for (a,b),v in dense.items() if a==u), 'ROW_MISMATCH'
                    assert fast.column(i)==sum(v for (a,b),v in dense.items() if b==u), 'COLUMN_MISMATCH'
                    for j,v in enumerate(fast.names):
                        assert fast.get(i,j)==dense.get((u,v),F(0)), 'JOINT_MISMATCH'
                assert sum(dense.values())==1
                steps+=1
            trajectories+=1
    (HERE/'RESULT.json').write_text(json.dumps({'verdict':'PASS_EXACT_RATIONAL_FORWARD_IN_FIXED_SCOPE',
        'trajectories':trajectories,'steps':steps,'tolerance':0,'fit_runs':0,'natural_scores':0,
        'speed_advantage_measured':False,'backward_validated':False,'glim_exclusive_gain':False},indent=2),encoding='utf-8')

if __name__=='__main__': main()
