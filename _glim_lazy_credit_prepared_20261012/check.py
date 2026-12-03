"""Fixed rational tangent equivalence, not model learning or quality scoring."""
import itertools,json
from fractions import Fraction as F
from pathlib import Path
from lazy_tangent import JointTangent

HERE=Path(__file__).resolve().parent
A,B,C,D=42221288919400448,42221288920629248,42221288921689088,42221288921693184
SPACE=('U',32);HAN={A,B,C,D};PARENT={x:F(1,5) for x in HAN|{SPACE}}

def dense_step(belief,derivative,y,read,dread,write,dwrite):
    emissions={};demissions={}
    for state in belief:
        routes=([PARENT[y]]+[PARENT[y] if v is None else F(4,5)*F(v==y) for v in state]
                if y in HAN else [PARENT[y]]*3)
        emissions[state]=sum(w*r for w,r in zip(read,routes))
        demissions[state]=sum(w*r for w,r in zip(dread,routes))
    q=sum(belief[s]*emissions[s] for s in belief)
    dq=sum(derivative[s]*emissions[s]+belief[s]*demissions[s] for s in belief)
    b={};db={};asymmetry=F(0)
    posterior={s:belief[s]*emissions[s]/q for s in belief}
    for s in posterior:
        asymmetry=max(asymmetry,abs(posterior[s]-posterior.get(s[::-1],F(0))))
    for (u,v),prior in belief.items():
        c=posterior[u,v]
        dc=(derivative[u,v]*emissions[u,v]+prior*demissions[u,v])/q-c*dq/q
        targets=((u,v),(y,v) if y in HAN else (u,v),(u,y) if y in HAN else (u,v),(v,u))
        for target,w,dw in zip(targets,write,dwrite):
            if w or dw:
                b[target]=b.get(target,F(0))+c*w
                db[target]=db.get(target,F(0))+dc*w+c*dw
    witness=(y in HAN and write[0]==write[3] and dwrite[0]!=dwrite[3] and asymmetry>0)
    return q,dq,b,db,witness

def main():
    sequences=[s for n in range(1,4) for s in itertools.product((A,B,SPACE),repeat=n)]
    sequences.append((A,B,SPACE,C,D,A,SPACE,B,A,C,SPACE,D,A,B,SPACE,A,B))
    steps=witnesses=trajectories=0
    for profile in range(3):
        for sequence in sequences:
            lazy=JointTangent();b={(None,None):F(1)};db={(None,None):F(0)}
            for t,y in enumerate(sequence):
                read=(F(1,2),F(1,3),F(1,6))
                dread=(F(0),F(1,7),F(-1,7)) if profile!=1 else (F(0),)*3
                write=(F(1,4),)*4 if profile==0 or (profile==2 and t%2==0) else (F(1,8),F(1,4),F(1,8),F(1,2))
                dwrite=(F(1,7),F(0),F(0),F(-1,7))
                q,dq,b,db,witness=dense_step(b,db,y,read,dread,write,dwrite)
                actual,dactual=lazy.observe(y,PARENT[y],F(4,5),read,dread,write,dwrite,y in HAN)
                assert (actual,dactual)==(q,dq), 'Q_OR_DQ_MISMATCH'
                for i,u in enumerate(lazy.names):
                    assert lazy.row(i)==sum(v for (a,c),v in b.items() if a==u)
                    assert lazy.drow(i)==sum(v for (a,c),v in db.items() if a==u)
                    assert lazy.column(i)==sum(v for (a,c),v in b.items() if c==u)
                    assert lazy.dcolumn(i)==sum(v for (a,c),v in db.items() if c==u)
                    for j,v in enumerate(lazy.names):
                        assert lazy.get(i,j)==b.get((u,v),F(0)), 'PRIMAL_MISMATCH'
                        assert lazy.derivative(i,j)==db.get((u,v),F(0)), 'DERIVATIVE_MISMATCH'
                assert sum(b.values())==1 and sum(db.values())==0
                steps+=1;witnesses+=witness
            trajectories+=1
    assert witnesses>0, 'ZERO_FACTOR_NONZERO_DERIVATIVE_NOT_EXERCISED'
    (HERE/'RESULT.json').write_text(json.dumps({'verdict':'PASS_EXACT_RATIONAL_SHARED_TANGENT_FIXED_SCOPE',
        'trajectories':trajectories,'steps':steps,'zero_factor_nonzero_derivative_witnesses':witnesses,
        'tolerance':0,'fit_runs':0,'natural_scores':0,'full_parameter_gradient_validated':False,
        'speed_advantage_measured':False,'glim_exclusive_gain':False},indent=2),encoding='utf-8')

if __name__=='__main__': main()
