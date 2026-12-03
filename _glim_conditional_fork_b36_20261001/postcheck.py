"""Finish the declared duplicate-source contrast without new natural evaluation."""
import hashlib,json,math
from pathlib import Path
import core
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    added=json.loads((HERE/'POSTCHECK_LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(x['path']))==x['sha256'] for x in added['files'])
    e=np.repeat([0,0,1,1],2000); z=np.repeat([0,1,0,1],2000); X=np.column_stack((e,z)).astype(np.uint8); b=np.where(e,.5,.001); t=np.zeros(8000); t[:2]=1; t[2000:2002]=1; t[6000:]=1
    R=dict(n=8000,info=[dict(rows=np.arange(8000),b=b,t=t,residual=t-b,variance=b*(1-b))])
    NE,GE,HE=core.moments(R,core.encoded(X,[0])); NZ,GZ,HZ=core.moments(R,core.encoded(X,[1]))
    assert np.allclose(GE[:,0],0,atol=1e-10,rtol=0) and np.allclose(core.learned(GE,HE),0,atol=1e-10,rtol=0)
    assert np.array_equal(NZ[:,0],[4000,4000,0,0]) and np.allclose(GZ[:,0],[-1000,1000,0,0],atol=1e-10,rtol=0) and np.allclose(HZ[:,0],[501.998,501.998,0,0],atol=1e-8,rtol=0)
    root=core.root_choice(R,R); selected,scan=core.select(X,X,[(0,),(1,)],R,R,root); assert root['query'] is None and selected['features']==[1]
    fitted=core.refit(selected,X,R,root); assert fitted['theta']==[-1.,1.,0.,0.]
    actual=float(core.log_ratio(fitted,X,R).sum()/math.log(2))
    expected=0.
    for ev in (0,1):
        for zv in (0,1):
            base=.001 if ev==0 else .5; ones=2 if ev==0 else 2000*zv; theta=-1 if zv==0 else 1
            expected+=ones*math.log2(math.exp(theta)/((1-base)+base*math.exp(theta)))+(2000-ones)*math.log2(1/((1-base)+base*math.exp(theta)))
    assert abs(actual-expected)<1e-8 and actual>selected['penalty_bits']
    report=dict(status='PASS_SUPPLEMENTARY_DECLARED_PREREQUISITE',order='after natural run; no natural refit or new score',duplicate_E_zero_residual=True,useful_Z_selected=True,theta=fitted['theta'],analytic_gain_bits=expected,actual_gain_bits=actual,selected_cost_bits=selected['penalty_bits'],original_result_sha256=sha(HERE/'RESULT.json'))
    (HERE/'POSTCHECK.json').write_text(json.dumps(report,indent=2),encoding='utf8'); print(json.dumps(report))
if __name__=='__main__': main()
