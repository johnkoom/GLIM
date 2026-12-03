"""Convex full-likelihood learning over joint relation cells."""
import numpy as np
from scipy.optimize import minimize

BITS=((np.arange(4096)[:,None]>>np.arange(12))&1).astype(float)

class Objective:
    def __init__(self,groups,ridge=1.,bound=2.):
        self.ridge=ridge;self.bound=bound
        rows=[];masks=[];mass=[];sizes=[];observed=np.zeros(12);constant=0.
        for row,g in enumerate(groups):
            assert abs(sum(g['mass'].values())-1)<1e-12
            for mask,value in g['mass'].items():
                assert value>0 and 0<=mask<4096
                rows.append(row);masks.append(mask);mass.append(value)
            n=sum(g['observations'].values());sizes.append(n)
            for y,count in g['observations'].items():
                observed+=count*BITS[g['observed_mask'][y]]
                constant-=count*np.log(g['r_probability'][y])
        self.rows=np.array(rows,dtype=np.int32);self.masks=np.array(masks,dtype=np.int32)
        self.mass=np.array(mass);self.sizes=np.array(sizes,dtype=float)
        self.observed=observed;self.constant=constant
    def value_gradient(self,theta):
        score=BITS@theta;shift=max(0.,float(score.max()));factor=np.exp(score-shift)
        weighted=self.mass*factor[self.masks]
        z=np.bincount(self.rows,weights=weighted,minlength=len(self.sizes))
        assert np.all(z>0)
        value=float(self.sizes@(np.log(z)+shift)-theta@self.observed+self.constant+self.ridge*.5*(theta@theta))
        expectation=np.bincount(self.masks,weights=weighted*self.sizes[self.rows]/z[self.rows],minlength=4096)@BITS
        gradient=expectation-self.observed+self.ridge*theta
        return value,gradient
    def fit(self):
        result=minimize(self.value_gradient,np.zeros(12),jac=True,method='L-BFGS-B',bounds=[(-self.bound,self.bound)]*12,options={'maxiter':200,'gtol':1e-10,'ftol':1e-14})
        value,gradient=self.value_gradient(result.x)
        vertex=np.where(gradient>=0,-self.bound,self.bound)
        gap=max(0.,float(gradient@(result.x-vertex)))
        return {'theta':result.x.tolist(),'objective':value,'gradient':gradient.tolist(),'convex_box_gap_nat':gap,'iterations':int(result.nit),'function_evaluations':int(result.nfev),'optimizer_success':bool(result.success),'optimizer_message':str(result.message),'initial_objective':self.value_gradient(np.zeros(12))[0]}
