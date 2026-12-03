import numpy as np
from solver import CertifiedObjective
from learning import BITS

class ContiguousObjective(CertifiedObjective):
    def __init__(self,groups,ridge=1.,bound=2.):
        super().__init__(groups,ridge,bound)
        counts=np.bincount(self.rows,minlength=len(self.sizes))
        self.offsets=np.concatenate(([0],np.cumsum(counts,dtype=np.int64)))
        if np.any(counts==0):raise ValueError('empty cell row')
        if len(self.rows)>1 and np.any(self.rows[1:]<self.rows[:-1]):raise ValueError('noncontiguous cell rows')
    def derivatives(self,theta):
        score=BITS@theta;shift=max(0.,float(score.max()));factor=np.exp(score-shift)
        weighted=self.mass*factor[self.masks]
        z=np.bincount(self.rows,weights=weighted,minlength=len(self.sizes))
        value=float(self.sizes@(np.log(z)+shift)-theta@self.observed+.5*self.ridge*(theta@theta))
        gradient=self.ridge*theta-self.observed;hessian=np.eye(12)*self.ridge
        for row,n in enumerate(self.sizes):
            take=slice(self.offsets[row],self.offsets[row+1])
            p=weighted[take]/z[row];phi=BITS[self.masks[take]];mean=p@phi
            gradient+=n*mean
            hessian+=n*(phi.T@(p[:,None]*phi)-np.outer(mean,mean))
        return value,gradient,hessian
