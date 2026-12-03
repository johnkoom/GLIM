import numpy as np
from learning import Objective,BITS

class CertifiedObjective(Objective):
    def derivatives(self,theta):
        score=BITS@theta;shift=max(0.,float(score.max()));factor=np.exp(score-shift)
        weighted=self.mass*factor[self.masks]
        z=np.bincount(self.rows,weights=weighted,minlength=len(self.sizes))
        value=float(self.sizes@(np.log(z)+shift)-theta@self.observed+.5*self.ridge*(theta@theta))
        gradient=self.ridge*theta-self.observed
        hessian=np.eye(12)*self.ridge
        for row,n in enumerate(self.sizes):
            take=self.rows==row;p=weighted[take]/z[row];phi=BITS[self.masks[take]]
            mean=p@phi
            gradient+=n*mean
            hessian+=n*(phi.T@(p[:,None]*phi)-np.outer(mean,mean))
        return value,gradient,hessian
    def solve(self,callback):
        theta=np.zeros(12);reason='ITERATION_LIMIT';success=False;evaluations=0
        for iteration in range(201):
            value,g,h=self.derivatives(theta);evaluations+=1
            vertex=np.where(g>=0,-self.bound,self.bound)
            gap=max(0.,float(g@(theta-vertex)))
            state={'iteration':iteration,'theta':theta.tolist(),'gradient':g.tolist(),'convex_box_gap_nat':gap,'reduced_objective':value,'full_objective':value+self.constant,'maximum_abs_gradient':float(np.max(np.abs(g))),'boundary_coordinates':np.flatnonzero(np.abs(theta)>=self.bound-1e-12).tolist()}
            callback(state)
            if gap<=1e-7:success=True;reason='CONVEX_BOX_GAP';break
            if iteration==200:break
            free=((theta>-self.bound+1e-12)&(theta<self.bound-1e-12))|((theta<=-self.bound+1e-12)&(g<0))|((theta>=self.bound-1e-12)&(g>0))
            direction=np.zeros(12)
            if np.any(free):direction[free]=-np.linalg.solve(h[np.ix_(free,free)],g[free])
            projected=np.clip(theta+direction,-self.bound,self.bound)-theta
            if g@projected>=0:direction=-g
            accepted=False
            for backtrack in range(40):
                candidate=np.clip(theta+(2.**-backtrack)*direction,-self.bound,self.bound)
                delta=candidate-theta;descent=float(g@delta)
                if descent>=0:continue
                nv,_,_=self.derivatives(candidate);evaluations+=1
                slack=32*np.finfo(float).eps*max(1.,abs(value))
                if nv<=value+1e-4*descent+slack:theta=candidate;accepted=True;break
            if not accepted:reason='LINE_SEARCH_NO_DESCENT';break
        return {**state,'optimizer_success':success,'optimizer_message':reason,'iterations':iteration,'function_evaluations':evaluations,'initial_objective':self.value_gradient(np.zeros(12))[0]}
