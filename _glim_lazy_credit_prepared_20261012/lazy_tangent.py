"""Prepared rational directional Credit using shared global changes and patches.

No fit, natural data or model execution on import. Fraction cost is not O(1).
"""
from fractions import Fraction as F
from lazy_forward import Layer

class DifferentiatedLayer:
    # D = coefficient * P + residual, with the same symmetry as P.
    def __init__(self,antisymmetric=False):
        self.antisymmetric=antisymmetric
        self.primal=Layer(antisymmetric);self.residual=Layer(antisymmetric);self.coefficient=F(0)

    def get(self,i,j): return self.primal.get(i,j)
    def derivative(self,i,j): return self.coefficient*self.get(i,j)+self.residual.get(i,j)
    def row(self,i): return self.primal.row(i)
    def drow(self,i): return self.coefficient*self.row(i)+self.residual.row(i)

    def multiply(self,factor,dfactor):
        if factor:
            self.primal.multiply(factor);self.residual.multiply(factor)
            self.coefficient+=dfactor/factor
        else:
            # P'=0 but D'=dfactor*P. Transfer ownership of old P rather than
            # dropping its derivative or dividing by the zero primal factor.
            old=self.primal
            self.primal=Layer(self.antisymmetric)
            self.residual=old;self.residual.multiply(dfactor)
            self.coefficient=F(0)

    def add(self,i,j,delta,ddelta):
        self.primal.add(i,j,delta)
        self.residual.add(i,j,ddelta-self.coefficient*delta)

class JointTangent:
    def __init__(self):
        self.names=[None];self.index={None:0}
        self.symmetric=DifferentiatedLayer();self.antisymmetric=DifferentiatedLayer(True)
        self.symmetric.add(0,0,F(1),F(0))

    def get(self,i,j): return self.symmetric.get(i,j)+self.antisymmetric.get(i,j)
    def derivative(self,i,j): return self.symmetric.derivative(i,j)+self.antisymmetric.derivative(i,j)
    def row(self,i): return self.symmetric.row(i)+self.antisymmetric.row(i)
    def drow(self,i): return self.symmetric.drow(i)+self.antisymmetric.drow(i)
    def column(self,i): return self.symmetric.row(i)-self.antisymmetric.row(i)
    def dcolumn(self,i): return self.symmetric.drow(i)-self.antisymmetric.drow(i)

    def patch(self,changes):
        for i,j in {tuple(sorted(pair)) for pair in changes}:
            x,dx=changes.get((i,j),(F(0),F(0)))
            y,dy=changes.get((j,i),(F(0),F(0)))
            self.symmetric.add(i,j,(x+y)/2,(dx+dy)/2)
            self.antisymmetric.add(i,j,(x-y)/2,(dx-dy)/2)

    def observe(self,y,parent_probability,han_mass,read,dread,write,dwrite,is_han):
        p=F(parent_probability);m=F(han_mass)
        lam=tuple(map(F,read));dl=tuple(map(F,dread))
        pi=tuple(map(F,write));dp=tuple(map(F,dwrite))
        if len(lam)!=3 or len(dl)!=3 or len(pi)!=4 or len(dp)!=4:
            raise ValueError('ARITY')
        if sum(lam)!=1 or sum(pi)!=1 or sum(dl)!=0 or sum(dp)!=0 or min(lam+pi)<0:
            raise ValueError('NORMALIZATION')
        if not 0<p<=1 or not 0<=m<=1 or lam[0]<=0:
            raise ValueError('SUPPORT')
        if not is_han:
            keep=pi[0]+pi[1]+pi[2];dkeep=dp[0]+dp[1]+dp[2]
            self.symmetric.multiply(keep+pi[3],dkeep+dp[3])
            self.antisymmetric.multiply(keep-pi[3],dkeep-dp[3])
            return p,F(0)
        if not p<=m or y is None: raise ValueError('HAN_CONTRACT')
        if y not in self.index:
            self.index[y]=len(self.names);self.names.append(y)
        k=self.index[y];n=len(self.names)
        a=lam[0]*p;da=dl[0]*p
        rc={0:(lam[1]*p,dl[1]*p),k:(lam[1]*m,dl[1]*m)}
        cc={0:(lam[2]*p,dl[2]*p),k:(lam[2]*m,dl[2]*m)}
        q=a+sum(v*self.row(i) for i,(v,dv) in rc.items())+sum(v*self.column(j) for j,(v,dv) in cc.items())
        dq=da+sum(dv*self.row(i)+v*self.drow(i) for i,(v,dv) in rc.items())+sum(dv*self.column(j)+v*self.dcolumn(j) for j,(v,dv) in cc.items())
        selected={(i,j) for i in rc for j in range(n)}|{(i,j) for j in cc for i in range(n)}
        changes={}
        for i,j in selected:
            u,du=rc.get(i,(F(0),F(0)));v,dv=cc.get(j,(F(0),F(0)))
            old=self.get(i,j);dold=self.derivative(i,j)
            delta=(u+v)*old/q
            ddelta=((du+dv)*old+(u+v)*dold)/q-delta*dq/q
            changes[i,j]=(delta,ddelta)
        factor=a/q;dfactor=da/q-factor*dq/q
        self.symmetric.multiply(factor,dfactor);self.antisymmetric.multiply(factor,dfactor)
        self.patch(changes)
        rows=[(self.row(i),self.drow(i)) for i in range(n)]
        cols=[(self.column(i),self.dcolumn(i)) for i in range(n)]
        loads={}
        for j,(v,dv) in enumerate(cols): loads[k,j]=(pi[1]*v,dp[1]*v+pi[1]*dv)
        for i,(v,dv) in enumerate(rows):
            x,dx=loads.get((i,k),(F(0),F(0)))
            loads[i,k]=(x+pi[2]*v,dx+dp[2]*v+pi[2]*dv)
        self.symmetric.multiply(pi[0]+pi[3],dp[0]+dp[3])
        self.antisymmetric.multiply(pi[0]-pi[3],dp[0]-dp[3])
        self.patch(loads)
        return q,dq
