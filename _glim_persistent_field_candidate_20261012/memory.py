"""Prepared explicit EMPTY+28-jong uncertainty states; not an embedding.

Routes must be normalized full distributions supplied by the frozen legal
output module. This component receives their probability of the observation.
No data loading, fitting or scoring occurs on import.
"""
import math

class FieldMemory:
    def __init__(self):
        self.b=[1.0]+[0.0]*28
        self.db=[0.0]*29

    def observe(self,parent_probability,routes,droutes,rho,drho,eta,deta,observed_jong):
        """One whole-stream tangent direction. Predict, observe, then Write.

        rho: parent Read weight. eta: LOAD probability after observation.
        routes[0] must equal the parent point probability (EMPTY fallback).
        observed_jong=None for nonHan; otherwise codec-derived integer0..27.
        Read/controller inputs and the parent must be past-only.
        """
        p=parent_probability
        if len(routes)!=29 or len(droutes)!=29 or routes[0]!=p:
            raise ValueError('ROUTE_CONTRACT')
        if not 0<p<=1 or not 0<rho<1 or not 0<=eta<=1:
            raise ValueError('PROBABILITY_SUPPORT')
        if any(not math.isfinite(v) for v in (*routes,*droutes,rho,drho,eta,deta)) or min(routes)<=0 or max(routes)>1:
            raise ValueError('FINITE_ROUTE_SUPPORT')
        emission=[rho*p+(1-rho)*v for v in routes]
        de=[drho*(p-v)+(1-rho)*dv for v,dv in zip(routes,droutes)]
        q=math.fsum(b*e for b,e in zip(self.b,emission))
        dq=math.fsum(db*e+b*d for b,db,e,d in zip(self.b,self.db,emission,de))
        posterior=[b*e/q for b,e in zip(self.b,emission)]
        dposterior=[(db*e+b*d)/q-c*dq/q for b,db,e,d,c in zip(self.b,self.db,emission,de,posterior)]
        if observed_jong is None:
            # NonHan routes must all preserve the parent, with no route tangent.
            if any(v!=p for v in routes) or any(droutes): raise ValueError('NONHAN_PARENT_PRESERVATION')
            self.b,self.db=posterior,dposterior
        else:
            if type(observed_jong)!=int or not 0<=observed_jong<28:
                raise ValueError('JONG_RANGE')
            self.b=[(1-eta)*c for c in posterior]
            self.db=[(1-eta)*dc-deta*c for c,dc in zip(posterior,dposterior)]
            self.b[observed_jong+1]+=eta
            self.db[observed_jong+1]+=deta
        if abs(math.fsum(self.b)-1)>1e-10 or abs(math.fsum(self.db))>1e-8:
            raise ValueError('STATE_NORMALIZATION')
        return q,dq
