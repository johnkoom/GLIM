"""Prepared exact-rational online reference. No training or runs on import.

Reduces visited joint cells; Fraction bit cost and physical resets remain costs.
No GLIM-exclusive execution claim and no backward implementation.
"""
from fractions import Fraction as F

class Layer:
    def __init__(self,antisymmetric=False):
        self.antisymmetric=antisymmetric
        self.scale=F(1);self.cells={};self.rows={}

    def get(self,i,j):
        if i>j: return (-1 if self.antisymmetric else 1)*self.get(j,i)
        return self.cells.get((i,j),F(0))*self.scale

    def row(self,i): return self.rows.get(i,F(0))*self.scale

    def multiply(self,factor):
        if factor==0:
            # Python disposal and Fraction size are not constant-cost proofs.
            self.cells={};self.rows={};self.scale=F(1)
        else: self.scale*=factor

    def add(self,i,j,delta):
        if not delta: return
        if i>j:
            i,j=j,i
            if self.antisymmetric: delta=-delta
        if i==j and self.antisymmetric:
            if delta: raise ValueError('ANTISYMMETRIC_DIAGONAL')
            return
        increment=delta/self.scale
        self.cells[i,j]=self.cells.get((i,j),F(0))+increment
        self.rows[i]=self.rows.get(i,F(0))+increment
        if i!=j:
            self.rows[j]=self.rows.get(j,F(0))+(-increment if self.antisymmetric else increment)

class Joint:
    def __init__(self):
        self.names=[None];self.index={None:0}
        self.symmetric=Layer();self.antisymmetric=Layer(True)
        self.symmetric.add(0,0,F(1))

    def get(self,i,j): return self.symmetric.get(i,j)+self.antisymmetric.get(i,j)
    def row(self,i): return self.symmetric.row(i)+self.antisymmetric.row(i)
    def column(self,i): return self.symmetric.row(i)-self.antisymmetric.row(i)

    def patch(self,deltas):
        for i,j in {tuple(sorted(pair)) for pair in deltas}:
            forward=deltas.get((i,j),F(0));reverse=deltas.get((j,i),F(0))
            self.symmetric.add(i,j,(forward+reverse)/2)
            self.antisymmetric.add(i,j,(forward-reverse)/2)

    def observe(self,y,parent_probability,han_mass,read,write,is_han):
        """Return Q(y), then apply posterior and Write; rational inputs only.

        Read/Write must be state-independent, matching the existing controller.
        Parent probability and Han mass must come from a past-only parent.
        """
        p=F(parent_probability);m=F(han_mass)
        lam=tuple(map(F,read));pi=tuple(map(F,write))
        if len(lam)!=3 or len(pi)!=4 or sum(lam)!=1 or sum(pi)!=1:
            raise ValueError('PROBABILITY_CONTRACT')
        if p<=0 or lam[0]<=0 or min(lam+pi)<0 or not 0<=m<=1:
            raise ValueError('PROBABILITY_SUPPORT')
        if is_han:
            if not p<=m: raise ValueError('HAN_MASS_CONTRACT')
            if y not in self.index:
                self.index[y]=len(self.names);self.names.append(y)
            k=self.index[y];n=len(self.names);a=lam[0]*p
            row_coeff={0:lam[1]*p,k:lam[1]*m}
            col_coeff={0:lam[2]*p,k:lam[2]*m}
            q=a+sum(v*self.row(i) for i,v in row_coeff.items())+sum(v*self.column(j) for j,v in col_coeff.items())
            selected={(i,j) for i in row_coeff for j in range(n)}|{(i,j) for j in col_coeff for i in range(n)}
            deltas={(i,j):(row_coeff.get(i,F(0))+col_coeff.get(j,F(0)))*self.get(i,j)/q for i,j in selected}
            self.symmetric.multiply(a/q);self.antisymmetric.multiply(a/q)
            self.patch(deltas)
            rows=[self.row(i) for i in range(n)];cols=[self.column(i) for i in range(n)]
            loads={}
            for j,v in enumerate(cols): loads[k,j]=loads.get((k,j),F(0))+pi[1]*v
            for i,v in enumerate(rows): loads[i,k]=loads.get((i,k),F(0))+pi[2]*v
            self.symmetric.multiply(pi[0]+pi[3]);self.antisymmetric.multiply(pi[0]-pi[3])
            self.patch(loads)
        else:
            q=p
            keep=pi[0]+pi[1]+pi[2]
            self.symmetric.multiply(keep+pi[3]);self.antisymmetric.multiply(keep-pi[3])
        return q
