"""Numerical derivatives and conditional-exchange cancellation fixtures."""
import numpy as np
def check(c):
    rng=np.random.default_rng(14201);p0=rng.uniform(.1,1,(6,19));p0/=p0.sum(axis=1)[:,None]
    y=np.array([1,2,3,4,7,7]);pairs=np.array([[0,1],[2,3],[4,5]])
    z=np.array([0,0,1,1,0,0]);q=np.array([0,1,1,0,0,1])
    projection,components,ranks=c.graph_projection(z,q,y,pairs,2)
    functions=[c.conditional_fun(p0,y,pairs,z,q,2)[0],c.raw_fun(p0,y,np.column_stack((z-.5,q-.5)),np.eye(38)),
       c.raw_fun(p0,y,np.column_stack(((1-z)*(q-.5),z*(q-.5))),projection)]
    derivative_error=0.;hessian_error=0.
    for fn in functions:
        v=rng.normal(0,.1,38);val,g,h=fn(v);eps=1e-6
        for k in range(38):
            d=np.zeros(38);d[k]=eps
            numeric=(fn(v+d,False)[0]-fn(v-d,False)[0])/(2*eps)
            derivative_error=max(derivative_error,abs(numeric-g[k]))
        for k in [0,7,19,25]:
            d=np.zeros(38);d[k]=eps
            numeric=(fn(v+d)[1]-fn(v-d)[1])/(2*eps)
            hessian_error=max(hessian_error,float(np.max(np.abs(numeric-h[:,k]))))
    assert derivative_error<1e-7 and hessian_error<1e-7
    conditional,info=c.conditional_fun(p0,y,pairs,z,q,2)
    assert info['full_pairs']==3 and info['distinct_output_pairs']==2
    coef=rng.normal(0,.2,(2,19));alpha=rng.normal(0,.7,(2,19));maximum=0.
    for i,j in pairs[:2]:
        logits_i=np.log(p0[i])+alpha[z[i]]+(q[i]-.5)*coef[z[i]]
        logits_j=np.log(p0[j])+alpha[z[j]]+(q[j]-.5)*coef[z[j]]
        cc,dd=y[i],y[j]
        actual=(logits_i[cc]-logits_i[dd])-(logits_j[cc]-logits_j[dd])
        formula=np.log(p0[i,cc]*p0[j,dd]/(p0[i,dd]*p0[j,cc]))+(q[i]-q[j])*(coef[z[i],cc]-coef[z[i],dd])
        maximum=max(maximum,abs(actual-formula))
    assert maximum<1e-12
    return {'gradient_error':derivative_error,'hessian_error':hessian_error,'source_cancellation_error':maximum,
        'equal_output_probability':1,'scope':'Fixed algebra fixtures, no natural fits.'}
