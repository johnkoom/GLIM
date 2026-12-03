"""Two-parameter state-dependent retention; baseline Read/Write logits frozen."""
import math
import numpy as np

def sigmoid(value):
    if value>=0:return 1/(1+math.exp(-value))
    e=math.exp(value);return e/(1+e)

def write_distribution(posterior,target_state,gates):
    c=np.asarray(posterior,dtype=float);eta=np.asarray(gates,dtype=float)
    if c.shape!=(29,) or eta.shape!=(29,) or not np.isfinite(c).all() or not np.isfinite(eta).all():raise ValueError('STATE_SHAPE')
    if np.any(c<0) or abs(float(c.sum())-1)>1e-10 or np.any(eta<0) or np.any(eta>1):raise ValueError('STATE_GATE_DOMAIN')
    if type(target_state)!=int or not 1<=target_state<29:raise ValueError('TARGET_STATE')
    result=(1-eta)*c;result[target_state]+=float(eta@c)
    return result

class RelationWriteObjective:
    def __init__(self,patterns,ridge=.001):
        if len(patterns)!=28 or len(set(patterns))!=28 or any(type(v)!=int or not 0<=v<2**23 for v in patterns):raise ValueError('JONG_PATTERNS')
        self.patterns=tuple(patterns);self.theta=np.zeros(2);self.ridge=ridge

    def features(self,jong):
        target=self.patterns[jong]
        result=np.zeros((29,2));result[0,0]=1.
        result[1:,1]=[(v^target).bit_count()/23 for v in self.patterns]
        return result

    def loss_gradient(self,episodes):
        """Point = (observed_jong_or_None, parent, 29routes, rho, base_write_logit).

        Frozen rho must be from the observed past, and the last point is EOS.
        Caller owns document/codec provenance. No optimizer runs here.
        """
        if not 0<len(episodes)<=13:raise ValueError('DOCUMENT_CAP')
        if self.theta.shape!=(2,) or not np.isfinite(self.theta).all():raise ValueError('PARAMETERS')
        gradient=np.zeros(2);loss=0.;events=0
        for points in episodes:
            if not points or points[-1]['symbol']!=0x110000 or any(v['symbol']==0x110000 for v in points[:-1]):raise ValueError('DOCUMENT_EOS')
            if len(points)>4096:raise RuntimeError('EVENT_CAP_NO_TRUNCATION')
            b=np.zeros(29);b[0]=1.;db=np.zeros((29,2))
            for point in points:
                j=point['jong'];p=point['parent'];s=np.asarray(point['routes'],dtype=float)
                rho=point['rho'];z=point['write_logit']
                if s.shape!=(29,) or not np.isfinite(s).all() or np.any(s<=0) or np.any(s>1) or s[0]!=p:raise ValueError('ROUTES')
                if not math.isfinite(z) or not 0<rho<1:raise ValueError('FROZEN_BASELINE')
                if j is None and np.any(s!=p):raise ValueError('NONHAN_PARENT')
                if j is not None and (type(j)!=int or not 0<=j<28):raise ValueError('JONG_RANGE')
                e=rho*p+(1-rho)*s;q=float(b@e);dq=db.T@e
                if not 0<q<=1 or not np.isfinite(dq).all():raise ValueError('NORMALIZER')
                c=b*e/q;dc=db*e[:,None]/q-c[:,None]*(dq/q)[None,:]
                if j is None:b,db=c,dc
                else:
                    x=self.features(j);eta=np.asarray([sigmoid(v) for v in z+x@self.theta])
                    deta=eta[:,None]*(1-eta[:,None])*x
                    b=(1-eta)*c
                    db=(1-eta[:,None])*dc-c[:,None]*deta
                    b[j+1]+=float(eta@c)
                    db[j+1]+=np.sum(deta*c[:,None]+eta[:,None]*dc,axis=0)
                if abs(float(b.sum())-1)>1e-10 or np.max(np.abs(db.sum(axis=0)))>1e-8:raise ValueError('STATE_TANGENT_NORMALIZATION')
                loss-=math.log2(q);gradient-=dq/q/math.log(2);events+=1
        loss+=.5*self.ridge*float(self.theta@self.theta);gradient+=self.ridge*self.theta
        return {'loss_bits_plus_penalty':loss,'gradient':gradient,'events':events,'truncated':False}
