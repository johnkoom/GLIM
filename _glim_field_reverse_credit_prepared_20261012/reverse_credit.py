"""Full-document reverse differentiation of the same 29-state predictor.

No fitting or data reads on import. Observation features and frozen output
routes are reused; all future errors reach every earlier Write decision.
"""
import math
import numpy as np
from learner import Objective,feature_pair,sigmoid

class ReverseObjective(Objective):
    def loss_gradient(self,episodes,event_cap=4096,document_cap=13):
        if len(episodes)>document_cap:raise RuntimeError('DOCUMENT_CAP')
        gradient=np.zeros(317);loss=0.;events=0
        for records in episodes:
            if not records or records[-1][0]!=('EOS',) or any(row[0]==('EOS',) for row in records[:-1]):
                raise ValueError('COMPLETE_DOCUMENT_EOS_REQUIRED')
            if len(records)>event_cap:raise RuntimeError('EVENT_CAP_NO_TRUNCATION')
            weights=np.zeros(29);weights[0]=1.;history=();frames=[]
            for atom,jong,p,routes in records:
                legal=np.asarray(routes,dtype=np.float64)
                if legal.shape!=(29,) or not np.isfinite(legal).all() or np.any(legal<=0) or np.any(legal>1) or legal[0]!=p:
                    raise ValueError('FROZEN_ROUTES')
                if jong is None and np.any(legal!=p):raise ValueError('NONHAN_PARENT_PRESERVATION')
                if jong is not None and (type(jong)!=int or not 0<=jong<28):raise ValueError('JONG_RANGE')
                xr,xw=feature_pair(history,atom)
                rho=sigmoid(float(self.theta[:127]@xr))
                eta=sigmoid(float(self.theta[127:]@xw)) if self.learn_write else self.fixed_eta
                if not 0<rho<1 or not 0<=eta<=1:raise ValueError('CONTROLLER_SATURATION')
                emissions=rho*p+(1-rho)*legal
                q=float(weights@emissions)
                if not 0<q<=1 or not math.isfinite(q):raise ValueError('NORMALIZER')
                posterior=weights*emissions/q
                frames.append((weights.copy(),posterior,q,rho,eta))
                if jong is None:weights=posterior
                else:
                    weights=(1-eta)*posterior
                    weights[jong+1]+=eta
                if abs(float(weights.sum())-1)>1e-10:raise ValueError('STATE_NORMALIZATION')
                loss-=math.log2(q);events+=1
                history=(history+(atom,))[-2:]
            # Terminal state has no extra loss; EOS emission is already included.
            future=np.zeros(29)
            for t in range(len(records)-1,-1,-1):
                atom,jong,p,routes=records[t]
                before,posterior,q,rho,eta=frames[t]
                legal=np.asarray(routes,dtype=np.float64)
                history=tuple(row[0] for row in records[max(0,t-2):t])
                xr,xw=feature_pair(history,atom)
                if jong is None:posterior_adjoint=future
                else:
                    write_adjoint=float(future[jong+1]-future@posterior)
                    if self.learn_write:
                        gradient[127:]+=write_adjoint*eta*(1-eta)*xw
                    posterior_adjoint=(1-eta)*future
                # z=b*e, c=z/q, q=sum(z). Includes the current -log2(q).
                z_adjoint=(posterior_adjoint-float(posterior_adjoint@posterior)-1/math.log(2))/q
                emission_adjoint=before*z_adjoint
                read_adjoint=float(emission_adjoint@(p-legal))
                gradient[:127]+=read_adjoint*rho*(1-rho)*xr
                future=(rho*p+(1-rho)*legal)*z_adjoint
                if not np.isfinite(future).all() or not np.isfinite(gradient).all():
                    raise ValueError('NONFINITE_ADJOINT')
        loss+=.5*self.ridge*float(self.theta@self.theta)
        gradient+=self.ridge*self.theta
        return {'loss_bits_plus_penalty':loss,'gradient':gradient,
                'events':events,'truncated':False,'credit':'FULL_DOCUMENT_REVERSE'}
