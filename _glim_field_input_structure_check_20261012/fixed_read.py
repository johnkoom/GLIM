"""Prepared adaptive Read controls with source IDs from the observed past."""
import math
import numpy as np
from learner import Objective,feature_pair,sigmoid

class FixedSourceObjective(Objective):
    def loss_gradient_fixed(self,episodes,source_ids,event_cap=4096):
        if len(episodes)!=len(source_ids) or len(episodes)>13:raise ValueError('DOCUMENT_ALIGNMENT')
        loss=0.0;gradient=np.zeros(317);events=0
        for records,sources in zip(episodes,source_ids):
            if len(records)!=len(sources) or not records or records[-1][0]!=('EOS',) or any(v[0]==('EOS',) for v in records[:-1]):
                raise ValueError('COMPLETE_DOCUMENT_ALIGNMENT')
            history=()
            for t,((atom,j,p,routes),source) in enumerate(zip(records,sources)):
                if t>=event_cap:raise RuntimeError('EVENT_CAP_NO_TRUNCATION')
                if type(source)!=int or not 0<=source<29:raise ValueError('SOURCE_RANGE')
                xr,_=feature_pair(history,atom);rho=sigmoid(float(self.theta[:127]@xr));s=routes[source]
                q=rho*p+(1-rho)*s
                if not 0<q<=1 or not math.isfinite(q):raise ValueError('PROBABILITY')
                loss-=math.log2(q)
                gradient[:127]-=(p-s)*rho*(1-rho)*xr/q/math.log(2)
                history=(history+(atom,))[-2:];events+=1
        loss+=.5*self.ridge*float(self.theta@self.theta);gradient+=self.ridge*self.theta
        return {'loss_bits_plus_penalty':loss,'gradient':gradient,'events':events,'truncated':False}
