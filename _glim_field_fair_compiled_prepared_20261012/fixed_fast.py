"""Same adaptive Read with deterministic past source, batched sparse math."""
import math
import numpy as np
from compiled_credit import logistic

class FastFixedSourceObjective:
    def __init__(self,compiled,sources,ridge=.001):
        if len(compiled)!=len(sources):raise ValueError('DOCUMENT_ALIGNMENT')
        self.documents=[];self.ridge=ridge;self.theta=np.zeros(317)
        for doc,ids in zip(compiled,sources):
            if len(ids)!=doc['events'] or any(type(i)!=int or not 0<=i<29 for i in ids):raise ValueError('SOURCE_ALIGNMENT')
            keep=doc['condition_columns']<127
            self.documents.append({'events':doc['events'],'rows':doc['condition_rows'][keep],
                'columns':doc['condition_columns'][keep],'parent':doc['parent'],
                'selected_route':doc['routes'][np.arange(doc['events']),np.asarray(ids)]})
        for doc in self.documents:
            for array in doc.values():
                if isinstance(array,np.ndarray):array.setflags(write=False)

    def loss_gradient(self):
        if self.theta.shape!=(317,) or not np.isfinite(self.theta).all():raise ValueError('PARAMETERS')
        gradient=np.zeros(317);loss=0.;events=0
        for doc in self.documents:
            rows=doc['rows'];columns=doc['columns'];n=doc['events']
            rho=logistic(np.bincount(rows,weights=self.theta[columns],minlength=n))
            difference=doc['parent']-doc['selected_route']
            q=rho*doc['parent']+(1-rho)*doc['selected_route']
            if not np.isfinite(q).all() or np.any(q<=0) or np.any(q>1):raise ValueError('PROBABILITY')
            error=-difference*rho*(1-rho)/(q*math.log(2))
            gradient+=np.bincount(columns,weights=error[rows],minlength=317)
            loss-=float(np.log2(q).sum());events+=n
        loss+=.5*self.ridge*float(self.theta@self.theta);gradient+=self.ridge*self.theta
        return {'loss_bits_plus_penalty':loss,'gradient':gradient,'events':events,'truncated':False}
