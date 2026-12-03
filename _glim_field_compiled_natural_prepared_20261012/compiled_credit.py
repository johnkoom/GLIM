"""Reusable active-bit conditions and full-document reverse differentiation.

No learned glyph vectors. Column numbers refer to existing controller
coefficients; every active condition is an observed bit or fixed status flag.
"""
import math
import numpy as np

def active_positions(atom):
    if atom is None:category=0;code=0
    elif type(atom)==int and 0<=atom<2**58:category=1;code=atom
    elif atom==('EOS',):category=3;code=0
    elif isinstance(atom,tuple) and atom[0]=='U' and chr(atom[1]).isspace():category=2;code=0
    else:category=4;code=0
    result=[]
    while code:
        bit=code&-code;result.append(bit.bit_length()-1);code-=bit
    return tuple(result+[58+category])

def compile_episodes(episodes,event_cap=4096,document_cap=13):
    if not 0<len(episodes)<=document_cap:raise ValueError('DOCUMENT_CAP_OR_EMPTY')
    output=[];cache={}
    def positions(atom):
        if atom not in cache:cache[atom]=active_positions(atom)
        return cache[atom]
    for records in episodes:
        if not records or records[-1][0]!=('EOS',) or any(r[0]==('EOS',) for r in records[:-1]):
            raise ValueError('COMPLETE_DOCUMENT_EOS_REQUIRED')
        if len(records)>event_cap:raise RuntimeError('EVENT_CAP_NO_TRUNCATION')
        n=len(records);rows=[];columns=[];jongs=[];parents=[];routes=[]
        older=last=None
        for t,(atom,jong,p,values) in enumerate(records):
            legal=np.asarray(values,dtype=np.float64)
            if legal.shape!=(29,) or not np.isfinite(legal).all() or np.any(legal<=0) or np.any(legal>1) or legal[0]!=p:
                raise ValueError('FROZEN_ROUTES')
            if jong is None and np.any(legal!=p):raise ValueError('NONHAN_PARENT_PRESERVATION')
            if jong is not None and (type(jong)!=int or not 0<=jong<28):raise ValueError('JONG_RANGE')
            read=[0]+[1+j for j in positions(last)]+[64+j for j in positions(older)]
            write=[127]+[128+j for j in positions(atom)]+[191+j for j in positions(last)]+[254+j for j in positions(older)]
            rows.extend([t]*len(read));columns.extend(read)
            rows.extend([n+t]*len(write));columns.extend(write)
            jongs.append(-1 if jong is None else jong);parents.append(p);routes.append(legal)
            older,last=last,atom
        item={'events':n,'condition_rows':np.asarray(rows,dtype=np.int32),
              'condition_columns':np.asarray(columns,dtype=np.int32),
              'jong':np.asarray(jongs,dtype=np.int8),'parent':np.asarray(parents,dtype=np.float64),
              'routes':np.asarray(routes,dtype=np.float64)}
        if np.any(item['condition_columns']<0) or np.any(item['condition_columns']>=317):raise ValueError('CONDITION_COLUMN')
        for value in item.values():
            if isinstance(value,np.ndarray):value.setflags(write=False)
        output.append(item)
    return output

def logistic(z):
    e=np.exp(-np.abs(z))
    return np.where(z>=0,1/(1+e),e/(1+e))

class CompiledObjective:
    def __init__(self,compiled,ridge=.001,learn_write=True,fixed_eta=.5):
        self.compiled=compiled;self.ridge=ridge;self.learn_write=learn_write;self.fixed_eta=fixed_eta
        self.theta=np.zeros(317,dtype=np.float64)

    def loss_gradient(self):
        if self.theta.shape!=(317,) or not np.isfinite(self.theta).all():raise ValueError('PARAMETERS')
        gradient=np.zeros(317);loss=0.;events=0
        for doc in self.compiled:
            n=doc['events'];rows=doc['condition_rows'];cols=doc['condition_columns']
            logits=np.bincount(rows,weights=self.theta[cols],minlength=2*n)
            gates=logistic(logits);rho=gates[:n]
            eta=gates[n:] if self.learn_write else np.full(n,self.fixed_eta)
            if np.any(rho<=0) or np.any(rho>=1) or np.any(eta<0) or np.any(eta>1):raise ValueError('CONTROLLER_SATURATION')
            legal=doc['routes'];parent=doc['parent'];jong=doc['jong']
            emissions=rho[:,None]*parent[:,None]+(1-rho)[:,None]*legal
            before=np.empty((n,29));posterior=np.empty((n,29));q=np.empty(n)
            state=np.zeros(29);state[0]=1.
            for t in range(n):
                before[t]=state;q[t]=state@emissions[t]
                if not 0<q[t]<=1 or not math.isfinite(q[t]):raise ValueError('NORMALIZER')
                posterior[t]=state*emissions[t]/q[t]
                if jong[t]<0:state=posterior[t]
                else:
                    state=(1-eta[t])*posterior[t];state[int(jong[t])+1]+=eta[t]
                if abs(float(state.sum())-1)>1e-10:raise ValueError('STATE_NORMALIZATION')
            gate_gradient=np.zeros(2*n);future=np.zeros(29)
            for t in range(n-1,-1,-1):
                if jong[t]<0:c_adjoint=future
                else:
                    write_adjoint=float(future[int(jong[t])+1]-future@posterior[t])
                    if self.learn_write:gate_gradient[n+t]=write_adjoint*eta[t]*(1-eta[t])
                    c_adjoint=(1-eta[t])*future
                z_adjoint=(c_adjoint-float(c_adjoint@posterior[t])-1/math.log(2))/q[t]
                read_adjoint=float((before[t]*z_adjoint)@(parent[t]-legal[t]))
                gate_gradient[t]=read_adjoint*rho[t]*(1-rho[t])
                future=emissions[t]*z_adjoint
                if not np.isfinite(future).all():raise ValueError('NONFINITE_ADJOINT')
            gradient+=np.bincount(cols,weights=gate_gradient[rows],minlength=317)
            loss-=float(np.log2(q).sum());events+=n
        loss+=.5*self.ridge*float(self.theta@self.theta);gradient+=self.ridge*self.theta
        if not math.isfinite(loss) or not np.isfinite(gradient).all():raise ValueError('NONFINITE_RESULT')
        return {'loss_bits_plus_penalty':loss,'gradient':gradient,'events':events,
                'truncated':False,'credit':'COMPILED_FULL_DOCUMENT_REVERSE'}
