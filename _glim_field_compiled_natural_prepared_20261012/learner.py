"""Prepared complete-document 29-state objective; no optimizer runs on import.

Numeric state probabilities and sensitivities are not learned glyph embeddings.
Records carry frozen parent/routes and observed codec fields, not role labels.
"""
import math
import numpy as np

def atom_features(atom):
    flags=[0.0]*5
    if atom is None: category=0;code=0
    elif type(atom)==int and 0<=atom<2**58: category=1;code=atom
    elif atom==('EOS',): category=3;code=0
    elif isinstance(atom,tuple) and atom[0]=='U' and chr(atom[1]).isspace(): category=2;code=0
    else: category=4;code=0
    flags[category]=1.0
    return [float((code>>j)&1) for j in range(58)]+flags

def feature_pair(history,atom):
    recent=list(reversed(history[-2:]))+[None]*max(0,2-len(history))
    past=[v for a in recent for v in atom_features(a)]
    return np.asarray([1.0]+past),np.asarray([1.0]+atom_features(atom)+past)

def sigmoid(value):
    if value>=0: return 1/(1+math.exp(-value))
    e=math.exp(value);return e/(1+e)

class Objective:
    def __init__(self,ridge=.001,learn_write=True,fixed_eta=.5):
        self.theta=np.zeros(317,dtype=np.float64)
        self.ridge=ridge;self.learn_write=learn_write;self.fixed_eta=fixed_eta

    def loss_gradient(self,episodes,event_cap=4096,document_cap=13):
        """episode records: (packed_or_nonHan_atom, source_jong_or_None, p, routes).

        Every episode is a complete document ending in EOS. No hidden resets.
        Routes and parent are frozen, not differentiated by this objective.
        """
        if len(episodes)>document_cap: raise RuntimeError('DOCUMENT_CAP')
        gradient=np.zeros(317);loss=0.0;events=0
        for records in episodes:
            if not records or records[-1][0]!=('EOS',) or any(v[0]==('EOS',) for v in records[:-1]):
                raise ValueError('COMPLETE_DOCUMENT_EOS_REQUIRED')
            b=np.zeros(29);b[0]=1;db=np.zeros((29,317));history=()
            for t,(atom,jong,p,routes) in enumerate(records):
                if t>=event_cap: raise RuntimeError('EVENT_CAP_NO_TRUNCATION')
                s=np.asarray(routes,dtype=np.float64)
                if s.shape!=(29,) or not np.isfinite(s).all() or np.any(s<=0) or np.any(s>1) or s[0]!=p:
                    raise ValueError('FROZEN_ROUTES')
                if jong is None and np.any(s!=p): raise ValueError('NONHAN_PARENT_PRESERVATION')
                if jong is not None and (type(jong)!=int or not 0<=jong<28): raise ValueError('JONG_RANGE')
                xr,xw=feature_pair(history,atom)
                rho=sigmoid(float(self.theta[:127]@xr))
                eta=sigmoid(float(self.theta[127:]@xw)) if self.learn_write else self.fixed_eta
                if not 0<rho<1 or not 0<=eta<=1: raise ValueError('CONTROLLER_SATURATION')
                drho=np.zeros(317);drho[:127]=rho*(1-rho)*xr
                deta=np.zeros(317)
                if self.learn_write: deta[127:]=eta*(1-eta)*xw
                e=rho*p+(1-rho)*s;de=(p-s)[:,None]*drho[None,:]
                q=float(b@e);dq=db.T@e+b@de
                if not q>0 or not math.isfinite(q) or not np.isfinite(dq).all(): raise ValueError('NORMALIZER')
                c=b*e/q;dc=(db*e[:,None]+b[:,None]*de)/q-c[:,None]*(dq/q)[None,:]
                if jong is None: b,db=c,dc
                else:
                    b=(1-eta)*c;db=(1-eta)*dc-c[:,None]*deta[None,:]
                    b[jong+1]+=eta;db[jong+1]+=deta
                if abs(float(b.sum())-1)>1e-10 or np.max(np.abs(db.sum(axis=0)))>1e-8:
                    raise ValueError('STATE_AND_TANGENT_NORMALIZATION')
                loss-=math.log2(q);gradient-=dq/q/math.log(2);events+=1
                history=(history+(atom,))[-2:]
        loss+=.5*self.ridge*float(self.theta@self.theta);gradient+=self.ridge*self.theta
        return {'loss_bits_plus_penalty':loss,'gradient':gradient,'events':events,'truncated':False}
