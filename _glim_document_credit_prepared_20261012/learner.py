"""Unexecuted learner preparation. No experiment starts on import."""
import math
from forward_reference import forward_backward, ACTIONS

def atom_features(atom,han_atoms):
    # 58 packed bits and five status flags; no atom-indexed learned embedding.
    flags=[0.0]*5
    if atom is None: kind=0
    elif atom in han_atoms: kind=1
    elif atom==('EOS',): kind=3
    elif isinstance(atom,tuple) and atom[0]=='U' and chr(atom[1]).isspace(): kind=2
    else: kind=4
    flags[kind]=1.0
    code=atom if kind==1 else 0
    if kind==1 and (type(code)!=int or not 0<=code<2**58): raise ValueError('NOT_PACKED58')
    return [float((code>>bit)&1) for bit in range(58)]+flags

def features(prefix,han_atoms,current=None,write=False):
    atoms=[prefix[-1] if prefix else None,prefix[-2] if len(prefix)>1 else None]
    if write: atoms.insert(0,current)
    return [1.0]+[x for atom in atoms for x in atom_features(atom,han_atoms)]

def softmax(rows,x):
    logits=[math.fsum(a*b for a,b in zip(row,x)) for row in rows]
    top=max(logits);weights=[math.exp(v-top) for v in logits];z=math.fsum(weights)
    return [v/z for v in weights]

class Learner:
    def __init__(self,han_atoms,orientation=1,ridge=0.001):
        if orientation not in (-1,1): raise ValueError('ORIENTATION')
        self.han_atoms=frozenset(han_atoms);self.ridge=ridge
        self.read=[[0.0]*127 for _ in range(3)]
        self.write=[[0.0]*190 for _ in ACTIONS]
        self.read[1][0]=orientation*0.02;self.read[2][0]=-orientation*0.02

    def loss_gradient(self,episodes,gradient=True):
        # episodes contain only observations and a frozen, past-only parent API.
        if len(episodes)>4: raise RuntimeError('EPISODE_CAP')
        gr=[[0.0]*127 for _ in range(3)];gw=[[0.0]*190 for _ in ACTIONS]
        loss=0.0;events=0
        for observations,parent in episodes:
            read=lambda t,p:softmax(self.read,features(p,self.han_atoms))
            write=lambda t,p,y:softmax(self.write,features(p,self.han_atoms,y,True))
            trace=forward_backward(observations,self.han_atoms,parent,read,write)
            loss-=trace['log_likelihood']/math.log(2);events+=len(observations)
            if not gradient: continue
            prefix=()
            for t,y in enumerate(observations):
                xr=features(prefix,self.han_atoms);xw=features(prefix,self.han_atoms,y,True)
                pr=softmax(self.read,xr);pw=softmax(self.write,xw)
                for k in range(3):
                    delta=(pr[k]-trace['read_responsibilities'][t][k])/math.log(2)
                    for j,x in enumerate(xr): gr[k][j]+=delta*x
                for k,a in enumerate(ACTIONS):
                    delta=(pw[k]-trace['write_responsibilities'][t][a])/math.log(2)
                    for j,x in enumerate(xw): gw[k][j]+=delta*x
                prefix+=(y,)
        for weights,grad in ((self.read,gr),(self.write,gw)):
            loss+=0.5*self.ridge*math.fsum(v*v for row in weights for v in row)
            if gradient:
                for k,row in enumerate(weights):
                    for j,v in enumerate(row): grad[k][j]+=self.ridge*v
        return {'loss_bits_plus_penalty':loss,'read_gradient':gr,'write_gradient':gw,'events':events}

    def fit(self,episodes,max_iterations=16):
        if max_iterations>16: raise RuntimeError('ITERATION_CAP')
        history=[]
        for iteration in range(max_iterations):
            current=self.loss_gradient(episodes)
            norm=math.fsum(v*v for key in ('read_gradient','write_gradient') for row in current[key] for v in row)
            history.append({'iteration':iteration,'loss':current['loss_bits_plus_penalty'],'gradient_l2':math.sqrt(norm)})
            if norm<1e-12: break
            saved=([row[:] for row in self.read],[row[:] for row in self.write])
            accepted=False
            for trial in range(8):
                step=0.25/(2**trial)
                self.read=[[v-step*g for v,g in zip(row,grow)] for row,grow in zip(saved[0],current['read_gradient'])]
                self.write=[[v-step*g for v,g in zip(row,grow)] for row,grow in zip(saved[1],current['write_gradient'])]
                new=self.loss_gradient(episodes,gradient=False)['loss_bits_plus_penalty']
                if math.isfinite(new) and new<=current['loss_bits_plus_penalty']-1e-4*step*norm:
                    accepted=True;break
            if not accepted:
                self.read,self.write=saved
                return {'status':'LINE_SEARCH_STOP','history':history}
        return {'status':'BOUNDED_OPTIMIZATION_FINISHED','history':history}
