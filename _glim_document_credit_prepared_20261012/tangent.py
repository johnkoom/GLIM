"""Prepared full-sequence directional Credit, no fitting or runs on import.

Carries signed state sensitivities forward; never truncates the document.
Parent is frozen and independent of the differentiated parameter.
"""
import math

EMPTY=(None,None)

def destination(state,action,y,is_han):
    if action==3: return state[::-1]
    if action==0 or not is_han: return state
    return (y,state[1]) if action==1 else (state[0],y)

def probabilities(values,derivatives,arity):
    if len(values)!=arity or len(derivatives)!=arity:
        raise ValueError('CONTROLLER_ARITY')
    if any(not math.isfinite(v) for v in (*values,*derivatives)) or min(values)<0:
        raise ValueError('CONTROLLER_FINITE_SUPPORT')
    if abs(math.fsum(values)-1)>1e-12 or abs(math.fsum(derivatives))>1e-10:
        raise ValueError('CONTROLLER_TANGENT_NORMALIZATION')

def forward_tangent(observations,han_atoms,parent_at,read_at,write_at,
                    state_cap=4096,event_cap=1024):
    """Return full NLL and its derivative in one supplied parameter direction.

    parent_at(t,prefix) -> (point_probability, full_Han_mass).
    read_at(t,prefix) -> (three weights, three directional derivatives).
    write_at(t,prefix,y) -> (four weights, four directional derivatives).
    Parent callback is frozen and evaluated for observations[t]. Controllers
    read only the declared prefix/current; they must not inspect later targets.
    """
    belief={EMPTY:1.0};sensitivity={EMPTY:0.0}
    prefix=();loss=derivative=0.0;peak=1;events=0
    for t,y in enumerate(observations):
        if t>=event_cap: raise RuntimeError('EVENT_CAP_NO_TRUNCATION')
        p,m=parent_at(t,prefix)
        if not all(math.isfinite(v) for v in (p,m)) or not 0<p<=1 or not 0<=m<=1:
            raise ValueError('PARENT_PROBABILITY')
        is_han=y in han_atoms
        if is_han and not p<=m: raise ValueError('HAN_MASS')
        read,dread=read_at(t,prefix);write,dwrite=write_at(t,prefix,y)
        probabilities(read,dread,3);probabilities(write,dwrite,4)
        if read[0]<=0: raise ValueError('PARENT_ROUTE_SUPPORT')
        emission={};demission={}
        for state in belief:
            routes=([p]+[p if v is None else m*float(v==y) for v in state]
                    if is_han else [p,p,p])
            emission[state]=math.fsum(w*r for w,r in zip(read,routes))
            demission[state]=math.fsum(dw*r for dw,r in zip(dread,routes))
        q=math.fsum(belief[s]*emission[s] for s in belief)
        dq=math.fsum(sensitivity[s]*emission[s]+belief[s]*demission[s] for s in belief)
        if q<=0 or not math.isfinite(q) or not math.isfinite(dq):
            raise ValueError('FORWARD_NORMALIZER')
        next_belief={};next_sensitivity={}
        for s,prior in belief.items():
            posterior=prior*emission[s]/q
            dposterior=(sensitivity[s]*emission[s]+prior*demission[s])/q-posterior*dq/q
            for a,(w,dw) in enumerate(zip(write,dwrite)):
                if w==0 and dw==0: continue
                target=destination(s,a,y,is_han)
                next_belief[target]=next_belief.get(target,0.0)+posterior*w
                next_sensitivity[target]=next_sensitivity.get(target,0.0)+dposterior*w+posterior*dw
        if len(next_belief)>state_cap: raise RuntimeError('STATE_CAP_NO_PRUNING')
        if abs(math.fsum(next_belief.values())-1)>1e-10:
            raise ValueError('BELIEF_MASS')
        if abs(math.fsum(next_sensitivity.values()))>1e-8:
            raise ValueError('SENSITIVITY_MASS')
        belief,sensitivity=next_belief,next_sensitivity
        loss-=math.log(q)/math.log(2);derivative-=dq/q/math.log(2)
        peak=max(peak,len(belief));events+=1;prefix+=(y,)
    return {'nll_bits':loss,'directional_derivative_bits':derivative,
            'final_belief':belief,'final_sensitivity':sensitivity,
            'events':events,'peak_states':peak,'truncated':False}
