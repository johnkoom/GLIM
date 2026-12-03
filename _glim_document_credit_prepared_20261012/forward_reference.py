"""Prepared reference only; no model fit or experiment runs on import.

Finite parent fixture API. Han atoms are canonical packed codewords supplied
by a codec. Other atoms may use tagged scalar tuples. No role/target labels.
"""
import math

ACTIONS = ('KEEP', 'LOAD1', 'LOAD2', 'SWAP')
EMPTY = (None, None)

def validate_distribution(values):
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('INVALID_PROBABILITY')
    if abs(math.fsum(values) - 1) > 1e-12:
        raise ValueError('UNNORMALIZED_DISTRIBUTION')

def destination(state, action, observed, han_atoms):
    if action not in ACTIONS: raise ValueError('UNKNOWN_ACTION')
    if action == 'KEEP': return state
    if action == 'SWAP': return state[1], state[0]
    if observed not in han_atoms: return state
    if action == 'LOAD1': return observed, state[1]
    if action == 'LOAD2': return state[0], observed
    raise ValueError('UNKNOWN_ACTION')

def emission(state, observed, parent, han_atoms, read):
    if observed not in han_atoms:
        return parent.get(observed, 0.0)
    mass = math.fsum(parent.get(y, 0.0) for y in han_atoms)
    if mass <= 0: raise ValueError('ZERO_HAN_MASS')
    base = parent.get(observed, 0.0) / mass
    routes = [base] + [base if value is None else float(value == observed) for value in state]
    return mass * math.fsum(weight*p for weight,p in zip(read,routes))

def route_probabilities(state, observed, parent, han_atoms):
    if observed not in han_atoms:
        return [parent.get(observed,0.0)]*3
    mass=math.fsum(parent.get(y,0.0) for y in han_atoms)
    if mass<=0: raise ValueError('ZERO_HAN_MASS')
    base=parent.get(observed,0.0)
    return [base]+[base if value is None else mass*float(value==observed) for value in state]

def forward_backward(observations, han_atoms, parent_at, read_at, write_at, state_cap=128, length_cap=8):
    """Return exact finite-fixture likelihood and per-time Write responsibility.

    parent_at(t,prefix), read_at(t,prefix) are past-only frozen callbacks.
    write_at(t,prefix,observed) sees the observation after prediction.
    Document reset is the caller's episode boundary. No natural adapter here.
    """
    if len(observations)>length_cap: raise RuntimeError('LENGTH_CAP')
    belief = {EMPTY: 1.0}
    prefix = ()
    frames = []
    log_likelihood = 0.0
    for t, y in enumerate(observations):
        parent = parent_at(t,prefix)
        read = tuple(read_at(t,prefix))
        write = tuple(write_at(t,prefix,y))
        if len(read)!=3 or len(write)!=4: raise ValueError('ARITY')
        validate_distribution(parent.values());validate_distribution(read);validate_distribution(write)
        if read[0]<=0: raise ValueError('MISSING_POSITIVE_PARENT_ROUTE')
        likelihood = {s: emission(s,y,parent,han_atoms,read) for s in belief}
        normalizer = math.fsum(belief[s]*likelihood[s] for s in belief)
        if normalizer<=0: raise ValueError('ZERO_OBSERVED_LIKELIHOOD')
        next_belief = {}
        edges = []
        for s, prior in belief.items():
            for a, pa in zip(ACTIONS,write):
                if not pa: continue
                nxt = destination(s,a,y,han_atoms)
                coefficient = likelihood[s]*pa/normalizer
                next_belief[nxt] = next_belief.get(nxt,0.0)+prior*coefficient
                edges.append((s,a,nxt,coefficient))
        if len(next_belief)>state_cap: raise RuntimeError('STATE_CAP')
        validate_distribution(next_belief.values())
        routes={s:route_probabilities(s,y,parent,han_atoms) for s in belief}
        frames.append((belief,edges,normalizer,read,routes,likelihood))
        belief = next_belief
        log_likelihood += math.log(normalizer)
        prefix += (y,)
    backward = {s:1.0 for s in belief}
    responsibilities = [None]*len(frames)
    read_responsibilities = [None]*len(frames)
    for t in reversed(range(len(frames))):
        prior, edges, _, read, routes, likelihood = frames[t]
        previous = {s:0.0 for s in prior}
        counts = {a:0.0 for a in ACTIONS}
        for s,a,nxt,coefficient in edges:
            factor = coefficient*backward.get(nxt,0.0)
            previous[s] += factor
            counts[a] += prior[s]*factor
        validate_distribution(counts.values())
        read_counts=[0.0]*3
        for s in prior:
            posterior=prior[s]*previous[s]
            if posterior and likelihood[s]>0:
                for k in range(3):
                    read_counts[k]+=posterior*read[k]*routes[s][k]/likelihood[s]
        validate_distribution(read_counts)
        responsibilities[t] = counts
        read_responsibilities[t]=read_counts
        backward = previous
    return {'log_likelihood':log_likelihood,'final_belief':belief,
            'write_responsibilities':responsibilities,'read_responsibilities':read_responsibilities,
            'frames':frames}
