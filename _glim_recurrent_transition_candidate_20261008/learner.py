"""Prepared finite-state transition learner. No import-time execution or file I/O.

Rows contain an already observed input code, a frozen full-output base probability,
and optional eligible C-output parts. Scoring always precedes the input transition.
This module has not been fit, evaluated, or numerically tested.
"""
from copy import deepcopy
import math

MAX_STATES=4
MAX_GUARDS=6
MAX_EDITS=6
SITE_BITS=8
SUPPORT=64
MAX_PROPOSALS=384
TAU=64.0

def initial():
    return {'trees':[{'to':0}], 'accepted_edits':[]}

def leaves(tree,path=()):
    if 'to' in tree:
        yield path,tree['to']
    else:
        yield from leaves(tree['zero'],path+(0,))
        yield from leaves(tree['one'],path+(1,))

def guards(tree):
    return 0 if 'to' in tree else 1+guards(tree['zero'])+guards(tree['one'])

def valid(program,width):
    n=len(program['trees'])
    assert 1<=n<=MAX_STATES
    assert sum(guards(t) for t in program['trees'])<=MAX_GUARDS
    def check(tree):
        if 'to' in tree:
            assert set(tree)=={'to'} and 0<=tree['to']<n
        else:
            assert set(tree)=={'bit','zero','one'} and 0<=tree['bit']<width
            check(tree['zero']);check(tree['one'])
    for tree in program['trees']:check(tree)

def route(program,state,observed_code):
    tree=program['trees'][state];path=()
    while 'to' not in tree:
        branch=(observed_code>>tree['bit'])&1
        tree=tree['one' if branch else 'zero'];path+=branch,
    return tree['to'],path

def replace(tree,path,replacement):
    if not path:return deepcopy(replacement)
    out=deepcopy(tree);key='one' if path[0] else 'zero'
    out[key]=replace(out[key],path[1:],replacement)
    return out

def reconnect(tree,old,new):
    if 'to' in tree:return {'to':new if tree['to']==old else tree['to']}
    return {'bit':tree['bit'],'zero':reconnect(tree['zero'],old,new),'one':reconnect(tree['one'],old,new)}

def rollout(program,documents,one_step=False):
    result=[]
    for document in documents:
        state=0;rows=[]
        for row in document:
            # Store prediction-time state before consuming this observed glyph.
            current=state
            next_state,path=route(program,0 if one_step else current,row['observed_code'])
            rows.append((current,path,next_state))
            state=next_state
        result.append(rows)
    return result

def emission_counts(program,documents,visits):
    n=len(program['trees']);by_doc=[[[0]*19 for _ in range(n)] for _ in documents]
    for d,(document,walk) in enumerate(zip(documents,visits)):
        for row,(q,path,after) in zip(document,walk):
            c=row.get('c',-1)
            if c>=0:
                assert c<19
                by_doc[d][q][c]+=1
    total=[[sum(by_doc[d][q][c] for d in range(len(documents))) for c in range(19)] for q in range(n)]
    return total,by_doc

def probability(row,hist):
    c=row.get('c',-1)
    if c<0:return row['fixed_probability']
    n=sum(hist)
    if not n:return row['fixed_probability']
    pc=(hist[c]+TAU*row['prior_c'])/(n+TAU)
    value=(row['lexical_probability']+row['han_mass']*pc*row['tail'])/2
    assert 0<value<=1
    return value

def credit(program,documents,one_step=False):
    visits=rollout(program,documents,one_step)
    total,by_doc=emission_counts(program,documents,visits)
    loss=0.0;eligible=0
    for d,(document,walk) in enumerate(zip(documents,visits)):
        omitted=[[a-b for a,b in zip(total[q],by_doc[d][q])] for q in range(len(total))]
        for row,(q,path,after) in zip(document,walk):
            loss-=math.log2(probability(row,omitted[q]))
            eligible+=row.get('c',-1)>=0
    return loss,visits,total,by_doc,eligible

def sites(program,documents,visits,width,one_step=False):
    support={}
    for document,walk in zip(documents,visits):
        for row,(q,path,after) in zip(document,walk):
            support.setdefault((0 if one_step else q,path),[]).append(row['observed_code'])
    ranked=[]
    for (q,path),codes in support.items():
        partitions=set()
        for bit in range(width):
            ones=tuple(i for i,code in enumerate(codes) if (code>>bit)&1)
            zeros=tuple(i for i,code in enumerate(codes) if not ((code>>bit)&1))
            balance=min(len(ones),len(zeros))
            if balance<SUPPORT:continue
            partition=min(ones,zeros)
            if partition in partitions:continue
            partitions.add(partition)
            ranked.append((-balance,q,path,bit))
    return sorted(ranked)[:SITE_BITS]

def description(program,width):
    n=len(program['trees']);k=sum(guards(t) for t in program['trees'])
    return k*(math.ceil(math.log2(width))+1)+sum(1+math.ceil(math.log2(n)) for t in program['trees'] for _ in leaves(t))

def proposals(program,documents,visits,width,one_step=False):
    n=len(program['trees'])
    for negative_balance,q,path,bit in sites(program,documents,visits,width,one_step):
        node=program['trees'][q]
        for branch in path:node=node['one' if branch else 'zero']
        old=node['to']
        for branch in (0,1):
            options=[('existing',dest) for dest in range(n) if dest!=old]
            if n<MAX_STATES:
                options += [('clone_local',n)]
                if not one_step:options += [('clone_recurrent',n)]
            for mode,dest in options:
                candidate=deepcopy(program)
                if mode.startswith('clone'):
                    # ONE_STEP never executes outgoing trees of emission states.
                    # Do not charge it for unreachable cloned guards.
                    cloned={'to':0} if one_step else deepcopy(program['trees'][old])
                    if mode=='clone_recurrent':cloned=reconnect(cloned,old,n)
                    candidate['trees'].append(cloned)
                split={'bit':bit,'zero':{'to':old},'one':{'to':old}}
                split['one' if branch else 'zero']={'to':dest}
                candidate['trees'][q]=replace(candidate['trees'][q],path,split)
                if sum(guards(t) for t in candidate['trees'])>MAX_GUARDS:continue
                edit={'from':q,'path':list(path),'bit':bit,'branch':branch,'old':old,'new':dest,'mode':mode}
                candidate['accepted_edits'].append(edit)
                valid(candidate,width)
                yield candidate,edit

def fit(documents,width,one_step=False):
    """Discrete program search using document-excluded emission counts.

    The program is selected using these same documents. Credit is exposed
    development selection, not independent out-of-fold model performance.
    """
    assert len(documents)>=3 and sum(map(len,documents))<=25000
    program=initial();current,visits,total,by_doc,eligible=credit(program,documents,one_step)
    evaluations=0;trace=[]
    for round_number in range(MAX_EDITS):
        batch=list(proposals(program,documents,visits,width,one_step))
        # Maximum 8 sites x 2 branches x (3 existing destinations +2 clones).
        assert len(batch)<=80
        if not batch:break
        best=None
        for candidate,edit in batch:
            evaluations+=1
            assert evaluations<=MAX_PROPOSALS,'SEARCH_CAP'
            proposed,walk,hist,doc_hist,elig=credit(candidate,documents,one_step)
            assert elig==eligible
            penalty=max(0,description(candidate,width)-description(program,width))+math.log2(len(batch)+1)
            gain=current-proposed
            trace.append({'round':round_number,'edit':edit,'loss':proposed,'gain':gain,'penalty':penalty})
            if gain>penalty and (best is None or proposed+penalty<best[0]):
                best=(proposed+penalty,proposed,candidate,walk,hist,doc_hist)
        if best is None:break
        _,current,program,visits,total,by_doc=best
    valid(program,width)
    return {'program':program,'counts':total,'search_trace':trace,'proposal_evaluations':evaluations,
      'credit_loss':current,'eligible_symbols':eligible,'width':width,'one_step':one_step,
      'credit_scope':'Program selected on the same development documents; not independent OOF',
      'tested':False,'whole_goal_achieved':False}

def frozen_loss(model,documents):
    """Score-before-transition deployment. Caller must freeze before test access."""
    loss=0.0;by_doc=[];q_visits=[]
    for document in documents:
        q=0;subtotal=0.0;sequence=[]
        for row in document:
            value=probability(row,model['counts'][q]);subtotal-=math.log2(value);sequence.append(q)
            q,_=route(model['program'],0 if model['one_step'] else q,row['observed_code'])
        loss+=subtotal;by_doc.append(subtotal);q_visits.append(sequence)
    return {'bits':loss,'doc_bits':by_doc,'states_before_observation':q_visits}
