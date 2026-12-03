"""Shared prior learning, causal traces, document shards, and evaluation."""
import sys,json,gzip,pickle,math,importlib.util,gc
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from programs import COPY,propose,Language,matrix,character_filter,score_programs
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
from belief import FrozenBelief

def is_han(code):return code>>58==0
def load(path):
    with gzip.open(path,'rb') as f:return pickle.load(f)
def save(path,value):
    with Path(path).open('xb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',compresslevel=3,mtime=0) as z:pickle.dump(value,z,protocol=5)
def original():
    path=ROOT/'_glim_field_credit_campaign_20261014/case.py'
    sys.path.insert(0,str(path.parent));spec=importlib.util.spec_from_file_location('original_prior_api',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def learn_prior(documents,book,seconds):
    old=original();ns=old.namespace(book,'JAMO');codec=old.DirectCodec(book,'JAMO')
    raw=[(d['pageid'],[*map(ord,d['text']),0x110000]) for d in documents]
    parent=old.count_documents(raw,ns);relations=old.route_counts(raw,codec,ns);prepared=[]
    for doc in raw:
        held=[doc];view=old.excluded_view(parent,old.count_documents(held,ns))
        r=old.subtract_routes(relations,old.route_counts(held,codec,ns));prepared.extend(old.records(held,view,r,codec,ns))
    compiled=old.compile_set(prepared,'JAMO','SPARSE',book,old.FieldPlan(book));del prepared;gc.collect()
    objective=old.objective(compiled,'SPARSE',old.FieldPlan(book))
    log=old.fit(objective,seconds,4)
    assert log['complete_gradient_available']
    return {'kind':'JAMO','stage':len(documents),'parent':parent,'relations':relations,'theta':objective.theta.copy()},log

def traces(saved,book,documents):
    model=FrozenBelief(book,'GLIM',saved,'EXACT_ACTIVE',0)
    encoded=[(d['pageid'],model.codec.encode(d['text'])) for d in documents]
    rows,probabilities,diagnostic=model.predict(encoded);result=[];offset=0;dummy=model.codec.encode('가')[0]
    for (identity,values),row in zip(encoded,rows):
        assert identity==row['id'] and len(values)==row['events']
        state=model.codec.initial();masses=[]
        for y in values:
            h=model.parent(state,dummy)[1];assert 0<h<1
            masses.append(h);state=model.codec.advance(state,y)
        result.append({'id':identity,'values':values,'p0':np.asarray(probabilities[offset:offset+len(values)]),'h':np.asarray(masses)})
        offset+=len(values)
    assert offset==len(probabilities)
    return result,diagnostic

def words(trace):
    result=[];word=[]
    for y in trace['values']:
        if is_han(y):word.append(y)
        elif word:result.append(tuple(word));word=[]
    assert not word
    return result

def examples(trace,catalogue):
    values=trace['values'];p0=trace['p0'];h=trace['h'];bank=[];position=0;groups=[];constant=0.
    while position<len(values):
        programs=propose(bank,catalogue) # Called before reading the current target segment.
        end=position
        while end<len(values) and is_han(values[end]):end+=1
        assert end<len(values)
        target=tuple(values[position:end]);logbase=float(np.log(p0[position:end+1]).sum())
        if programs:groups.append({'programs':programs,'target':target,'logbase':logbase,'logboundary':math.log(p0[end])-math.log1p(-h[end])})
        else:constant-=logbase/math.log(2)
        if target:bank.append(target);bank=bank[-16:]
        position=end+1
    return {'id':trace['id'],'events':len(values),'groups':groups,'constant_bits':constant,'frozen_bits':float(-np.log2(p0).sum())}

def filtered_groups(record,cache_only):
    if not cache_only:return record['groups'],record['constant_bits']
    result=[];constant=record['constant_bits']
    for group in record['groups']:
        programs=[p for p in group['programs'] if p['rule']==COPY]
        if programs:result.append({**group,'programs':programs})
        else:constant-=group['logbase']/math.log(2)
    return result,constant

def write_shard(path,data):
    x=data['X'];np.savez(path,x_data=x.data,x_indices=x.indices,x_indptr=x.indptr,x_shape=np.asarray(x.shape),
        **{key:value for key,value in data.items() if key!='X'})
def read_shard(path):
    with np.load(path,allow_pickle=False) as z:
        data={key:z[key] for key in z.files if not key.startswith('x_')}
        data['X']=csr_matrix((z['x_data'],z['x_indices'],z['x_indptr']),shape=tuple(z['x_shape']))
    return data

def evaluate_trace(trace,catalogue,language,model):
    values=trace['values'];p0=trace['p0'];h=trace['h'];position=0;bank=[];probabilities=[];diagnostic=defaultdict(int)
    while position<len(values):
        programs=propose(bank,catalogue,language.kind=='CACHE_FREE') if not model['null'] else []
        end=position
        while end<len(values) and is_han(values[end]):end+=1
        assert end<len(values);target=tuple(values[position:end]);observed=values[position:end+1]
        if programs:
            weights=score_programs(programs,language,model['theta'][:-1])
            ps=character_filter(programs,weights,p0[position:end+1],h[position:end+1],observed,is_han,model['lambda'])
            hits=sum(p['word']==target for p in programs);copyhit=any(p['word']==target and p['rule']==COPY for p in programs)
            diagnostic['segments_with_candidates']+=1;diagnostic['candidate_paths']+=len(programs)
            diagnostic['noncopy_only_hit_segments']+=int(hits>0 and not copyhit);diagnostic['hit_segments']+=int(hits>0)
            # Telescoping whole-word likelihood must match the character filter.
            logbase=float(np.log(p0[position:end+1]).sum())
            mass=sum(w for p,w in zip(programs,weights) if p['word']==target)
            lc=math.log(mass)+math.log(p0[end])-math.log1p(-h[end]) if mass>0 else -np.inf
            lm=float(np.logaddexp(math.log1p(-model['lambda'])+logbase,math.log(model['lambda'])+lc))
            assert abs(sum(math.log(p) for p in ps)-lm)<1e-8
        else:ps=p0[position:end+1]
        probabilities.extend(map(float,ps))
        if target:bank.append(target);bank=bank[-16:]
        position=end+1
    assert len(probabilities)==len(values)
    return probabilities,dict(diagnostic)
