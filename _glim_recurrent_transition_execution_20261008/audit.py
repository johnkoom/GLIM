"""Independent scalar program/count replay. No production imports or fits."""
import json,math,hashlib,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;start=time.perf_counter()
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert load(H/'AUTHORIZATION.json')['scope']=='ONE_RECURRENT_TRANSITION_DEVELOPMENT_RUN_270S_512MIB'
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256']
for n in ('PROPOSAL_FREEZE.json','MODEL_FREEZE.json'):
    for name,s in load(H/n)['files'].items():assert sha(H/name)==s
book=load(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
perm=load(ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
models=load(H/'MODELS.json');proposals=load(H/'PROPOSALS.json');decision=load(H/'CONFIRMATION.json')
phase={p:load(H/(p+'_ROWS.json')) for p in ('PROP','CONF','A','B')}
raw_count=0;worst=0.;suffix_checks=0;queries=0
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    original_doc=z['doc'];original_y=z['y']
for name,docs in phase.items():
    for document in docs:
        doc=document[0]['doc'];expected=list(map(int,original_y[original_doc==doc]))
        assert [r['y'] for r in document]==expected
        assert [r['position'] for r in document]==list(range(len(expected)))
        prefix='';history=[];recent=0
        for row in document:
            y=row['y'];han=44032<=y<=55203
            eligible=han and recent>=2 and not prefix and len(history)==2 and all(history)
            assert (row['c']>=0)==eligible
            if eligible:assert row['c']==(y-44032)//588
            assert 0<row['fixed_probability']<=1
            if y==1114112:prefix=''
            elif chr(y).isspace():history=(history+[prefix])[-2:];prefix=''
            else:prefix+=chr(y)
            if han:recent+=1
            raw_count+=1

def encode(y,kind):
    if not 44032<=y<=55203:
        width=58 if kind in ('TRUE','SHUFFLE') else 15
        return (1<<(width+1)) if y!=1114112 and chr(y).isspace() else 0
    z=y-44032
    if kind=='SHUFFLE':z=perm[z]
    if kind=='JAMO':return (1<<15)|(z//588<<10)|(z//28%21<<5)|(z%28)
    return (1<<58)|(book['cho_values'][z//588]<<37)|(book['jung_values'][z//28%21]<<23)|book['jong_values'][z%28]

def next_q(program,q,code):
    node=program['trees'][q]
    while 'to' not in node:
        # Scalar division/modulo, independent of the packed shift/AND reader.
        bit=(code//(2**node['bit']))%2
        node=node['one' if bit else 'zero']
    result=node['to'];assert 0<=result<len(program['trees']);return result

def read(row,hist):
    if row['c']<0 or sum(hist)==0:return row['fixed_probability']
    pc=(hist[row['c']]+64*row['prior_c'])/(sum(hist)+64)
    return .5*row['lexical_probability']+.5*row['han_mass']*pc*row['tail']

def replay(model,documents,excluded=False):
    states=[];count_by_doc=[]
    for document in documents:
        q=0;qs=[];hist=[[0]*19 for t in model['program']['trees']]
        for row in document:
            qs.append(q)
            if row['c']>=0:hist[q][row['c']]+=1
            q=next_q(model['program'],0 if model['one_step'] else q,encode(row['y'],model['kind']))
        states.append(qs);count_by_doc.append(hist)
    totals=[[sum(d[q][c] for d in count_by_doc) for c in range(19)] for q in range(len(model['program']['trees']))]
    probabilities=[];doc_bits=[]
    for d,(document,qs) in enumerate(zip(documents,states)):
        out=[]
        for row,q in zip(document,qs):
            hist=[x-y for x,y in zip(totals[q],count_by_doc[d][q])] if excluded else model['counts'][q]
            value=read(row,hist);assert 0<value<=1;out.append(value)
        probabilities.extend(out);doc_bits.append(sum(-math.log2(x) for x in out))
    return probabilities,doc_bits,states,totals,count_by_doc

def description(program,width):
    def numbers(tree):
        if 'to' in tree:return 0,1
        a,b=numbers(tree['zero']),numbers(tree['one']);return a[0]+b[0]+1,a[1]+b[1]
    sums=[numbers(t) for t in program['trees']];n=len(sums)
    return sum(x[0] for x in sums)*(math.ceil(math.log2(width))+1)+sum(x[1] for x in sums)*(1+math.ceil(math.log2(n)))

conf_archive=load(H/'CONF_PREDICTIONS.json')
root_doc=[sum(-math.log2(r['fixed_probability']) for r in ys) for ys in phase['CONF']]
for name,p in proposals.items():
    model={**p,'kind':name.split('_')[0]}
    pp,pdb,ps,totals,doc_counts=replay(model,phase['PROP'],True)
    assert totals==p['counts']
    assert abs(sum(pdb)-p['credit_loss'])<1e-7
    cp,cdb,cs,_,_=replay(model,phase['CONF'])
    assert cs==conf_archive[name]['states_before_observation']
    assert max(abs(a-b) for a,b in zip(cdb,conf_archive[name]['doc_bits']))<1e-7
    gains=[a-b for a,b in zip(root_doc,cdb)]
    extra=max(0,description(p['program'],p['width'])-description({'trees':[{'to':0}]},p['width']))
    penalty=extra+math.log2(p['proposal_evaluations']+1)
    adopted=bool(p['program']['accepted_edits'] and sum(gains)/10026>=.002 and sum(gains)>penalty and sum(x>0 for x in gains)>=4)
    assert adopted==decision[name]['accepted'] and abs(sum(gains)-decision[name]['gain_bits'])<1e-7

all_counts=load(H/'A_STATE_COUNTS.json');saved_states=load(H/'B_STATES.json')
word_totals=load(H/'INHERITED_COUNTS.json')['word']
assert len(word_totals)==19
root_identity_error=max(abs(math.log2(read(row,word_totals)/row['fixed_probability'])) for ys in phase['B'] for row in ys)
assert root_identity_error<1e-12,'CONST_ROOT_IDENTITY_B'
with np.load(H/'PREDICTIONS.npz') as z:pred=z['probability'];meta=z['rows']
docbits=[];allbits=[];arms=load(H/'RESULT.json')['arms']
for column,name in enumerate(arms):
    model=models[name]
    _,_,_,counts,bydoc=replay(model,phase['A'])
    assert counts==model['counts'] and bydoc==all_counts[name]
    if model['one_step']:assert all(tree=={'to':0} for tree in model['program']['trees'][1:])
    values,bits,states,_,_=replay(model,phase['B'])
    assert states==saved_states[name]
    assert len(values)==24040
    worst=max(worst,max(abs(math.log2(a/b)) for a,b in zip(values,pred[:,column])));assert worst<1e-12
    docbits.append(bits);allbits.append(sum(bits));queries+=len(values)
    # Cached suffix swap does not change any prefix code, parent or q state.
    sample=phase['B'][0];limit=min(16,len(sample)-1)
    changed=sample[:limit]+phase['B'][1][:4]
    prefix_values,_,prefix_states,_,_=replay(model,[changed])
    assert prefix_states[0][:limit]==states[0][:limit]
    assert max(abs(a-b) for a,b in zip(prefix_values[:limit],values[:limit]))==0
    suffix_checks+=limit
for item in load(H/'DENSE_CHECKS.json'):
    assert len(item['rows'])==11172
    for column,name in enumerate(arms):
        docindex=load(H/'RESULT.json')['doc_ids'].index(item['doc'])
        q=saved_states[name][docindex][item['position']]
        probs=[read(row,models[name]['counts'][q]) for row in item['rows']]
        assert abs(sum(probs)-item['Han_mass'])<1e-9
        assert max(abs(math.log2(a/b)) for a,b in zip(probs,item['probability'][column]))<1e-12
        assert all(0<p<=1 for p in probs);queries+=len(probs)
result=load(H/'RESULT.json');docbits=np.asarray(docbits).T
assert np.max(np.abs(docbits-np.asarray(result['doc_bits'])))<1e-7
assert max(abs(a-b) for a,b in zip(allbits,result['bits']))<1e-7
with np.load(ROOT/'_glim_joint_role_stage_b135_20261007'/'PREDICTIONS.npz') as z:
    assert np.array_equal(meta,z['rows']);old=-np.log2(z['probability'])
old_doc=np.asarray([old[meta[:,0]==d].sum(0) for d in result['doc_ids']]);oldbits=old.sum(0)
assert np.max(np.abs(old_doc-np.asarray(result['old_reference_doc_bits'])))<1e-7
draw=np.random.default_rng(202610084).integers(0,13,(2000,13))
refs=np.column_stack([old_doc,docbits[:,1]])
ci=np.quantile(refs[draw].sum(1).min(1)-docbits[draw,0].sum(1),[.025,.975]).tolist()
gain=(min(float(oldbits.min()),allbits[1])-allbits[0])/24040
quality=bool(models[arms[0]]['accepted'] and gain>=.002 and ci[0]>0)
sg=[(allbits[i]-allbits[0])/24040 for i in (2,4)]
sci=np.quantile(np.column_stack([docbits[:,2],docbits[:,4]])[draw].sum(1).min(1)-docbits[draw,0].sum(1),[.025,.975]).tolist()
structure=bool(quality and min(sg)>=.002 and sci[0]>0)
assert quality==result['quality_gate'] and structure==result['structure_gate']
assert max(abs(a-b) for a,b in zip(ci,result['strongest_doc_ci']))<1e-7
for n in ('PROPOSAL_FREEZE.json','MODEL_FREEZE.json'):
    for name,s in load(H/n)['files'].items():assert sha(H/name)==s
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256']
out={'verdict':'PASS_INDEPENDENT_TRANSITION_AND_OUTPUT_REPLAY','maximum_log2_error':worst,
 'new_stage_probability_queries':queries,'raw_rows_checked':raw_count,'suffix_prefix_checks':suffix_checks,
 'suffix_scope':'Cached parent rows only; new transducer prefix causality, not independent parent recomputation',
 'root_constant_identity_log2_error':root_identity_error,
 'fits_repeated':0,'natural_parent_independently_refit':False,'inherited_prior_scope':'Reused frozen audited parent; scalar new stage and dense Han mass verified',
 'all_scope_natural_quality_proved':False,'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
