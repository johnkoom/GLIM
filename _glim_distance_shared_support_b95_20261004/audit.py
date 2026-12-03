import core as c
from itertools import groupby
c.verify()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
rows=c.load(c.B94/'INDEPENDENT_RAW_BOOK.json')
flat=[((tuple([r['descriptor'][0],*r['descriptor'][3:]]),e['template']),{'descriptor':r['descriptor'],**e}) for r in rows for e in r['events']]
def vals(char):
    n=ord(char)-0xac00;return [n//588,(n//28)%21,n%28]
def coords(op,template,events):
    if op[0]=='FIELD':
        i=0 if op[1]=='FIRST' else len(template)-1
        indices=[(i,k) for k in range(3) if op[-1]&(1<<k)]
    else: indices=[(i,k) for i in range(len(template)-op[1],len(template)-op[1]+op[2]) for k in range(3)]
    out={}
    for i,k in indices:
        values=sorted({vals(e['target'][i])[k] for e in events})
        base=vals(template[i])[k] if i<len(template) else None
        if len(values)>1 and any(v!=base for v in values):out[f'{i}:{k}']=values
    return out
independent=[]
for (op,template),items in groupby(sorted(flat,key=lambda item:item[0]),key=lambda item:item[0]):
    events=sorted([item[1] for item in items],key=lambda e:(e['doc'],e['pos'],e['descriptor'],e['donor'],e['target']))
    unique=sorted({(e['doc'],e['pos']) for e in events});docs=sorted({e['doc'] for e in events})
    donors=sorted({e['donor'] for e in events});targets=sorted({e['target'] for e in events});copied=sorted({e['copied'] for e in events})
    variable_coords=coords(op,template,events);erased=op[0]=='FIELD' and op[-1]==7 and len(template)==1
    independent.append(dict(operator=list(op),template=template,witnesses=events,unique_events=[list(x) for x in unique],documents=docs,
                            donors=donors,targets=targets,copied=copied,variable_coordinates=variable_coords,
                            variable_support=min(len(unique),len(donors),len(targets),len(copied))>=2 and bool(variable_coords),
                            multiple_documents=len(docs)>=2,template_erased=erased,formal_template_preserved=not erased,
                            distance_patterns=[list(x) for x in sorted({tuple(e['descriptor'][1:3]) for e in events})]))
assert independent==c.load(c.H/'POOLED_BOOK.json')
expected=c.summarize(independent);expected['fixed_distance_variable_groups']=0
assert expected==c.load(c.H/'RESULT.json')
# Actual history, native output and independent string output for all witnesses.
records=c.load(c.B77/'TRAIN_RECORDS.json');indexed={(r['doc'],r['pos']):r for r in records};checked=0
for _,event in flat:
    r=indexed[(event['doc'],event['pos'])];prog=event['descriptor'];source=r['sources'];left=source[prog[1]];right=source[prog[2]]
    assert left==event['template'] and right==event['donor'] and r['w']==event['target']
    if prog[0]=='SPLICE':
        remove,take=prog[3:];text=(left[:-remove] if remove else left)+right[-take:];copy=right[-take:]
    else:
        ap,bp,mask=prog[3:];i=0 if ap=='FIRST' else len(left)-1;j=0 if bp=='FIRST' else len(right)-1
        v,u=vals(left[i]),vals(right[j]);components=[u[k] if mask&(1<<k) else v[k] for k in range(3)]
        text=left[:i]+chr(0xac00+588*components[0]+28*components[1]+components[2])+left[i+1:]
        copy=c.json.dumps([u[k] for k in range(3) if mask&(1<<k)],separators=(',',':'))
    assert copy==event['copied'] and c.old.execute(source,prog)==text==event['target'];checked+=1
# Synthetic witnesses below exercise aggregation; they are not TRAIN evidence.
def row(prog,doc,pos,donor,target,template='각'):
    copied=c.json.dumps([vals(target[0])[k] for k in range(3) if prog[-1]&(1<<k)],separators=(',',':'))
    return dict(descriptor=prog,events=[dict(doc=doc,pos=pos,template=template,donor=donor,target=target,copied=copied,changes={})])
a=row(['FIELD',0,1,'FIRST','FIRST',2],0,0,'가','각')
b=row(['FIELD',2,3,'FIRST','FIRST',2],1,0,'거','걱')
g=c.pool([a,b]);assert len(g)==1 and g[0]['variable_support'] and g[0]['multiple_documents'] and not g[0]['template_erased']
assert coords(tuple(g[0]['operator']),g[0]['template'],g[0]['witnesses'])==g[0]['variable_coordinates']
dup=c.json.loads(c.json.dumps(a));dup['descriptor'][1:3]=[2,3]
gdup=c.pool([a,dup]);assert len(gdup[0]['unique_events'])==1 and not gdup[0]['variable_support']
different=c.json.loads(c.json.dumps(b));different['descriptor'][-1]=6
assert len(c.pool([a,different]))==2
different['descriptor']=['FIELD',2,3,'LAST','FIRST',2];assert len(c.pool([a,different]))==2
same_doc=c.json.loads(c.json.dumps(b));same_doc['events'][0].update(doc=0,pos=1)
gdoc=c.pool([a,same_doc])[0];assert gdoc['variable_support'] and not gdoc['multiple_documents']
erased=c.pool([row(['FIELD',0,1,'FIRST','FIRST',7],0,0,'가','각'),row(['FIELD',2,3,'FIRST','FIRST',7],1,0,'거','걱')])[0]
assert erased['variable_support'] and erased['template_erased']
splice=[dict(descriptor=['SPLICE',0,1,0,1],events=[dict(doc=0,pos=0,template='가',donor='각',target='가각',copied='각',changes={})]),
        dict(descriptor=['SPLICE',2,3,0,1],events=[dict(doc=1,pos=0,template='가',donor='걱',target='가걱',copied='걱',changes={})])]
sg=c.pool(splice)[0];assert sg['variable_support'] and coords(tuple(sg['operator']),'가',sg['witnesses'])==sg['variable_coordinates']
splice[1]['descriptor'][-1]=2;splice[1]['events'][0].update(target='가가걱',copied='가걱')
assert len(c.pool(splice))==2
inconsistent=c.json.loads(c.json.dumps(b));inconsistent['events'][0].update(doc=0,pos=0)
try:c.pool([a,inconsistent])
except AssertionError:pass
else:raise AssertionError('inconsistent target at one event must be rejected')
c.save('AUDIT.json',dict(status='PASS',independent_book_equal=True,all_pooled_groups_checked=len(independent),
                         all_native_unicode_history_witnesses_checked=checked,controls=['distance_pooling','unique_event_dedup','mask_separation','position_separation','single_doc_label','template_erasure','baseline_values','splice_absolute_coordinates','splice_length_separation','inconsistent_event_rejection'],
                         EVAL_content_read=False,scope='observational support and execution only; no prediction quality audit'))
print('PASS',checked,'actual witnesses;',len(independent),'pooled groups')
