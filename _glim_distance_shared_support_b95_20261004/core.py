import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import sys,json,hashlib,importlib.util
from pathlib import Path
from collections import defaultdict
H=Path(__file__).resolve().parent; ROOT=H.parent
B94=ROOT/'_glim_variable_support_b94_20261004'
B77=ROOT/'_glim_binding_partition_b77_20261004'
spec=importlib.util.spec_from_file_location('b95_ancestor',B94/'core.py')
ancestor=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ancestor;spec.loader.exec_module(ancestor)
old=ancestor.old
def load(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,value): (H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for entry in lock['inputs']: assert sha(entry['path'])==entry['sha256'],entry['path']
    for name,digest in lock['code'].items(): assert sha(H/name)==digest,name
    for entry in load(B94/'CLOSURE.json')['artifacts']: assert sha(entry['path'])==entry['sha256'],entry['path']
    from threadpoolctl import threadpool_info
    assert all(t['num_threads']==1 for t in threadpool_info())
def operator(prog): return tuple([prog[0],*prog[3:]])
def placeholder(op): return [op[0],0,1,*op[1:]]
def pool(rows):
    groups=defaultdict(list);targets={}
    for row in rows:
        prog=row['descriptor'];op=operator(prog)
        for event in row['events']:
            identity=(event['doc'],event['pos'])
            if identity in targets: assert targets[identity]==event['target'],'one event has inconsistent target'
            targets[identity]=event['target']
            groups[(op,event['template'])].append({'descriptor':prog,**event})
    result=[]
    for (op,template),events in sorted(groups.items()):
        events=sorted(events,key=lambda e:(e['doc'],e['pos'],e['descriptor'],e['donor'],e['target']))
        uniques=sorted({(e['doc'],e['pos']) for e in events})
        docs=sorted({e['doc'] for e in events});donors=sorted({e['donor'] for e in events})
        outputs=sorted({e['target'] for e in events});copied=sorted({e['copied'] for e in events})
        coords=ancestor.observed_variable_coordinates(placeholder(op),template,events)
        variable=len(uniques)>=2 and len(donors)>=2 and len(outputs)>=2 and len(copied)>=2 and bool(coords)
        erased=op[0]=='FIELD' and op[-1]==7 and len(template)==1
        result.append(dict(operator=list(op),template=template,witnesses=events,unique_events=[list(x) for x in uniques],documents=docs,
                           donors=donors,targets=outputs,copied=copied,variable_coordinates=coords,variable_support=variable,
                           multiple_documents=len(docs)>=2,template_erased=erased,formal_template_preserved=not erased,
                           distance_patterns=[list(x) for x in sorted({tuple(e['descriptor'][1:3]) for e in events})]))
    return result
def summarize(groups):
    positive=[g for g in groups if g['variable_support']]
    sets=lambda gs:{(e['doc'],e['pos']) for g in gs for e in g['witnesses']}
    return dict(status='DISTANCE_FRAGMENTATION_OBSERVED_IN_SCOPE' if positive else 'NO_VARIABLE_SUPPORT_AFTER_DISTANCE_POOLING_IN_SCOPE',
                pooled_groups=len(groups),all_witnesses=sum(len(g['witnesses']) for g in groups),all_unique_events=len(sets(groups)),
                variable_groups=len(positive),variable_operators=len({tuple(g['operator']) for g in positive}),
                variable_templates=len({g['template'] for g in positive}),variable_unique_events=len(sets(positive)),
                variable_documents=len({d for g in positive for d in g['documents']}),
                multi_document_variable_groups=sum(g['multiple_documents'] for g in positive),
                single_document_variable_groups=sum(not g['multiple_documents'] for g in positive),
                template_erased_variable_groups=sum(g['template_erased'] for g in positive),
                formal_template_preserved_variable_groups=sum(g['formal_template_preserved'] for g in positive),
                multi_document_formal_template_preserved_groups=sum(g['formal_template_preserved'] and g['multiple_documents'] for g in positive),
                EVAL_content_read=False,fit_count=0,stage2_checklist_percent=83,goal_percent=0,
                scope='TRAIN positive oracle support only; distance pooling, no target-blind choice, quality or ownership claim')
