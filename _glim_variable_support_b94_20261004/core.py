import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,ast,copy,json,hashlib,time,importlib.util
from pathlib import Path
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent;B91=ROOT/'_glim_variable_binding_b91_20261004';B77=ROOT/'_glim_binding_partition_b77_20261004'
spec=importlib.util.spec_from_file_location('b94_ancestor',B91/'core.py');old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for n,d in lock['code'].items():assert sha(H/n)==d,n
    assert all(t['num_threads']==1 for t in threadpool_info()),threadpool_info()
def capture_discovery(records):
    module=ast.parse((B91/'core.py').read_text(encoding='utf8'));original=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='discover')
    modified=copy.deepcopy(original);modified.name='captured_discover'
    observe=next(n for n in modified.body if isinstance(n,ast.FunctionDef) and n.name=='observe')
    observe.body.append(ast.parse("entry.setdefault('events',[]).append({'doc':r['doc'],'pos':r['pos'],'template':left,'donor':right,'target':r['w'],'copied':copied_value(sources,prog),'changes':actual_changes(left,r['w'],prog)})").body[0])
    modified.body[-1]=ast.parse('return programs,summary,book').body[0]
    restored=copy.deepcopy(modified);restored.name='discover';next(n for n in restored.body if isinstance(n,ast.FunctionDef) and n.name=='observe').body.pop();restored.body[-1]=copy.deepcopy(original.body[-1])
    assert ast.dump(restored,include_attributes=False)==ast.dump(original,include_attributes=False)
    environment=old.__dict__.copy();exec(compile(ast.fix_missing_locations(ast.Module(body=[modified],type_ignores=[])),str(H/'captured_discover.py'),'exec'),environment)
    return environment['captured_discover'](records)
def eligibility(entry):
    gates={'events2':entry['count']>=2,'templates2':len(entry['templates'])>=2,'donors2':len(entry['donors'])>=2,'docs2':len(entry['docs'])>=2,'copied2':len(entry['copied'])>=2,'same_changed_coordinate_values2':any(len(v)>=2 for v in entry['changes'].values())}
    return all(gates.values()),[k for k,v in gates.items() if not v]
def observed_variable_coordinates(prog,template,events):
    coords=defaultdict(set);baseline={}
    if prog[0]=='FIELD':
        position=old.pos(template,prog[3]);fields=[k for k in range(3) if prog[-1]&(1<<k)]
        for k in fields:
            key=f'{position}:{k}';baseline[key]=old.b.values(template[position])[k]
            coords[key].update(old.b.values(e['target'][position])[k] for e in events)
    else:
        start=len(template)-prog[3]
        for position in range(start,start+prog[4]):
            for k in range(3):
                key=f'{position}:{k}';baseline[key]=old.b.values(template[position])[k] if position<len(template) else None
                coords[key].update(old.b.values(e['target'][position])[k] for e in events)
    return {key:sorted(v) for key,v in coords.items() if len(v)>=2 and any(value!=baseline[key] for value in v)}
def serial_book(book):
    rows=[]
    for key,e in sorted(book.items()):
        ok,reasons=eligibility(e)
        rows.append({'descriptor':list(key),'count':e['count'],'templates':sorted(e['templates']),'donors':sorted(e['donors']),'docs':sorted(e['docs']),'copied':sorted(e['copied']),'changed_values':{k:sorted(v) for k,v in sorted(e['changes'].items())},'eligible':ok,'rejection_reasons':reasons,'events':e['events']})
    return rows
def describe(rows,programs):
    selected={tuple(p) for p in programs['TRUE']};groups=[];allsets={s:set() for s in ('RAW','ELIGIBLE','SELECTED')};alldocs={s:set() for s in allsets}
    for e in rows:
        prog=e['descriptor'];key=tuple(prog)
        for scope in ('RAW',*(['ELIGIBLE'] if e['eligible'] else []),*(['SELECTED'] if key in selected else [])):
            allsets[scope].update((r['doc'],r['pos']) for r in e['events']);alldocs[scope].update(r['doc'] for r in e['events'])
        bytemplate=defaultdict(list)
        for r in e['events']:bytemplate[r['template']].append(r)
        for template,events in sorted(bytemplate.items()):
            targets=sorted({r['target'] for r in events});donors=sorted({r['donor'] for r in events});copied=sorted({r['copied'] for r in events})
            if len(targets)<2 or len(donors)<2 or len(copied)<2:continue
            coords=observed_variable_coordinates(prog,template,events)
            if not coords:continue
            category='SELECTED' if key in selected else 'ELIGIBLE_SHORTLIST_OMITTED' if e['eligible'] else 'RAW_ONLY_SUPPORT_REJECTED'
            erased=prog[0]=='FIELD' and prog[-1]==7 and len(template)==1
            groups.append({'descriptor':prog,'template':template,'targets':targets,'donors':donors,'copied':copied,'absolute_output_variable_coordinates':coords,'category':category,'template_erased':erased,'formal_template_preserved':not erased,'rejection_reasons':e['rejection_reasons'],'unique_events':sorted({(r['doc'],r['pos']) for r in events}),'documents':sorted({r['doc'] for r in events}),'events':events})
    category_summary={}
    for category in ('RAW_ONLY_SUPPORT_REJECTED','ELIGIBLE_SHORTLIST_OMITTED','SELECTED'):
        g=[v for v in groups if v['category']==category];eventset={tuple(e) for v in g for e in v['unique_events']};docs={d for v in g for d in v['documents']}
        category_summary[category]={'groups':len(g),'programs':len({tuple(v['descriptor']) for v in g}),'templates':len({v['template'] for v in g}),'unique_events':len(eventset),'documents':len(docs),'template_erased_groups':sum(v['template_erased'] for v in g),'formal_template_preserved_groups':sum(v['formal_template_preserved'] for v in g)}
    status='TRAIN_VARIABLE_SUPPORT_FOUND' if groups else 'NO_OBSERVED_VARIABLE_SUPPORT_IN_SCOPE'
    return {'status':status,'raw_programs':len(rows),'eligible_programs':sum(e['eligible'] for e in rows),'selected_programs':len(selected),'all_positive_events_by_scope':{s:{'unique_events':len(allsets[s]),'documents':len(alldocs[s])} for s in allsets},'variable_group_categories':category_summary,'variable_groups':groups,'scope':'Observed noncopy TRAIN support in fixed B91 grammar only; no fit/EVAL/causal/quality/ownership claim.','stage2_checklist_percent':83,'goal_percent':0}
