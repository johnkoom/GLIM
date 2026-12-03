from pathlib import Path
import sys,json,hashlib,argparse
H=Path(__file__).resolve().parent;ROOT=H.parent
p=argparse.ArgumentParser();p.add_argument('--approved-fit-gate',action='store_true');args=p.parse_args()
if not args.approved_fit_gate:raise SystemExit('Natural A-only discovery gate requires explicit approval; no input read')
start=json.loads((H/'START.json').read_text(encoding='utf-8'))
for name,d in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==d
sys.path.insert(0,str(ROOT/'_glim_raw_field_constraints_20261011'))
sys.path.insert(0,str(ROOT/'_glim_local_case_selection_20261012'))
sys.path.insert(0,str(ROOT/'_glim_causal_relation_bank_20261011'))
sys.path.insert(0,str(ROOT/'_glim_dependency_case_selection_20261012'))
from core import Alphabet,learn
from selection import CaseIndex
from selector import DependencyCases
from bank import load_alignment
import numpy as np
source=ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='6e2d3d4eee6113afc12bc756a5811d3ea2d68f765dee2190d464d2791d7e543f'
A={0,9,13,24,28,32,38,49,53,69,80,84,88}
with np.load(source,allow_pickle=False) as z:
    docs=[(d,list(map(int,z['y'][z['doc']==d]))) for d in sorted(A)]
assert sum(len(ys) for _,ys in docs)==20694
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
alpha=Alphabet(book)
ns=load_alignment(ROOT/'_glim_alignment_alternatives_20261011'/'check.py',alpha)
index=CaseIndex();dependencies=DependencyCases(alpha);patterns={};stats={'chunks':0,'oversize_chunks_excluded':0,'selected_pairs':0,'unsupported_paths':0,'compiled_paths':0,'skeleton_selected_pairs':0,'omitted_skeleton_pairs':0,'new_pairs_outside_skeleton_shortlist':0}
# Only A row values selected above are interpreted; B is never selected or scored.
with (H/'PROGRESS.jsonl').open('x',encoding='utf-8') as progress,(H/'PATTERN_EVENTS.jsonl').open('x',encoding='utf-8') as pattern_events,(H/'SELECTION_EVENTS.jsonl').open('x',encoding='utf-8') as selection_events:
    for doc,ys in docs:
        chunk='';oversize=False
        for y in ys:
            if y==0x110000:
                complete=True;symbol=None
            else:
                symbol=chr(y);complete=symbol.isspace()
                if not oversize:
                    chunk+=symbol
                    if len(chunk)>32:oversize=True;chunk=''
            if not complete:continue
            if oversize:
                stats['oversize_chunks_excluded']+=1;index.current=[]
            elif chunk:
                stats['chunks']+=1
                previous=list(index.cases)
                old_pairs=index._finish_chunk(chunk,doc)
                stats['skeleton_selected_pairs']+=len(old_pairs)
                selected=dependencies.complete(*index.current,doc) if len(index.current)==2 and sum(map(len,index.current))<=32 else []
                pairs=[(row['past'],row['current']) for row in selected]
                stats['omitted_skeleton_pairs']+=len(set(old_pairs)-set(pairs))
                stats['new_pairs_outside_skeleton_shortlist']+=len(set(pairs)-set(old_pairs))
                selection_events.write(json.dumps({'doc':doc,'skeleton':old_pairs,'dependency':selected},ensure_ascii=False)+'\n');selection_events.flush()
                for row in selected:
                    past,case=row['past'],row['current']
                    stats['selected_pairs']+=1
                    past_doc=row['past_document']
                    a,b=sorted((past,case),key=len);ns.update(a=a,b=b)
                    score,paths=ns['dag'](alpha)
                    for path in paths:
                        try:rules=ns['build'](path,alpha)
                        except (AssertionError,ValueError):stats['unsupported_paths']+=1;continue
                        stats['compiled_paths']+=1
                        for rule in rules:
                            pattern=rule.pattern;key=repr(pattern)
                            if key not in patterns:
                                if len(patterns)>=4096:raise RuntimeError('PATTERN_CAP')
                                occurrences={}
                                for position,(kind,terms) in enumerate(pattern):
                                    if kind!='fields':continue
                                    for field,spec in enumerate(terms):
                                        if spec[0]=='variable':occurrences.setdefault((field,spec[1]),[]).append(position)
                                repeated=[{'field':field,'positions':pos} for (field,_),pos in occurrences.items() if len(set(pos))>=2]
                                patterns[key]={'pattern':pattern,'documents':set(),'pairs':0,'repeated':repeated,'score':score}
                            patterns[key]['documents'].update([doc,past_doc]);patterns[key]['pairs']+=1
                            value=patterns[key]
                            pattern_events.write(json.dumps({'key':key,'pattern':value['pattern'],'documents':sorted(value['documents']),'pairs':value['pairs'],'repeated':value['repeated'],'score':value['score']},ensure_ascii=False)+'\n');pattern_events.flush()
            if symbol is None:index.current=[]
            chunk='';oversize=False
        progress.write(json.dumps({'document':doc,'patterns':len(patterns),'pairs':index.pairs,**stats})+'\n');progress.flush()
records=[]
for value in patterns.values():
    value['documents']=sorted(value['documents']);records.append(value)
eligible=[r for r in records if r['repeated'] and len(r['documents'])>=3]
result={'verdict':'SUPPORTED_RELATION_CANDIDATES_FOR_FURTHER_CONTRACT' if eligible else 'NO_SUPPORTED_RELATION_IN_REGISTERED_SCOPE',
 'documents':len(docs),'fit_events':20694,'check_documents_read':0,
 'patterns':len(records),'eligible_patterns':len(eligible),'stats':stats,
 'dependency_posting_entries':dependencies.entries,
 'omission_scope':'Selected raw pair sets only, not eligible rule or quality loss',
 'criterion':'Repeated typed field variable in >=2 pattern positions; evidence from >=3 A documents',
 'natural_quality_measured':False,'post_birth_prediction_transfer_measured':False,
 'whole_LM_cost_advantage':False,'end_to_end_model_adopted':False}
(H/'PATTERNS.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
(H/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
