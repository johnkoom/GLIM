from pathlib import Path
import sys,json,hashlib
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'_glim_raw_field_constraints_20261011'))
sys.path.insert(0,str(ROOT/'_glim_causal_relation_bank_20261011'))
from core import Alphabet
from bank import load_alignment
start=json.loads((H/'START.json').read_text(encoding='utf-8'))
for name,d in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==d
source=ROOT/'_glim_dependency_opportunity_20261012'
registered=json.loads((source/'PARTIAL_SUPPORT.json').read_text(encoding='utf-8'))['registered_supported']
assert len(registered)==1;key=registered[0]['key'];size=len(registered[0]['pattern'])
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
alpha=Alphabet(book);ns=load_alignment(ROOT/'_glim_alignment_alternatives_20261011'/'check.py',alpha)
origins=[];pairs_replayed=0;unique_pairs=set()
for event_id,line in enumerate((source/'SELECTION_EVENTS.jsonl').read_text(encoding='utf-8').splitlines()):
    event=json.loads(line)
    for pair_id,row in enumerate(event['dependency']):
        a,b=sorted((row['past'],row['current']),key=len)
        # build preserves short length and long length; a matching rule must have one length.
        if len(a)!=size and len(b)!=size:continue
        if pairs_replayed>=4096:raise RuntimeError('AUDIT_PAIR_CAP')
        pairs_replayed+=1;ns.update(a=a,b=b);cost,paths=ns['dag'](alpha)
        for path_id,path in enumerate(paths):
            try:rules=ns['build'](path,alpha)
            except (AssertionError,ValueError):continue
            for branch_id,rule in enumerate(rules):
                if repr(rule.pattern)!=key:continue
                origins.append({'selection_event':event_id,'pair_index':pair_id,'path_index':path_id,'branch_index':branch_id,'past':row['past'],'current':row['current'],'past_document':row['past_document'],'current_document':row['current_document'],'alignment':path,'cost':cost})
                unique_pairs.add((event_id,pair_id))
assert len(origins)==registered[0]['pairs']
docs=sorted({d for r in origins for d in (r['past_document'],r['current_document'])})
assert docs==registered[0]['documents']
result={'verdict':'PASS_REPLAYED_EXACT_SUPPORTED_RULE_PROVENANCE','registered_pattern_events':registered[0]['pairs'],'reconstructed_pattern_events':len(origins),'distinct_origin_pairs':len(unique_pairs),'support_documents':docs,'audited_saved_pairs':pairs_replayed,'new_raw_document_reads':0,'new_candidates_selected':0,'new_natural_quality_scores':0,'independent_alignment_implementation':False,'origins':origins}
(H/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True))
