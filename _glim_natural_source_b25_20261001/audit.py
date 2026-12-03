"""Independent ObjectBuilder selection and string-address input support recount."""
import hashlib
import json
import sys
import zipfile
from collections import Counter,defaultdict
from pathlib import Path
import ijson

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ZIP=Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")


def hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while block:=f.read(1048576):
            h.update(block)
    return h.hexdigest()


def split(publisher,author):
    if not publisher or not author:
        return None,None
    s=publisher+chr(0)+author
    actor=hashlib.sha256(s.encode()).hexdigest()
    n=hashlib.sha256(("GLIM-B25:"+s).encode()).digest()[0]%5
    return actor,"TEST" if n==0 else "CAL" if n==1 else "FIT"


def selection():
    output=[]
    totals=Counter()
    checks=Counter()
    diagnostics=Counter()
    body_seen=set()
    actors=defaultdict(set)
    with zipfile.ZipFile(ZIP) as archive:
        names=sorted(x for x in archive.namelist() if x.endswith(".json"))[:12]
        for name in names:
            with archive.open(name) as f:
                leading=builder=take=None
                for path,event,value in ijson.parse(f):
                    if path=="document.item" and event=="start_map":
                        leading=[(event,value)]
                        builder=None
                        take=None
                        author=publisher=actor=None
                        continue
                    if leading is not None:
                        leading.append((event,value))
                        if path=="document.item.metadata.author" and event=="string":
                            author=value
                        if path=="document.item.metadata.publisher" and event=="string":
                            publisher=value
                        if path=="document.item.metadata" and event=="end_map":
                            actor,take=split(publisher,author)
                            checks["documents_"+(take or "MISSING_AUTHOR")]+=1
                            if take:
                                actors[take].add(actor)
                            if take=="FIT":
                                builder=ijson.common.ObjectBuilder()
                                for e,v in leading:
                                    builder.event(e,v)
                            leading=None
                        continue
                    if take=="FIT":
                        builder.event(event,value)
                    if path=="document.item" and event=="end_map" and take=="FIT":
                        document=builder.value
                        paragraphs=document.get("paragraph",[])
                        form_counts=Counter()
                        for paragraph in paragraphs:
                            if "form" not in paragraph:
                                form_counts["missing_form"]+=1
                            elif isinstance(paragraph["form"],str):
                                form_counts["string_form"]+=1
                            else:
                                assert paragraph["form"] is None, "Unexpected non-string form"
                                form_counts["null_form"]+=1
                                if isinstance(paragraph.get("original_form"),str) and paragraph["original_form"]:
                                    form_counts["null_form_with_nonempty_original_form"]+=1
                        diagnostics.update({"all_FIT_"+k:v for k,v in form_counts.items()})
                        if form_counts["null_form"]:
                            diagnostics["all_FIT_documents_with_null_form"]+=1
                        forms=[p["form"] for p in paragraphs if isinstance(p.get("form"),str)]
                        joined="\n".join(forms)
                        if len(joined)<200 or len(joined)>4000:
                            checks["FIT_length_excluded"]+=1
                        elif totals[actor]>=32000:
                            checks["FIT_author_quota_excluded"]+=1
                        else:
                            digest=hashlib.sha256(joined.encode()).hexdigest()
                            if digest in body_seen:
                                checks["FIT_duplicate_body_excluded"]+=1
                            else:
                                body_seen.add(digest)
                                totals[actor]+=len(joined)
                                diagnostics.update({"selected_"+k:v for k,v in form_counts.items()})
                                if form_counts["null_form"]:
                                    diagnostics["selected_documents_with_null_form"]+=1
                                output.append({"id":document["id"],"author_key_sha256":actor,
                                               "member":name,"body_sha256":digest,"forms":forms})
                    if path=="document.item" and event=="end_map":
                        take=builder=leading=None
    checks.update({"members":len(names),"selected_documents":len(output),
                   "selected_author_keys":len(totals),"selected_body_symbols":sum(totals.values())})
    profile={"counts":dict(checks),"partition_author_keys":{k:len(v) for k,v in actors.items()},
             "selected_author_body_symbols":dict(sorted(totals.items())),"members":names}
    return output,profile,dict(diagnostics)


def pure(value):
    return bool(value) and all("가"<=c<="힣" for c in value)


def reference(data):
    tables={name:defaultdict(Counter) for name in ("EXACT","SOURCE")}
    stats=Counter()
    prefix_layers=defaultdict(Counter)
    cases=[]
    diverse_docs=set()
    actors={d["author_key_sha256"] for d in data}
    word_values=set()
    prefix_values=set()
    for doc_number,d in enumerate(data):
        actor=d["author_key_sha256"]
        history=[]
        current=[]
        text="\n".join(d["forms"])
        stats["documents"]+=1
        stats["raw_characters"]+=sum(len(p) for p in d["forms"])
        stats["inserted_newlines"]+=max(len(d["forms"])-1,0)
        for offset in range(len(text)+1):
            char=text[offset] if offset<len(text) else None
            stats["output_symbols"]+=1
            if len(history)>=2 and len(current)<=4 and (not current or pure(current)):
                stats["active_positions"]+=1
                previous=history[:-1]
                distinct=list(dict.fromkeys(previous))
                stats["candidate_occurrences"]+=len(previous)
                stats["candidate_distinct_values"]+=len(distinct)
                if len(distinct)>=2:
                    stats["active_two_distinct_sources"]+=1
                choose=hashlib.sha256((d["id"]+":"+str(offset)).encode()).digest()[0]%4==0
                if choose:
                    prefix=sys.intern("".join(current))
                    b=history[-1]
                    stats["sample_positions"]+=1
                    prefix_layers[len(current)]["sample_positions"]+=1
                    if len(distinct)>=2:
                        stats["sample_two_distinct_sources"]+=1
                        diverse_docs.add(doc_number)
                        prefix_layers[len(current)]["two_distinct_sources"]+=1
                    word_values.add(b)
                    word_values.update(distinct)
                    prefix_values.add(prefix)
                    cases.append((actor,doc_number,prefix,b,distinct))
                    stats["source_incidences"]+=len(distinct)
                    assert stats["source_incidences"]<=1000000
                    for source in distinct:
                        tables["EXACT"][(source,b,prefix)][actor]+=1
                        tables["SOURCE"][(source,prefix)][actor]+=1
            if char is not None:
                if char.isspace():
                    if current:
                        last=len(current)
                        while last and not ("가"<=current[last-1]<="힣"):
                            last-=1
                        trimmed="".join(current[:last])
                        if pure(trimmed):
                            history.append(sys.intern(trimmed))
                            history=history[-8:]
                    current=[]
                else:
                    current.append(char)
    stats["sample_two_source_documents"]=len(diverse_docs)
    stats["author_keys"]=len(actors)
    stats["word_ids"]=len(word_values)
    stats["prefix_ids"]=len(prefix_values)
    support={}
    for name,table in tables.items():
        n=nonempty=0
        documents=set()
        nonempty_documents=set()
        authors=set()
        for actor,doc_number,prefix,b,sources in cases:
            eligible=0
            for a in sources:
                address=(a,b,prefix) if name=="EXACT" else (a,prefix)
                other=[count for author,count in table[address].items() if author!=actor]
                if sum(other)>=4 and len(other)>=2:
                    eligible+=1
            if eligible>=2:
                n+=1
                documents.add(doc_number)
                authors.add(actor)
                prefix_layers[len(prefix)][name+"_supported"]+=1
                if prefix:
                    nonempty+=1
                    nonempty_documents.add(doc_number)
        support[name]={"supported_positions":n,"supported_documents":len(documents),
                       "supported_author_keys":len(authors),"nonempty_prefix_positions":nonempty,
                       "nonempty_prefix_documents":len(nonempty_documents),"unique_addresses":len(table)}
    input_pass=(stats["documents"]>=50 and len(actors)>=3 and stats["output_symbols"]-stats["documents"]>=100000
                and stats["active_positions"]>=10000 and stats["active_positions"]/stats["output_symbols"]>=.2
                and stats["sample_two_distinct_sources"]>=1000 and len(diverse_docs)>=30)
    def adequate(name):
        r=support[name]
        return (r["supported_positions"]>=1000 and r["supported_documents"]>=30
                and r["supported_positions"]/stats["sample_positions"]>=.1
                and r["nonempty_prefix_positions"]>=500 and r["nonempty_prefix_documents"]>=20)
    status=("INCONCLUSIVE_INPUT_SAMPLE" if not input_pass else "EXACT_ADDRESS_SUPPORT" if adequate("EXACT") else
            "MARGINAL_SOURCE_SUPPORT_ONLY" if adequate("SOURCE") else "INCONCLUSIVE_REUSE_IN_SAMPLE")
    return {"status":status,"counts":dict(stats),"support":support,
            "by_prefix_length":{str(k):dict(v) for k,v in sorted(prefix_layers.items())}}


def main():
    lock=json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    expected=json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    paths={"source_sha256":ZIP,"encoder_sha256":ROOT/"glim_encoder.py",
           "b24_result_sha256":ROOT/"_glim_evidence_gate_b24_20261001/RESULT.json",
           "contract_sha256":HERE/"CONTRACT.md","run_sha256":HERE/"run.py",
           "audit_sha256":HERE/"audit.py","watch_sha256":HERE/"watch.py"}
    checks={key:hash_file(path)==lock[key] for key,path in paths.items()}
    data,profile,diagnostics=selection()
    saved=[json.loads(line) for line in (HERE/"FIT.jsonl").read_text(encoding="utf8").splitlines()]
    checks["FIT_source_reselection"]=data==saved
    checks["FIT_file_hash"]=hash_file(HERE/"FIT.jsonl")==expected["fit_jsonl_sha256"]
    checks["selection_profile"]=profile==expected["selection_profile"]
    calculated=reference(data)
    for key,value in calculated.items():
        checks[key]=value==expected[key]
    result={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,
            "source_form_diagnostics":diagnostics}
    (HERE/"AUDIT.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result))
    assert result["status"]=="PASS"


if __name__=="__main__":
    main()
