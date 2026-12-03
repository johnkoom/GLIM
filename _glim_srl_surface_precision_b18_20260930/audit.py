"""Independent B-18 recount using selective FIT-only ObjectBuilder documents."""
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
B17A = HERE.parent/"_glim_explicit_role_return_b17a_20260930"
ZIP = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1048576):
            h.update(chunk)
    return h.hexdigest()


def keep_doc(docid):
    a = hashlib.sha256(("GLIM-B10:"+docid).encode()).digest()[0] % 5
    b = hashlib.sha256(("GLIM-B12:"+docid).encode()).digest()[0] % 5
    return a != 0 and b in (2,3,4)


def documents():
    """Build a complete document only after its ID proves it is FIT."""
    with zipfile.ZipFile(ZIP) as archive:
        for member, genre in (("NXML2502512313.json","newspaper"),
                              ("SXML2502512312.json","dialogue")):
            with archive.open(member) as source:
                builder = None
                leading = []
                keep = None
                for path,event,value in ijson.parse(source):
                    if path == "document.item" and event == "start_map":
                        leading = [(event,value)]
                        builder = None
                        keep = None
                        continue
                    if keep is None and leading:
                        leading.append((event,value))
                        if path == "document.item.id" and event == "string":
                            keep = keep_doc(value)
                            if keep:
                                builder = ijson.common.ObjectBuilder()
                                for e,v in leading:
                                    builder.event(e,v)
                            leading = []
                        continue
                    if keep:
                        builder.event(event,value)
                    if path == "document.item" and event == "end_map":
                        if keep:
                            yield genre,builder.value
                        builder = None
                        keep = None


def clean(word):
    j = len(word)
    while j and not ("가" <= word[j-1] <= "힣"):
        j -= 1
    v = word[:j]
    return v if v and re.fullmatch("[가-힣]+",v) else None


def raw_candidate(form):
    words = list(re.finditer(r"\S+",form))
    if not words:
        return None
    final = words[-1]
    p = clean(final.group())
    if p is None or len(p)<2:
        return None
    s=o=None
    for m in words[:-1]:
        v=clean(m.group())
        if v is None or len(v)<3:
            continue
        if v[-1] in ("은","는","이","가"):
            s=(v[:-1],(m.start(),m.start()+len(v)))
        elif v[-1] in ("을","를"):
            o=(v[:-1],(m.start(),m.start()+len(v)))
    if s is None or o is None or s[0]==o[0]:
        return None
    return {"begin":final.start(),"clean_end":final.start()+len(p),
            "raw_end":final.end(),"s":s,"o":o}


def valid(form,row):
    try:
        a,b=row["begin"],row["end"]
        return type(a) is int and type(b) is int and 0<=a<b<=len(form) and form[a:b]==row["form"]
    except (KeyError,TypeError):
        return False


def annotation_index(form,entries,c):
    index=defaultdict(lambda:{"ends":set(),"arguments":set()})
    for e in entries:
        c["srl_entries"]+=1
        pred=e.get("predicate") or {}
        if not valid(form,pred):
            c["invalid_predicate_span"]+=1
            continue
        c["valid_predicate_entries"]+=1
        d=index[pred["begin"]]
        d["ends"].add(pred["end"])
        for arg in e.get("argument",[]):
            if valid(form,arg):
                c["valid_argument_entries"]+=1
                d["arguments"].add((arg["begin"],arg["end"],str(arg.get("label",""))))
            else:
                c["invalid_argument_span"]+=1
    return index


def contains(span,arguments):
    return {(a,b,l) for a,b,l in arguments if a<=span[0] and span[1]<=b}


def overlap(span,arguments):
    return any(max(a,span[0])<min(b,span[1]) for a,b,_ in arguments)


def process_sentence(form,entries,c,g,docid,matched,labels):
    index=annotation_index(form,entries,c)
    raw=raw_candidate(form)
    if raw:
        c["raw_events"]+=1
        g["raw_events"]+=1
        if entries:
            c["raw_in_srl_sentence"]+=1
            g["raw_in_srl_sentence"]+=1
        item=index.get(raw["begin"])
        if item:
            c["raw_predicate_match"]+=1
            g["raw_predicate_match"]+=1
            matched.add(docid)
            c["raw_predicate_end_match"]+=(
                raw["clean_end"] in item["ends"] or raw["raw_end"] in item["ends"]
            )
            ss=contains(raw["s"][1],item["arguments"])
            oo=contains(raw["o"][1],item["arguments"])
            c["S_argument_contained"]+=bool(ss)
            c["O_argument_contained"]+=bool(oo)
            c["S_partial_overlap"]+=overlap(raw["s"][1],item["arguments"]) and not ss
            c["O_partial_overlap"]+=overlap(raw["o"][1],item["arguments"]) and not oo
            c["both_argument_contained"]+=bool(ss and oo)
            both=any((a,b)!=(x,y) for a,b,_ in ss for x,y,_ in oo)
            c["both_distinct"]+=both
            g["both_distinct"]+=both
            c["S_label_ambiguous"]+=len({x[2] for x in ss})>1
            c["O_label_ambiguous"]+=len({x[2] for x in oo})>1
            for label in {x[2] for x in ss}:
                labels["S"][label]+=1
            for label in {x[2] for x in oo}:
                labels["O"][label]+=1
            c["S_AGT_O_THM"]+=any(x[2]=="AGT" for x in ss) and any(x[2]=="THM" for x in oo)
            c["S_THM_O_AGT"]+=any(x[2]=="THM" for x in ss) and any(x[2]=="AGT" for x in oo)
    words=list(re.finditer(r"\S+",form))
    final=words[-1].start() if words else None
    if final not in index:
        return
    args=index[final]["arguments"]
    agt={(a,b,l) for a,b,l in args if l=="AGT" and b<=final}
    thm={(a,b,l) for a,b,l in args if l=="THM" and b<=final}
    if not agt or not thm:
        return
    c["gold_final_AGT_THM"]+=1
    g["gold_final_AGT_THM"]+=1
    if raw and raw["begin"]==final:
        c["gold_core_raw_event"]+=1
        ss=contains(raw["s"][1],args)
        oo=contains(raw["o"][1],args)
        if any((a,b)!=(x,y) for a,b,_ in ss for x,y,_ in oo):
            c["gold_core_both_distinct"]+=1
            g["gold_core_both_distinct"]+=1
        if bool(ss & agt) and bool(oo & thm):
            c["gold_core_S_AGT_O_THM"]+=1


def recount():
    counts=Counter()
    genres=defaultdict(Counter)
    labels={"S":Counter(),"O":Counter()}
    matched=set()
    for genre,doc in documents():
        counts["fit_documents"]+=1
        sentences=doc.get("sentence") or []
        counts["sentence_pairs"]+=max(len(sentences)-1,0)
        for sentence in sentences[:-1]:
            process_sentence(sentence["form"],sentence.get("SRL") or [],counts,
                             genres[genre],doc["id"],matched,labels)
    counts["raw_predicate_match_documents"]=len(matched)
    f={
        "predicate_match_in_srl_sentence":(
            counts["raw_predicate_match"]/counts["raw_in_srl_sentence"]
            if counts["raw_in_srl_sentence"] else None),
        "both_distinct_given_matched_predicate":(
            counts["both_distinct"]/counts["raw_predicate_match"]
            if counts["raw_predicate_match"] else None),
        "gold_core_both_distinct_capture":(
            counts["gold_core_both_distinct"]/counts["gold_final_AGT_THM"]
            if counts["gold_final_AGT_THM"] else None),
    }
    enough=(counts["raw_predicate_match"]>=100
            and counts["raw_predicate_match_documents"]>=30
            and all(v is not None for v in f.values()))
    high=(enough and f["predicate_match_in_srl_sentence"]>=.60
          and f["both_distinct_given_matched_predicate"]>=.40
          and f["gold_core_both_distinct_capture"]>=.30)
    status=("INCONCLUSIVE_ANNOTATION_COVERAGE" if not enough else
            "SURFACE_EVENT_ALIGNMENT_HIGH" if high else "SURFACE_EVENT_ALIGNMENT_LIMITED")
    return {"status":status,"counts":dict(counts),"fractions":f,
            "by_genre":{k:dict(v) for k,v in sorted(genres.items())},
            "argument_labels":{k:dict(v) for k,v in labels.items()}}


def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(int,float)) and not isinstance(a,bool):
        return isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    return a==b


def main():
    lock=json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    hashes={
        k:digest(p)==lock[k] for k,p in (
            ("source_sha256",ZIP),("b17a_run_sha256",B17A/"run.py"),
            ("b17a_result_sha256",B17A/"RESULT.json"),
            ("contract_sha256",HERE/"CONTRACT.md"),
            ("run_sha256",HERE/"run.py"),("audit_sha256",HERE/"audit.py"),
            ("watch_sha256",HERE/"watch.py"))
    }
    expected=json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    reference=recount()
    checks={k:same(reference[k],expected[k]) for k in
            ("status","counts","fractions","by_genre","argument_labels")}
    b17a=json.loads((B17A/"RESULT.json").read_text(encoding="utf8"))
    checks["fit_raw_reproduced"]=(
        reference["counts"]["fit_documents"]==b17a["metrics"]["fit_documents"]
        and reference["counts"]["raw_events"]==b17a["metrics"]["eligible_events"])
    output={"status":"PASS" if all(hashes.values()) and all(checks.values()) else "FAIL",
            "hashes":hashes,"independent_recount":checks}
    (HERE/"AUDIT.json").write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(output))
    if output["status"]!="PASS":
        raise AssertionError("B-18 audit mismatch")


if __name__=="__main__":
    main()
