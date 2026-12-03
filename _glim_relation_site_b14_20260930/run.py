"""B-14 frozen-model, evaluation-only relation-site score."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import pickle
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE=Path(__file__).resolve().parent
B13=HERE.parent/"_glim_role_specificity_b13b_20260930"
B11=HERE.parent/"_glim_gold_relation_eval_b11_20260930"
SOURCE=Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
MEMBERS=(("NXML2502512313.json","newspaper"),("SXML2502512312.json","dialogue"))
spec=importlib.util.spec_from_file_location("frozen_b13",B13/"run.py")
b13=importlib.util.module_from_spec(spec)
spec.loader.exec_module(b13)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def gold_cases():
    records=defaultdict(lambda:{"positive":set(),"other":set()})
    raw=Counter()
    with (B11/"DEV_CASES.jsonl").open(encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            did=row["document_id"]
            if b13.b12.partition(did)!="EVAL":
                continue
            predicate=row["predicate"]
            key=(row["sentence_id"],predicate.get("begin"))
            if not isinstance(key[1],int):
                continue
            raw["events"]+=1
            if row["category"]=="causal_exact":
                records[did]["positive"].add(key)
                raw["causal_events"]+=1
            else:
                records[did]["other"].add(key)
    for values in records.values():
        values["other"]-=values["positive"]
    raw["positive_unique"]=sum(len(x["positive"]) for x in records.values())
    raw["other_unique"]=sum(len(x["other"]) for x in records.values())
    return records,raw

def eval_documents():
    """Only capture sentence IDs/forms of B-12 EVAL, never HOLDOUT forms."""
    with zipfile.ZipFile(SOURCE) as archive:
        for member,genre in MEMBERS:
            with archive.open(member) as stream:
                did=None
                keep=False
                sentences=[]
                sid=form=None
                for prefix,event,value in ijson.parse(stream):
                    if prefix=="document.item" and event=="start_map":
                        did,keep,sentences=None,False,[]
                    elif prefix=="document.item.id" and event=="string":
                        did=value
                        keep=b13.b12.partition(did)=="EVAL"
                    elif prefix=="document.item.sentence.item" and event=="start_map":
                        sid=form=None
                    elif prefix=="document.item.sentence.item.id" and event=="string" and keep:
                        sid=value
                    elif prefix=="document.item.sentence.item.form" and event=="string" and keep:
                        form=value
                    elif prefix=="document.item.sentence.item" and event=="end_map" and keep:
                        if sid is None or form is None:
                            raise ValueError("Incomplete EVAL sentence")
                        sentences.append((sid,form))
                    elif prefix=="document.item" and event=="end_map" and keep:
                        yield did,genre,sentences

def predicted_events(did,genre,sentences):
    first=previous=subject=last_word=None
    writes=0
    for sid,form in sentences:
        for match in b13.b12.WORD_RE.finditer(form):
            token=match.group()
            if "가"<=token[0]<="힣":
                yield {"document_id":did,"genre":genre,"y":token[0],"token":token,
                       "tail":b13.b12.last_hangul(last_word),"prev":last_word,
                       "subject":subject,"first_subject":first,
                       "previous_subject":previous,"subject_writes_seen":writes,
                       "sentence_id":sid,"begin":match.start()}
            role,stem=b13.b12.written_role(token)
            if role=="subject":
                if first is None:
                    first=stem
                elif subject is not None:
                    previous=subject
                subject=stem
                writes+=1
            last_word=token

def add(group,values):
    group["events"]+=1
    for name,value in values.items():
        group[name]+=value

def bootstrap(documents):
    rng=random.Random(1410)
    bygenre=defaultdict(list)
    for d in documents.values():
        bygenre[d["genre"]].append(d)
    series={"POS_FIRST-CURRENT":[],"POS_MINUS_BACKGROUND":[]}
    for _ in range(1000):
        sample=[]
        for cohort in bygenre.values():
            sample.extend(cohort[rng.randrange(len(cohort))] for __ in cohort)
        pn=sum(x["pos_n"] for x in sample)
        bn=sum(x["bg_n"] for x in sample)
        gp=sum(x["pos_first"]-x["pos_current"] for x in sample)/pn
        gb=sum(x["bg_first"]-x["bg_current"] for x in sample)/bn
        series["POS_FIRST-CURRENT"].append(gp)
        series["POS_MINUS_BACKGROUND"].append(gp-gb)
    return {name:{"lower_2p5":sorted(v)[24],"upper_97p5":sorted(v)[974]}
            for name,v in series.items()}

def main():
    tic=time.perf_counter()
    lock={"source_sha256":sha(SOURCE),"b11_cases_sha256":sha(B11/"DEV_CASES.jsonl"),
          "b13_model_sha256":sha(B13/"MODEL.pkl"),"b13_result_sha256":sha(B13/"RESULT.json"),
          "b13_eval_events_sha256":sha(B13/"EVAL_EVENTS.jsonl"),
          "files":{name:sha(HERE/name) for name in ("CONTRACT.md","run.py","audit.py","watch.py")}}
    (HERE/"SOURCE_LOCK.json").write_text(json.dumps(lock,indent=2),encoding="utf8")
    with (B13/"MODEL.pkl").open("rb") as f:
        model=pickle.load(f)
    reference=json.loads((B13/"RESULT.json").read_text(encoding="utf8"))
    weight_first=reference["chosen_weights"]["FIRST"]
    weight_previous=reference["chosen_weights"]["PREVIOUS"]
    assert weight_first==weight_previous==.25
    labels,raw=gold_cases()
    grouped=defaultdict(Counter)
    docs={}
    aligned=Counter()
    with (B13/"EVAL_EVENTS.jsonl").open(encoding="utf8") as frozen:
        for did,genre,sentences in eval_documents():
            local={"genre":genre,"pos_n":0,"pos_first":0.,"pos_current":0.,
                   "bg_n":0,"bg_first":0.,"bg_current":0.}
            found=set()
            positives=labels[did]["positive"]
            others=labels[did]["other"]
            for e in predicted_events(did,genre,sentences):
                stored=json.loads(frozen.readline())
                stripped={k:v for k,v in e.items() if k not in ("sentence_id","begin")}
                if stripped!=stored:
                    raise AssertionError("B-13b EVAL event/state mismatch")
                p0,p=b13.probabilities(model,e)
                values={"base_bits":-math.log2(p0),
                        "current_bits":-math.log2(.75*p0+.25*p["subject"]),
                        "first_bits":-math.log2((1-weight_first)*p0+weight_first*p["first_subject"]),
                        "previous_bits":-math.log2((1-weight_previous)*p0+weight_previous*p["previous_subject"])}
                key=(e["sentence_id"],e["begin"])
                if key in positives:
                    site="POS"
                    found.add(key)
                    local["pos_n"]+=1
                    local["pos_first"]+=values["first_bits"]
                    local["pos_current"]+=values["current_bits"]
                elif key in others:
                    site="OTHER_ZA"
                else:
                    site="BACKGROUND"
                    local["bg_n"]+=1
                    local["bg_first"]+=values["first_bits"]
                    local["bg_current"]+=values["current_bits"]
                add(grouped["ALL"],values)
                add(grouped[site],values)
                add(grouped[f"{genre}/{site}"],values)
                aligned["targets"]+=1
            aligned["positive_expected"]+=len(positives)
            aligned["positive_aligned"]+=len(found)
            aligned["positive_unaligned"]+=len(positives-found)
            if local["pos_n"]:
                aligned["positive_documents"]+=1
            docs[did]=local
        if frozen.readline():
            raise AssertionError("B-13b trailing EVAL rows")
    refall=reference["eval_groups"]["all"]
    all_=grouped["ALL"]
    for our,orig in (("base_bits","base_bits"),("current_bits","current_bits"),
                     ("first_bits","first_bits"),("previous_bits","previous_bits")):
        if not math.isclose(all_[our],refall[orig],rel_tol=1e-10,abs_tol=1e-5):
            raise AssertionError("Frozen B-13b aggregate not reproduced")
    pos,bg=grouped["POS"],grouped["BACKGROUND"]
    gain_pos=(pos["first_bits"]-pos["current_bits"])/pos["events"]
    gain_bg=(bg["first_bits"]-bg["current_bits"])/bg["events"]
    interaction=gain_pos-gain_bg
    ci=bootstrap(docs)
    if pos["events"]<500 or aligned["positive_documents"]<30:
        status="INCONCLUSIVE_SAMPLE"
    elif (gain_pos>=.010 and interaction>=.010 and
          ci["POS_FIRST-CURRENT"]["lower_2p5"]>0 and
          ci["POS_MINUS_BACKGROUND"]["lower_2p5"]>0):
        status="RELATION_SITE_SIGNAL"
    elif gain_pos>0 or interaction>0:
        status="LIMITED_SIGNAL"
    else:
        status="NO_RELATION_SITE_GAIN"
    with (HERE/"EVAL_BY_DOC.jsonl").open("w",encoding="utf8") as out:
        for did in sorted(docs):
            out.write(json.dumps({"document_id":did,**docs[did]},ensure_ascii=False)+"\n")
    result={"status":status,"seconds":time.perf_counter()-tic,
            "source_sha256":lock["source_sha256"],"gold_counts":dict(raw),
            "alignment":dict(aligned),"groups":{k:dict(v) for k,v in grouped.items()},
            "gain_bits_per_target":{"POS_FIRST-CURRENT":gain_pos,
                                    "BACKGROUND_FIRST-CURRENT":gain_bg,
                                    "POS_MINUS_BACKGROUND":interaction},
            "bootstrap_95pct":ci,"eval_documents":len(docs),
            "frozen_b13b_reproduced":True,
            "scope":"development EVAL, first Hangul syllable only, annotation used only for scoring"}
    (HERE/"RESULT.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps({"status":status,"seconds":result["seconds"],
                      "alignment":result["alignment"],
                      "gain_bits_per_target":result["gain_bits_per_target"],
                      "bootstrap_95pct":ci},ensure_ascii=False))

if __name__=="__main__":
    main()
