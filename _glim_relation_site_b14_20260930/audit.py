"""Independent B-14 label alignment, causal state and score audit."""
import hashlib
import json
import math
import pickle
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
B13=BASE/"_glim_role_specificity_b13b_20260930"
B11=BASE/"_glim_gold_relation_eval_b11_20260930"
SOURCE=Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
MEMBERS=(("NXML2502512313.json","newspaper"),("SXML2502512312.json","dialogue"))

def file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while True:
            part=f.read(1<<20)
            if not part:
                return h.hexdigest()
            h.update(part)

def category(did):
    a=hashlib.sha256(f"GLIM-B10:{did}".encode()).digest()[0]
    if a%5==0:
        return "HOLDOUT"
    b=hashlib.sha256(f"GLIM-B12:{did}".encode()).digest()[0]
    return ("EVAL","TUNE","FIT","FIT","FIT")[b%5]

def get_labels():
    data=defaultdict(lambda:{"yes":set(),"other":set()})
    counts=Counter()
    with (B11/"DEV_CASES.jsonl").open(encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            did=row["document_id"]
            if category(did)!="EVAL":
                continue
            begin=row["predicate"].get("begin")
            if type(begin) is not int:
                continue
            key=(row["sentence_id"],begin)
            counts["events"]+=1
            if row["category"]=="causal_exact":
                data[did]["yes"].add(key)
                counts["causal_events"]+=1
            else:
                data[did]["other"].add(key)
    for sets in data.values():
        sets["other"].difference_update(sets["yes"])
    counts["positive_unique"]=sum(len(x["yes"]) for x in data.values())
    counts["other_unique"]=sum(len(x["other"]) for x in data.values())
    return data,counts

def docs_from_zip():
    with zipfile.ZipFile(SOURCE) as archive:
        for member,genre in MEMBERS:
            with archive.open(member) as stream:
                did=None
                keep=False
                sentences=[]
                sid=text_=None
                for path,event,value in ijson.parse(stream):
                    if path=="document.item" and event=="start_map":
                        did,keep,sentences=None,False,[]
                    elif path=="document.item.id" and event=="string":
                        did=value
                        keep=category(did)=="EVAL"
                    elif path=="document.item.sentence.item" and event=="start_map":
                        sid=text_=None
                    elif path=="document.item.sentence.item.id" and event=="string" and keep:
                        sid=value
                    elif path=="document.item.sentence.item.form" and event=="string" and keep:
                        text_=value
                    elif path=="document.item.sentence.item" and event=="end_map" and keep:
                        assert sid is not None and text_ is not None
                        sentences.append((sid,text_))
                    elif path=="document.item" and event=="end_map" and keep:
                        yield did,genre,sentences

def subject_stem(word):
    end=len(word)
    while end and not ("가"<=word[end-1]<="힣"):
        end-=1
    clean=word[:end]
    if len(clean)<2 or any(not ("가"<=ch<="힣") for ch in clean):
        return None
    if clean[-1] in ("은","는","이","가"):
        return clean[:-1]
    return None

def previous_tail(word):
    for ch in reversed(word or ""):
        if "가"<=ch<="힣":
            return ch
    return None

def raw_events(did,genre,sentences):
    first=prior=current=last=None
    writes=0
    for sid,form in sentences:
        cursor=0
        for word in form.split():
            begin=form.find(word,cursor)
            assert begin>=0
            cursor=begin+len(word)
            if "가"<=word[0]<="힣":
                yield {"document_id":did,"genre":genre,"y":word[0],"token":word,
                       "tail":previous_tail(last),"prev":last,
                       "subject":current,"first_subject":first,
                       "previous_subject":prior,"subject_writes_seen":writes,
                       "sentence_id":sid,"begin":begin}
            stem=subject_stem(word)
            if stem is not None:
                if first is None:
                    first=stem
                elif current is not None:
                    prior=current
                current=stem
                writes+=1
            last=word

def prob(m,e):
    y=e["y"]
    p=(m["global"].get(y,0)+.1)/(m["total"]+.1*11172)
    def post(name,old,strength):
        key=e[name]
        if key is None:
            return old
        n=m["sizes"][name].get(key,0)
        if n==0:
            return old
        return (m["counts"][name][key].get(y,0)+strength*old)/(n+strength)
    p=post("tail",p,50.)
    p=post("prev",p,20.)
    return p,{k:post(k,p,20.) for k in ("subject","first_subject","previous_subject")}

def assert_close(a,b,where):
    if isinstance(a,dict) and isinstance(b,dict):
        assert set(a)==set(b),where
        for k in a:
            assert_close(a[k],b[k],where+"/"+str(k))
    elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        assert len(a)==len(b),where
        for x,y in zip(a,b):
            assert_close(x,y,where)
    elif isinstance(a,float) or isinstance(b,float):
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7),where
    else:
        assert a==b,where

def main():
    tic=time.perf_counter()
    lock=json.loads((ROOT/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    result=json.loads((ROOT/"RESULT.json").read_text(encoding="utf8"))
    assert file_hash(SOURCE)==lock["source_sha256"]
    assert file_hash(B11/"DEV_CASES.jsonl")==lock["b11_cases_sha256"]
    assert file_hash(B13/"MODEL.pkl")==lock["b13_model_sha256"]
    assert file_hash(B13/"RESULT.json")==lock["b13_result_sha256"]
    assert file_hash(B13/"EVAL_EVENTS.jsonl")==lock["b13_eval_events_sha256"]
    for name,sha in lock["files"].items():
        assert file_hash(ROOT/name)==sha
    with (B13/"MODEL.pkl").open("rb") as f:
        model=pickle.load(f)
    ref=json.loads((B13/"RESULT.json").read_text(encoding="utf8"))
    labels,counts=get_labels()
    assert_close(dict(counts),result["gold_counts"],"gold")
    groups=defaultdict(Counter)
    docs={}
    align=Counter()
    sample=None
    with (B13/"EVAL_EVENTS.jsonl").open(encoding="utf8") as frozen:
        for did,genre,sentences in docs_from_zip():
            yes=labels[did]["yes"]
            other=labels[did]["other"]
            found=set()
            d={"genre":genre,"pos_n":0,"pos_first":0.,"pos_current":0.,
               "bg_n":0,"bg_first":0.,"bg_current":0.}
            for e in raw_events(did,genre,sentences):
                if sample is None:
                    sample=e.copy()
                stored=json.loads(frozen.readline())
                stripped={k:v for k,v in e.items() if k not in ("sentence_id","begin")}
                assert stored==stripped,"frozen event/state mismatch"
                p,features=prob(model,e)
                values={"base_bits":-math.log2(p),
                        "current_bits":-math.log2(.75*p+.25*features["subject"]),
                        "first_bits":-math.log2(.75*p+.25*features["first_subject"]),
                        "previous_bits":-math.log2(.75*p+.25*features["previous_subject"])}
                site=(e["sentence_id"],e["begin"])
                if site in yes:
                    label="POS"
                    found.add(site)
                    d["pos_n"]+=1
                    d["pos_first"]+=values["first_bits"]
                    d["pos_current"]+=values["current_bits"]
                elif site in other:
                    label="OTHER_ZA"
                else:
                    label="BACKGROUND"
                    d["bg_n"]+=1
                    d["bg_first"]+=values["first_bits"]
                    d["bg_current"]+=values["current_bits"]
                for name in ("ALL",label,f"{genre}/{label}"):
                    groups[name]["events"]+=1
                    for k,v in values.items():
                        groups[name][k]+=v
                align["targets"]+=1
            align["positive_expected"]+=len(yes)
            align["positive_aligned"]+=len(found)
            align["positive_unaligned"]+=len(yes-found)
            align["positive_documents"]+=int(d["pos_n"]>0)
            docs[did]=d
        assert not frozen.readline()
    assert_close(dict(align),result["alignment"],"alignment")
    assert_close({k:dict(v) for k,v in groups.items()},result["groups"],"groups")
    assert len(docs)==result["eval_documents"]
    rows=[json.loads(line) for line in (ROOT/"EVAL_BY_DOC.jsonl").open(encoding="utf8")]
    assert len(rows)==len(docs)
    for row in rows:
        did=row.pop("document_id")
        assert_close(row,docs[did],"document")
    for k in ("base_bits","current_bits","first_bits","previous_bits"):
        assert math.isclose(groups["ALL"][k],ref["eval_groups"]["all"][k],
                            rel_tol=1e-10,abs_tol=1e-5)
    pos=groups["POS"]
    bg=groups["BACKGROUND"]
    gp=(pos["first_bits"]-pos["current_bits"])/pos["events"]
    gb=(bg["first_bits"]-bg["current_bits"])/bg["events"]
    gains={"POS_FIRST-CURRENT":gp,"BACKGROUND_FIRST-CURRENT":gb,
           "POS_MINUS_BACKGROUND":gp-gb}
    assert_close(gains,result["gain_bits_per_target"],"gains")
    rng=random.Random(1410)
    cohorts=defaultdict(list)
    for d in docs.values():
        cohorts[d["genre"]].append(d)
    samples={"POS_FIRST-CURRENT":[],"POS_MINUS_BACKGROUND":[]}
    for _ in range(1000):
        draw=[]
        for cohort in cohorts.values():
            draw.extend(cohort[rng.randrange(len(cohort))] for __ in cohort)
        pn=sum(x["pos_n"] for x in draw)
        bn=sum(x["bg_n"] for x in draw)
        a=sum(x["pos_first"]-x["pos_current"] for x in draw)/pn
        b=sum(x["bg_first"]-x["bg_current"] for x in draw)/bn
        samples["POS_FIRST-CURRENT"].append(a)
        samples["POS_MINUS_BACKGROUND"].append(a-b)
    ci={k:{"lower_2p5":sorted(v)[24],"upper_97p5":sorted(v)[974]}
        for k,v in samples.items()}
    assert_close(ci,result["bootstrap_95pct"],"bootstrap")
    if pos["events"]<500 or align["positive_documents"]<30:
        status="INCONCLUSIVE_SAMPLE"
    elif (gp>=.010 and gp-gb>=.010 and
          ci["POS_FIRST-CURRENT"]["lower_2p5"]>0 and
          ci["POS_MINUS_BACKGROUND"]["lower_2p5"]>0):
        status="RELATION_SITE_SIGNAL"
    elif gp>0 or gp-gb>0:
        status="LIMITED_SIGNAL"
    else:
        status="NO_RELATION_SITE_GAIN"
    assert status==result["status"]
    # Explicit legal 11,172-way sum on a real prefix.
    sums=[0.,0.,0.,0.]
    assert sample is not None
    for code in range(0xAC00,0xD7A4):
        sample["y"]=chr(code)
        p,features=prob(model,sample)
        sums[0]+=p
        sums[1]+=.75*p+.25*features["subject"]
        sums[2]+=.75*p+.25*features["first_subject"]
        sums[3]+=.75*p+.25*features["previous_subject"]
    assert all(abs(x-1.)<1e-8 for x in sums)
    audit={"audit":"PASS","seconds":time.perf_counter()-tic,
           "eval_targets":align["targets"],"aligned_pos":align["positive_aligned"],
           "legal_probability_sums":sums,"holdout_forms_materialized":False}
    (ROOT/"AUDIT.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print(json.dumps(audit))

if __name__=="__main__":
    main()
