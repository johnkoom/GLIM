"""Independent B-13b full-token source/state/count/loss audit."""
import hashlib
import json
import math
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE=Path(__file__).resolve().parent
B12=HERE.parent/"_glim_role_register_b12_20260930"
SOURCE=Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
FEATURES=("tail","prev","subject","first_subject","previous_subject")
OPTIONS=(0.,.25,.5)
MEMBERS=(("NXML2502512313.json","newspaper"),("SXML2502512312.json","dialogue"))

def file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def part(docid):
    if hashlib.sha256(("GLIM-B10:"+docid).encode()).digest()[0]%5==0:
        return "HOLDOUT"
    return ("EVAL","TUNE","FIT","FIT","FIT")[hashlib.sha256(("GLIM-B12:"+docid).encode()).digest()[0]%5]

def documents():
    with zipfile.ZipFile(SOURCE) as z:
        for member,genre in MEMBERS:
            with z.open(member) as f:
                did=None
                forms=[]
                allowed=False
                for prefix,event,value in ijson.parse(f):
                    if prefix=="document.item" and event=="start_map":
                        did,forms,allowed=None,[],False
                    elif prefix=="document.item.id" and event=="string":
                        did=value
                        allowed=part(did)!="HOLDOUT"
                    elif prefix=="document.item.sentence.item.form" and event=="string":
                        if allowed:
                            forms.append(value)
                    elif prefix=="document.item" and event=="end_map" and allowed:
                        yield did,genre,forms

def marker(token):
    idx=len(token)
    while idx and not ("가"<=token[idx-1]<="힣"):
        idx-=1
    part_=token[:idx]
    if len(part_)>=2 and all("가"<=c<="힣" for c in part_):
        if part_[-1] in ("은","는","이","가"):
            return part_[:-1]
    return None

def tail(word):
    if word is None:
        return None
    for char in word[::-1]:
        if "가"<=char<="힣":
            return char
    return None

def training_events(did,genre,forms):
    recent=[]
    current=None
    current_at=None
    first=None
    previous=None
    writes=0
    word_index=0
    for sentence in forms:
        for word in sentence.split():
            if "가"<=word[0]<="힣":
                yield {"document_id":did,"genre":genre,"y":word[0],"token":word,
                       "tail":tail(recent[0]) if recent else None,
                       "prev":recent[0] if recent else None,
                       "subject":current,"first_subject":first,
                       "previous_subject":previous,"subject_writes_seen":writes}
            stem=marker(word)
            if stem is not None:
                if first is None:
                    first=stem
                elif current is not None:
                    previous=current
                current=stem
                current_at=word_index
                writes+=1
            recent.insert(0,word)
            if len(recent)>3:
                recent.pop()
            word_index+=1

def attach(rows):
    did=None
    first=previous=last=last_age=None
    writes=0
    for line in rows:
        e=json.loads(line)
        if did!=e["document_id"]:
            did=e["document_id"]
            first=previous=last=last_age=None
            writes=0
        subject=e["subject"]
        age=e["subject_age"]
        if subject is not None:
            if first is None:
                first=subject
                writes+=1
            elif last is not None:
                if subject!=last or age<=last_age:
                    previous=last
                    writes+=1
        e["first_subject"]=first
        e["previous_subject"]=previous
        e["subject_writes_seen"]=writes
        last,last_age=subject,age
        yield e

def empty_model():
    return {"global":Counter(),"total":0,
            "counts":{name:defaultdict(Counter) for name in FEATURES},
            "sizes":{name:Counter() for name in FEATURES}}

def put(model,e):
    y=e["y"]
    model["global"][y]+=1
    model["total"]+=1
    for name in FEATURES:
        key=e[name]
        if key is not None:
            model["counts"][name][key][y]+=1
            model["sizes"][name][key]+=1

def model_hash(m):
    h=hashlib.sha256()
    def item(a):
        h.update(json.dumps(a,ensure_ascii=False,separators=(",",":")).encode()+b"\n")
    item(["total",m["total"]])
    for y,n in sorted(m["global"].items()):
        item(["global",y,n])
    for name in sorted(FEATURES):
        for key,dist in sorted(m["counts"][name].items()):
            for y,n in sorted(dist.items()):
                item([name,key,y,n])
    return h.hexdigest()

def predict(m,e):
    y=e["y"]
    prior=(m["global"].get(y,0)+.1)/(m["total"]+1117.2)
    def smooth(name,p,k):
        value=e[name]
        if value is None:
            return p
        n=m["sizes"][name].get(value,0)
        if not n:
            return p
        return (m["counts"][name][value].get(y,0)+k*p)/(n+k)
    prior=smooth("tail",prior,50.)
    prior=smooth("prev",prior,20.)
    return prior,{x:smooth(x,prior,20.) for x in ("subject","first_subject","previous_subject")}

def compare(a,b,label):
    if isinstance(a,dict) and isinstance(b,dict):
        assert set(a)==set(b),label
        for key in a:
            compare(a[key],b[key],label+"/"+str(key))
    elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        assert len(a)==len(b),label
        for x,y in zip(a,b):
            compare(x,y,label)
    elif isinstance(a,float) or isinstance(b,float):
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7),label
    else:
        assert a==b,label

def main():
    tic=time.perf_counter()
    lock=json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    res=json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    assert file_hash(SOURCE)==lock["source_sha256"]
    assert file_hash(B12/"run.py")==lock["b12_run_sha256"]
    assert file_hash(B12/"RESULT.json")==lock["b12_result_sha256"]
    assert file_hash(B12/"MODEL.pkl")==lock["b12_model_sha256"]
    for name,sha in lock["files"].items():
        assert file_hash(HERE/name)==sha
    m=empty_model()
    fit_docs=Counter()
    source_stats=defaultdict(Counter)
    with (HERE/"TUNE_EVENTS.jsonl").open(encoding="utf8") as tf, \
         (HERE/"EVAL_EVENTS.jsonl").open(encoding="utf8") as ef:
        for did,genre,forms in documents():
            division=part(did)
            source_stats[division]["documents"]+=1
            source_stats[division]["source_form_chars"]+=sum(map(len,forms))
            if division=="FIT":
                fit_docs[genre]+=1
            for e in training_events(did,genre,forms):
                source_stats[division]["targets"]+=1
                if division=="FIT":
                    put(m,e)
                elif division=="TUNE":
                    assert json.loads(tf.readline())==e,"TUNE raw-state mismatch"
                else:
                    assert json.loads(ef.readline())==e,"EVAL raw-state mismatch"
        assert not tf.readline() and not ef.readline()
    compare({k:dict(v) for k,v in source_stats.items()},res["source_stats"],"source stats")
    compare(dict(fit_docs),res["fit_documents"],"FIT documents")
    assert m["total"]==res["fit_targets"]
    assert model_hash(m)==res["model_digest"]
    assert file_hash(HERE/"MODEL.pkl")==res["model_sha256"]
    assert (HERE/"MODEL.pkl").stat().st_size==res["model_bytes"]
    cells={name:sum(map(len,m["counts"][name].values())) for name in FEATURES}
    compare(cells,res["model_cells"],"model cells")
    tune={"FIRST":[0.]*3,"PREVIOUS":[0.]*3}
    n_tune=0
    with (HERE/"TUNE_EVENTS.jsonl").open(encoding="utf8") as f:
        for line in f:
            e=json.loads(line)
            p0,cond=predict(m,e)
            for name,feature in (("FIRST","first_subject"),("PREVIOUS","previous_subject")):
                for i,w in enumerate(OPTIONS):
                    tune[name][i]+=-math.log2((1-w)*p0+w*cond[feature])
            n_tune+=1
    compare(tune,res["tune_losses"],"tune")
    assert n_tune==res["tune_targets"]
    picked={name:min(range(3),key=lambda i:tune[name][i]) for name in tune}
    weights={name:OPTIONS[i] for name,i in picked.items()}
    compare(picked,res["chosen_index"],"indexes")
    compare(weights,res["chosen_weights"],"weights")
    groups=defaultdict(Counter)
    docs=defaultdict(Counter)
    totals=Counter()
    sample=None
    with (HERE/"EVAL_EVENTS.jsonl").open(encoding="utf8") as f:
        for line in f:
            e=json.loads(line)
            if sample is None:
                sample=e.copy()
            p0,cond=predict(m,e)
            measures={"base_bits":-math.log2(p0),
                      "current_bits":-math.log2(.75*p0+.25*cond["subject"]),
                      "first_bits":-math.log2((1-weights["FIRST"])*p0+weights["FIRST"]*cond["first_subject"]),
                      "previous_bits":-math.log2((1-weights["PREVIOUS"])*p0+weights["PREVIOUS"]*cond["previous_subject"])}
            both=e["previous_subject"] is not None
            for name in ("all",e["genre"],"both_active" if both else "previous_absent"):
                groups[name]["events"]+=1
                for key,value in measures.items():
                    groups[name][key]+=value
            d=docs[e["document_id"]]
            d["events"]+=1
            for key,value in measures.items():
                d[key]+=value
            totals["events"]+=1
            totals["both_active"]+=int(both)
            totals["subject_writes_seen_sum"]+=e["subject_writes_seen"]
    compare({k:dict(v) for k,v in groups.items()},res["eval_groups"],"eval groups")
    compare(dict(totals),res["eval_counts"],"eval counts")
    assert len(docs)==res["eval_documents"]
    stored=[json.loads(line) for line in (HERE/"EVAL_BY_DOC.jsonl").open(encoding="utf8")]
    assert len(stored)==len(docs)
    for row in stored:
        did=row.pop("document_id")
        compare(row,dict(docs[did]),"document losses")
    n=totals["events"]
    all_=groups["all"]
    gain={"FIRST-CURRENT":(all_["first_bits"]-all_["current_bits"])/n,
          "PREVIOUS-CURRENT":(all_["previous_bits"]-all_["current_bits"])/n}
    compare(gain,res["gain_bits_per_target"],"gains")
    rng=random.Random(1310)
    values=list(docs.values())
    arr={x:[] for x in gain}
    for _ in range(1000):
        chosen=[values[rng.randrange(len(values))] for __ in values]
        den=sum(d["events"] for d in chosen)
        arr["FIRST-CURRENT"].append(sum(d["first_bits"]-d["current_bits"] for d in chosen)/den)
        arr["PREVIOUS-CURRENT"].append(sum(d["previous_bits"]-d["current_bits"] for d in chosen)/den)
    ci={name:{"lower_2p5":sorted(v)[24],"upper_97p5":sorted(v)[974]} for name,v in arr.items()}
    compare(ci,res["bootstrap_95pct"],"bootstrap")
    if totals["both_active"]<1000:
        status="INCONCLUSIVE_SAMPLE"
    elif all(gain[x]>=.010 and ci[x]["lower_2p5"]>0 for x in gain):
        status="DYNAMIC_UPDATE_SIGNAL"
    elif all(gain[x]<=0 for x in gain):
        status="NO_DYNAMIC_GAIN_IN_SCOPE"
    else:
        status="TOPIC_OR_STALENESS_NOT_EXCLUDED"
    assert status==res["status"]
    # Full legal alphabet normalization at one real prefix.
    assert sample is not None
    sums=[0.,0.,0.,0.]
    for point in range(0xAC00,0xD7A4):
        sample["y"]=chr(point)
        p0,p=predict(m,sample)
        sums[0]+=p0
        sums[1]+=.75*p0+.25*p["subject"]
        sums[2]+=(1-weights["FIRST"])*p0+weights["FIRST"]*p["first_subject"]
        sums[3]+=(1-weights["PREVIOUS"])*p0+weights["PREVIOUS"]*p["previous_subject"]
    assert all(abs(x-1)<1e-8 for x in sums)
    audit={"audit":"PASS","seconds":time.perf_counter()-tic,
           "fit_targets":m["total"],"tune_targets":n_tune,
           "eval_targets":n,"legal_probability_sums":sums,
           "holdout_forms_materialized":False}
    (HERE/"AUDIT.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print(json.dumps(audit))

if __name__=="__main__":
    main()
