"""B-13b: corrected full-raw-token first-topic/previous-subject controls."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import pickle
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
B12 = HERE.parent / "_glim_role_register_b12_20260930"
spec = importlib.util.spec_from_file_location("b12_frozen", B12/"run.py")
b12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b12)
FEATURES = ("tail", "prev", "subject", "first_subject", "previous_subject")
OPTIONS = (0., .25, .5)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_events(docid, genre, forms):
    first = previous = subject = last_word = None
    writes = 0
    for form in forms:
        for match in b12.WORD_RE.finditer(form):
            token = match.group()
            if "가" <= token[0] <= "힣":
                yield {"document_id":docid,"genre":genre,"y":token[0],"token":token,
                       "tail":b12.last_hangul(last_word),"prev":last_word,
                       "subject":subject,"first_subject":first,
                       "previous_subject":previous,"subject_writes_seen":writes}
            role,stem = b12.written_role(token)
            if role == "subject":
                if first is None:
                    first=stem
                elif subject is not None:
                    previous=subject
                subject=stem
                writes+=1
            last_word=token


def fresh():
    return {"global": Counter(), "total": 0,
            "counts": {x: defaultdict(Counter) for x in FEATURES},
            "sizes": {x: Counter() for x in FEATURES}}


def learn(m, e):
    y = e["y"]
    m["global"][y] += 1
    m["total"] += 1
    for name in FEATURES:
        key = e[name]
        if key is not None:
            m["counts"][name][key][y] += 1
            m["sizes"][name][key] += 1


def probabilities(m, e):
    y = e["y"]
    p = (m["global"].get(y,0)+.1)/(m["total"]+.1*11172)
    def smooth(feature, prior, strength):
        key = e[feature]
        if key is None:
            return prior
        n = m["sizes"][feature].get(key,0)
        if not n:
            return prior
        return (m["counts"][feature][key].get(y,0)+strength*prior)/(n+strength)
    p = smooth("tail",p,50.)
    p = smooth("prev",p,20.)
    return p, {name:smooth(name,p,20.) for name in
               ("subject","first_subject","previous_subject")}


def normalized_digest(m):
    h=hashlib.sha256()
    def add(row):
        h.update(json.dumps(row,ensure_ascii=False,separators=(",",":")).encode()+b"\n")
    add(["total",m["total"]])
    for y,n in sorted(m["global"].items()):
        add(["global",y,n])
    for feature in sorted(FEATURES):
        for key,dist in sorted(m["counts"][feature].items()):
            for y,n in sorted(dist.items()):
                add([feature,key,y,n])
    return h.hexdigest()


def rows_from_file(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def main():
    tic = time.perf_counter()
    lock = {"source_sha256": digest(b12.SOURCE), "b12_run_sha256": digest(B12/"run.py"),
            "b12_result_sha256": digest(B12/"RESULT.json"),
            "b12_model_sha256": digest(B12/"MODEL.pkl"),
            "files": {name: digest(HERE/name) for name in
                      ("CONTRACT.md","run.py","audit.py","watch.py")}}
    (HERE/"SOURCE_LOCK.json").write_text(json.dumps(lock,indent=2),encoding="utf8")
    m = fresh()
    fit_documents = Counter()
    source_stats=defaultdict(Counter)
    with (HERE/"TUNE_EVENTS.jsonl").open("w",encoding="utf8") as tf, \
         (HERE/"EVAL_EVENTS.jsonl").open("w",encoding="utf8") as ef:
        for did, genre, forms in b12.docs():
            part=b12.partition(did)
            source_stats[part]["documents"]+=1
            source_stats[part]["source_form_chars"]+=sum(map(len,forms))
            if part=="FIT":
                fit_documents[genre] += 1
            for e in raw_events(did,genre,forms):
                source_stats[part]["targets"]+=1
                if part=="FIT":
                    learn(m,e)
                elif part=="TUNE":
                    tf.write(json.dumps(e,ensure_ascii=False,separators=(",",":"))+"\n")
                else:
                    ef.write(json.dumps(e,ensure_ascii=False,separators=(",",":"))+"\n")
    with (HERE/"MODEL.pkl").open("wb") as f:
        pickle.dump(m,f,protocol=pickle.HIGHEST_PROTOCOL)
    tune_loss = {name:[0.]*len(OPTIONS) for name in ("FIRST","PREVIOUS")}
    tune_n = 0
    for e in rows_from_file(HERE/"TUNE_EVENTS.jsonl"):
        p0, p = probabilities(m,e)
        for arm,feature in (("FIRST","first_subject"),("PREVIOUS","previous_subject")):
            for i,weight in enumerate(OPTIONS):
                tune_loss[arm][i] -= math.log2((1-weight)*p0+weight*p[feature])
        tune_n += 1
    chosen_index = {name:min(range(len(OPTIONS)),key=lambda i:tune_loss[name][i])
                    for name in tune_loss}
    weights = {name:OPTIONS[i] for name,i in chosen_index.items()}
    groups = defaultdict(Counter)
    per_doc = defaultdict(Counter)
    total = Counter()
    for e in rows_from_file(HERE/"EVAL_EVENTS.jsonl"):
        p0,p = probabilities(m,e)
        values = {"base_bits":-math.log2(p0),
                  "current_bits":-math.log2(.75*p0+.25*p["subject"]),
                  "first_bits":-math.log2((1-weights["FIRST"])*p0+weights["FIRST"]*p["first_subject"]),
                  "previous_bits":-math.log2((1-weights["PREVIOUS"])*p0+weights["PREVIOUS"]*p["previous_subject"])}
        both = e["previous_subject"] is not None
        tags = ("all",e["genre"],"both_active" if both else "previous_absent")
        for label in tags:
            groups[label]["events"] += 1
            for k,v in values.items():
                groups[label][k] += v
        d = per_doc[e["document_id"]]
        d["events"] += 1
        for k,v in values.items():
            d[k] += v
        total["events"] += 1
        total["both_active"] += int(both)
        total["subject_writes_seen_sum"] += e["subject_writes_seen"]
    b12_result = json.loads((B12/"RESULT.json").read_text(encoding="utf8"))
    for ours,theirs in ((groups["all"]["base_bits"],b12_result["eval"]["groups"]["all"]["base_bits"]),
                        (groups["all"]["current_bits"],b12_result["eval"]["groups"]["all"]["role_bits"])):
        if not math.isclose(ours,theirs,rel_tol=1e-10,abs_tol=1e-5):
            raise AssertionError("B-12 BASE/ROLE reproduction failed")
    n = total["events"]
    gain = {"FIRST-CURRENT":(groups["all"]["first_bits"]-groups["all"]["current_bits"])/n,
            "PREVIOUS-CURRENT":(groups["all"]["previous_bits"]-groups["all"]["current_bits"])/n}
    rng = random.Random(1310)
    vals = list(per_doc.values())
    boot = {name:[] for name in gain}
    for _ in range(1000):
        sample = [vals[rng.randrange(len(vals))] for __ in vals]
        den = sum(x["events"] for x in sample)
        boot["FIRST-CURRENT"].append(sum(x["first_bits"]-x["current_bits"] for x in sample)/den)
        boot["PREVIOUS-CURRENT"].append(sum(x["previous_bits"]-x["current_bits"] for x in sample)/den)
    ci = {name:{"lower_2p5":sorted(x)[24],"upper_97p5":sorted(x)[974]}
          for name,x in boot.items()}
    if total["both_active"]<1000:
        status="INCONCLUSIVE_SAMPLE"
    elif all(gain[x]>=.010 and ci[x]["lower_2p5"]>0 for x in gain):
        status="DYNAMIC_UPDATE_SIGNAL"
    elif all(gain[x]<=0 for x in gain):
        status="NO_DYNAMIC_GAIN_IN_SCOPE"
    else:
        status="TOPIC_OR_STALENESS_NOT_EXCLUDED"
    with (HERE/"EVAL_BY_DOC.jsonl").open("w",encoding="utf8") as f:
        for did in sorted(per_doc):
            f.write(json.dumps({"document_id":did,**per_doc[did]},ensure_ascii=False)+"\n")
    model_cells={name:sum(map(len,table.values())) for name,table in m["counts"].items()}
    result={"status":status,"seconds":time.perf_counter()-tic,
            "source_stats":{k:dict(v) for k,v in source_stats.items()},
            "fit_documents":dict(fit_documents),"fit_targets":m["total"],
            "tune_targets":tune_n,"tune_losses":tune_loss,
            "chosen_weights":weights,"chosen_index":chosen_index,
            "eval_counts":dict(total),"eval_groups":{k:dict(v) for k,v in groups.items()},
            "eval_documents":len(per_doc),"gain_bits_per_target":gain,"bootstrap_95pct":ci,
            "model_cells":model_cells,"model_bytes":(HERE/"MODEL.pkl").stat().st_size,
            "model_sha256":digest(HERE/"MODEL.pkl"),
            "model_digest":normalized_digest(m),"b12_reference_reproduced":True,
            "claim_boundary":"development-only topicality control; no GLIM ownership or full LM BPC"}
    (HERE/"RESULT.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps({"status":status,"seconds":result["seconds"],
                      "chosen_weights":weights,"eval_counts":dict(total),
                      "gain_bits_per_target":gain,"bootstrap_95pct":ci},ensure_ascii=False))


if __name__=="__main__":
    main()
