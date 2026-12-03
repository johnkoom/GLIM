"""B-17c independent extraction via B-17b's separately audited reference code."""
import hashlib
import importlib.util
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
B17A = HERE.parent/"_glim_explicit_role_return_b17a_20260930"
B17B = HERE.parent/"_glim_explicit_role_selector_b17b_20260930"
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
spec = importlib.util.spec_from_file_location("b17b_reference", B17B/"audit.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
ARMS = ("GENRE", "RECENCY", "SWAP_RECENCY")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def documents():
    with zipfile.ZipFile(SOURCE) as archive:
        for member, genre in (("NXML2502512313.json", "newspaper"),
                              ("SXML2502512312.json", "dialogue")):
            with archive.open(member) as inp:
                did, location, forms = None, None, None
                for prefix,event,value in ijson.parse(inp):
                    if prefix == "document.item" and event == "start_map":
                        did,location,forms = None,None,[]
                    elif prefix == "document.item.id" and event == "string":
                        did,location = value,reference.split(value)
                    elif prefix == "document.item.sentence.item.form" and event == "string":
                        if did is None:
                            raise AssertionError("form before id")
                        if location in ("FIT","EVAL"):
                            forms.append(value)
                    elif prefix == "document.item" and event == "end_map" and location in ("FIT","EVAL"):
                        yield did,location,genre,forms


def evaluate(row,tables):
    q = reference.probs(row,tables)
    rec = q["RECENCY"]
    selected = {
        "GENRE": q["GENRE"],
        "RECENCY": rec,
        "SWAP_RECENCY": {"S":rec["O"],"O":rec["S"],"NONE":rec["NONE"]},
    }
    y = row["label"]
    return {
        key: {
            "probabilities": p,
            "all_bits": -math.log2(p[y]),
            "positive_bits": (
                -math.log2(p[y]/(p["S"]+p["O"])) if y != "NONE" else None
            ),
        }
        for key,p in selected.items()
    }


def summarize(rows):
    positive = [r for r in rows if r["label"] != "NONE"]
    out = {"events":len(rows),"documents":len({r["document_id"] for r in rows}),
           "S":sum(r["label"]=="S" for r in rows),
           "O":sum(r["label"]=="O" for r in rows),
           "NONE":sum(r["label"]=="NONE" for r in rows)}
    for arm in ARMS:
        a = sum(r["scores"][arm]["all_bits"] for r in rows)
        b = sum(r["scores"][arm]["positive_bits"] for r in positive)
        out[arm+"_all_total_bits"] = a
        out[arm+"_all_bits_per_event"] = a/len(rows) if rows else None
        out[arm+"_positive_total_bits"] = b
        out[arm+"_positive_bits_per_event"] = b/len(positive) if positive else None
    return out


def interval(rows, arm, field, seed):
    by_doc = defaultdict(lambda:[0,0.])
    for r in rows:
        cell = by_doc[r["document_id"]]
        cell[0] += 1
        cell[1] += r["scores"][arm][field]-r["scores"]["RECENCY"][field]
    docs = list(by_doc.values())
    rng = random.Random(seed)
    values = []
    for _ in range(1000):
        picked = [docs[rng.randrange(len(docs))] for __ in docs]
        values.append(sum(x[1] for x in picked)/sum(x[0] for x in picked))
    values.sort()
    return {"lower_2p5":values[24],"upper_97p5":values[974]}


def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and not isinstance(a,bool):
        return isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-8)
    return a==b


def main():
    lock = json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    hashes = {
        k: digest(p)==lock[k] for k,p in (
            ("source_sha256",SOURCE),
            ("b17a_result_sha256",B17A/"RESULT.json"),
            ("b17b_run_sha256",B17B/"run.py"),
            ("b17b_audit_sha256",B17B/"audit.py"),
            ("b17b_result_sha256",B17B/"RESULT.json"),
            ("contract_sha256",HERE/"CONTRACT.md"),
            ("run_sha256",HERE/"run.py"),
            ("audit_sha256",HERE/"audit.py"),
            ("watch_sha256",HERE/"watch.py"),
        )
    }
    fit,evaluation = [],[]
    docs = Counter()
    raw_chars = 0
    for did,location,genre,forms in documents():
        docs[location] += 1
        if location=="EVAL":
            raw_chars += sum(len(s) for s in forms)
        (fit if location=="FIT" else evaluation).extend(
            reference.events(did,genre,forms)
        )
    fit_labels = Counter(r["label"] for r in fit)
    tables = reference.collect(fit)
    pairs = {(r["predicate"],r["subject"],r["object"]) for r in fit}
    preds = {r["predicate"] for r in fit}
    for row in evaluation:
        row["unseen_pair"] = (row["predicate"],row["subject"],row["object"]) not in pairs
        row["seen_predicate"] = row["predicate"] in preds
        row["scores"] = evaluate(row,tables)
    primary = [r for r in evaluation if r["unseen_pair"] and r["seen_predicate"]]
    positive = [r for r in primary if r["label"]!="NONE"]
    all_unseen = [r for r in evaluation if r["unseen_pair"]]
    groups = {"primary_all":summarize(primary),"primary_positive":summarize(positive),
              "all_unseen":summarize(all_unseen),"all_eval":summarize(evaluation)}
    for genre in ("newspaper","dialogue"):
        groups["genre_"+genre] = summarize([r for r in primary if r["genre"]==genre])
    gains = {
        "all_genre_minus_recency": (
            groups["primary_all"]["GENRE_all_total_bits"]-
            groups["primary_all"]["RECENCY_all_total_bits"]
        )/len(primary) if primary else None,
        "positive_genre_minus_recency": (
            groups["primary_positive"]["GENRE_positive_total_bits"]-
            groups["primary_positive"]["RECENCY_positive_total_bits"]
        )/len(positive) if positive else None,
        "positive_swap_minus_recency": (
            groups["primary_positive"]["SWAP_RECENCY_positive_total_bits"]-
            groups["primary_positive"]["RECENCY_positive_total_bits"]
        )/len(positive) if positive else None,
    }
    ci = {
        "all_genre_minus_recency":interval(primary,"GENRE","all_bits",1713),
        "positive_genre_minus_recency":interval(positive,"GENRE","positive_bits",1714),
        "positive_swap_minus_recency":interval(positive,"SWAP_RECENCY","positive_bits",1715),
    } if positive else {}
    enough = (len(primary)>=500 and len(positive)>=80
              and groups["primary_positive"]["S"]>=25
              and groups["primary_positive"]["O"]>=25
              and groups["primary_positive"]["documents"]>=20)
    thresholds = {"all_genre_minus_recency":.010,
                  "positive_genre_minus_recency":.050,
                  "positive_swap_minus_recency":.050}
    if not enough:
        verdict = "INCONCLUSIVE_SAMPLE"
    elif all(gains[k]>=thresholds[k] and ci[k]["lower_2p5"]>0 for k in thresholds):
        verdict = "RECENCY_SOURCE_REPLICATION"
    elif any(x>0 for x in gains.values()):
        verdict = "LIMITED_REPLICATION"
    else:
        verdict = "NO_REPLICATION"
    result = json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    trace = [json.loads(line) for line in (HERE/"EVAL_ROWS.jsonl").read_text(encoding="utf8").splitlines()]
    checks = {
        "split":dict(docs)==result["split_documents"],
        "fit":len(fit)==result["fit_events"] and dict(fit_labels)==result["fit_label_counts"],
        "eval_counts":len(evaluation)==result["eval_events"] and raw_chars==result["eval_raw_characters"],
        "each_eval_row":same(evaluation,trace),
        "groups":same(groups,result["groups"]),
        "gains_and_intervals":same(gains,result["gains_bits_per_event"]) and
                              same(ci,result["document_bootstrap_95pct"]),
        "gate":verdict==result["status"] and enough==result["input_sufficient"],
    }
    output = {"status":"PASS" if all(hashes.values()) and all(checks.values()) else "FAIL",
              "hashes":hashes,"checks":checks,"recounted_eval_events":len(evaluation)}
    (HERE/"AUDIT.json").write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(output))
    if output["status"]!="PASS":
        raise AssertionError("B-17c independent audit failed")


if __name__=="__main__":
    main()
