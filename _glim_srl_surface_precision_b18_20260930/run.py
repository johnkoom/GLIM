"""B-18 preregistered FIT-only raw surface event versus official SRL spans."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

ROOT = Path(__file__).resolve().parent
B17A = ROOT.parent/"_glim_explicit_role_return_b17a_20260930"
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
TOKEN = re.compile(r"\S+")
PURE = re.compile(r"[가-힣]+\Z")
TRAIL = re.compile(r"[^가-힣]+$")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit(docid):
    if hashlib.sha256(("GLIM-B10:" + docid).encode()).digest()[0] % 5 == 0:
        return False
    return hashlib.sha256(("GLIM-B12:" + docid).encode()).digest()[0] % 5 in (2, 3, 4)


def documents():
    """Selective JSON event assembly; no non-FIT sentence forms/SRL objects retained."""
    with zipfile.ZipFile(SOURCE) as z:
        for member, genre in (("NXML2502512313.json", "newspaper"),
                              ("SXML2502512312.json", "dialogue")):
            with z.open(member) as stream:
                docid, keep, sentences = None, False, None
                sent = role = arg = None
                for prefix, event, value in ijson.parse(stream):
                    if prefix == "document.item" and event == "start_map":
                        docid, keep, sentences = None, False, []
                    elif prefix == "document.item.id" and event == "string":
                        docid, keep = value, fit(value)
                    elif keep and prefix == "document.item.sentence.item" and event == "start_map":
                        sent = {"form": None, "SRL": []}
                    elif keep and prefix == "document.item.sentence.item.form" and event == "string":
                        sent["form"] = value
                    elif keep and prefix == "document.item.sentence.item.SRL.item" and event == "start_map":
                        role = {"predicate": {}, "argument": []}
                    elif keep and prefix.startswith("document.item.sentence.item.SRL.item.predicate.") and event in ("string", "number"):
                        role["predicate"][prefix.rsplit(".", 1)[-1]] = value
                    elif keep and prefix == "document.item.sentence.item.SRL.item.argument.item" and event == "start_map":
                        arg = {}
                    elif keep and prefix.startswith("document.item.sentence.item.SRL.item.argument.item.") and prefix.rsplit(".", 1)[-1] in ("form", "label", "begin", "end") and event in ("string", "number"):
                        arg[prefix.rsplit(".", 1)[-1]] = value
                    elif keep and prefix == "document.item.sentence.item.SRL.item.argument.item" and event == "end_map":
                        role["argument"].append(arg)
                        arg = None
                    elif keep and prefix == "document.item.sentence.item.SRL.item" and event == "end_map":
                        sent["SRL"].append(role)
                        role = None
                    elif keep and prefix == "document.item.sentence.item" and event == "end_map":
                        if sent["form"] is None:
                            raise AssertionError("sentence missing form")
                        sentences.append(sent)
                        sent = None
                    elif prefix == "document.item" and event == "end_map" and keep:
                        yield docid, genre, sentences


def cleaned(token):
    w = TRAIL.sub("", token)
    return w if PURE.fullmatch(w) else None


def raw_event(form):
    matches = list(TOKEN.finditer(form))
    if not matches:
        return None
    last = matches[-1]
    predicate = cleaned(last.group())
    if not predicate or len(predicate) < 2:
        return None
    s = o = None
    for m in matches[:-1]:
        v = cleaned(m.group())
        if v is None or len(v) < 3:
            continue
        span = (m.start(), m.start()+len(v))
        if v[-1] in "은는이가":
            s = (v[:-1], span)
        elif v[-1] in "을를":
            o = (v[:-1], span)
    if s is None or o is None or s[0] == o[0]:
        return None
    return {"predicate": predicate, "predicate_begin": last.start(),
            "predicate_clean_end": last.start()+len(predicate),
            "predicate_raw_end": last.end(),
            "S": s, "O": o}


def valid_span(form, item):
    try:
        a, b = item["begin"], item["end"]
        return (isinstance(a,int) and isinstance(b,int) and 0 <= a < b <= len(form)
                and form[a:b] == item["form"])
    except (KeyError, TypeError):
        return False


def srl_index(sentence, counts):
    form = sentence["form"]
    index = defaultdict(lambda: {"pred_ends": set(), "args": set()})
    for entry in sentence["SRL"]:
        p = entry.get("predicate") or {}
        counts["srl_entries"] += 1
        if not valid_span(form, p):
            counts["invalid_predicate_span"] += 1
            continue
        counts["valid_predicate_entries"] += 1
        cell = index[p["begin"]]
        cell["pred_ends"].add(p["end"])
        for arg in entry.get("argument", []):
            if valid_span(form, arg):
                counts["valid_argument_entries"] += 1
                cell["args"].add((arg["begin"],arg["end"],str(arg.get("label",""))))
            else:
                counts["invalid_argument_span"] += 1
    return index


def matching(sp, args):
    contained = {(a,b,label) for a,b,label in args if a <= sp[0] and sp[1] <= b}
    partial = any(max(a,sp[0]) < min(b,sp[1]) for a,b,_ in args)
    return contained, partial


def score_sentence(sentence, raw, counts, genre_counts, docid, matched_docs, labels):
    form = sentence["form"]
    index = srl_index(sentence, counts)
    if raw is not None:
        counts["raw_events"] += 1
        genre_counts["raw_events"] += 1
        if sentence["SRL"]:
            counts["raw_in_srl_sentence"] += 1
            genre_counts["raw_in_srl_sentence"] += 1
        cell = index.get(raw["predicate_begin"])
        if cell is not None:
            counts["raw_predicate_match"] += 1
            genre_counts["raw_predicate_match"] += 1
            matched_docs.add(docid)
            if raw["predicate_clean_end"] in cell["pred_ends"] or raw["predicate_raw_end"] in cell["pred_ends"]:
                counts["raw_predicate_end_match"] += 1
            s, s_partial = matching(raw["S"][1], cell["args"])
            o, o_partial = matching(raw["O"][1], cell["args"])
            counts["S_argument_contained"] += bool(s)
            counts["O_argument_contained"] += bool(o)
            counts["S_partial_overlap"] += bool(s_partial and not s)
            counts["O_partial_overlap"] += bool(o_partial and not o)
            both_distinct = any((sa,sb)!=(oa,ob) for sa,sb,_ in s for oa,ob,_ in o)
            counts["both_argument_contained"] += bool(s and o)
            counts["both_distinct"] += both_distinct
            genre_counts["both_distinct"] += both_distinct
            counts["S_label_ambiguous"] += len({x[2] for x in s}) > 1
            counts["O_label_ambiguous"] += len({x[2] for x in o}) > 1
            for label in {x[2] for x in s}:
                labels["S"][label] += 1
            for label in {x[2] for x in o}:
                labels["O"][label] += 1
            counts["S_AGT_O_THM"] += bool(
                any(x[2]=="AGT" for x in s) and any(x[2]=="THM" for x in o)
            )
            counts["S_THM_O_AGT"] += bool(
                any(x[2]=="THM" for x in s) and any(x[2]=="AGT" for x in o)
            )
    last = list(TOKEN.finditer(form))
    final_begin = last[-1].start() if last else None
    if final_begin in index:
        cell = index[final_begin]
        args = cell["args"]
        agt = {(a,b,l) for a,b,l in args if l=="AGT" and b <= final_begin}
        thm = {(a,b,l) for a,b,l in args if l=="THM" and b <= final_begin}
        if agt and thm:
            counts["gold_final_AGT_THM"] += 1
            genre_counts["gold_final_AGT_THM"] += 1
            if raw is not None and raw["predicate_begin"] == final_begin:
                counts["gold_core_raw_event"] += 1
                s_all,_ = matching(raw["S"][1],args)
                o_all,_ = matching(raw["O"][1],args)
                if any((sa,sb)!=(oa,ob) for sa,sb,_ in s_all for oa,ob,_ in o_all):
                    counts["gold_core_both_distinct"] += 1
                    genre_counts["gold_core_both_distinct"] += 1
                if any(x in agt for x in s_all) and any(x in thm for x in o_all):
                    counts["gold_core_S_AGT_O_THM"] += 1


def main():
    lock = json.loads((ROOT/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    for key,path in (
        ("source_sha256",SOURCE),
        ("b17a_run_sha256",B17A/"run.py"),
        ("b17a_result_sha256",B17A/"RESULT.json"),
        ("contract_sha256",ROOT/"CONTRACT.md"),
        ("run_sha256",ROOT/"run.py"),
        ("audit_sha256",ROOT/"audit.py"),
        ("watch_sha256",ROOT/"watch.py"),
    ):
        if digest(path)!=lock[key]:
            raise RuntimeError("locked file mismatch: "+key)
    counts = Counter()
    by_genre = defaultdict(Counter)
    labels = {"S": Counter(), "O": Counter()}
    matched_docs = set()
    for did,genre,sentences in documents():
        counts["fit_documents"] += 1
        counts["sentence_pairs"] += max(len(sentences)-1,0)
        for sent in sentences[:-1]:
            score_sentence(sent,raw_event(sent["form"]),counts,by_genre[genre],
                           did,matched_docs,labels)
    b17a = json.loads((B17A/"RESULT.json").read_text(encoding="utf8"))
    if counts["fit_documents"] != b17a["metrics"]["fit_documents"] or counts["raw_events"] != b17a["metrics"]["eligible_events"]:
        raise AssertionError("B-17a raw event reproduction failed")
    counts["raw_predicate_match_documents"] = len(matched_docs)
    fractions = {
        "predicate_match_in_srl_sentence": (
            counts["raw_predicate_match"]/counts["raw_in_srl_sentence"]
            if counts["raw_in_srl_sentence"] else None),
        "both_distinct_given_matched_predicate": (
            counts["both_distinct"]/counts["raw_predicate_match"]
            if counts["raw_predicate_match"] else None),
        "gold_core_both_distinct_capture": (
            counts["gold_core_both_distinct"]/counts["gold_final_AGT_THM"]
            if counts["gold_final_AGT_THM"] else None),
    }
    sufficient = (counts["raw_predicate_match"]>=100
                  and counts["raw_predicate_match_documents"]>=30
                  and all(x is not None for x in fractions.values()))
    high = (sufficient
            and fractions["predicate_match_in_srl_sentence"]>=.60
            and fractions["both_distinct_given_matched_predicate"]>=.40
            and fractions["gold_core_both_distinct_capture"]>=.30)
    status = ("INCONCLUSIVE_ANNOTATION_COVERAGE" if not sufficient else
              "SURFACE_EVENT_ALIGNMENT_HIGH" if high else
              "SURFACE_EVENT_ALIGNMENT_LIMITED")
    result = {
        "experiment":"B-18","status":status,"scope":"fit_only_raw_surface_vs_official_srl",
        "counts":dict(counts),"fractions":fractions,
        "by_genre":{k:dict(v) for k,v in sorted(by_genre.items())},
        "argument_labels":{k:dict(v) for k,v in labels.items()},
        "claim_boundary":"annotation alignment, not absolute semantic precision, LM gain, or GLIM bit ownership",
    }
    (ROOT/"RESULT.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),
                                    encoding="utf8")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
