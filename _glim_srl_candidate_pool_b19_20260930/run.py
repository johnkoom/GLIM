"""B-19 preregistered FIT-only raw candidate-pair upper bound."""
from __future__ import annotations

import importlib.util
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
B18_DIR = HERE.parent / "_glim_srl_surface_precision_b18_20260930"


def load_b18():
    spec = importlib.util.spec_from_file_location("b19_frozen_b18", B18_DIR / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pool(form, b18):
    words = list(b18.TOKEN.finditer(form))
    if not words:
        return None, [], []
    last = words[-1]
    pred = b18.cleaned(last.group())
    if pred is None or len(pred) < 2:
        return None, [], []
    ss, oo = [], []
    for word in words[:-1]:
        v = b18.cleaned(word.group())
        if v is None or len(v) < 3:
            continue
        row = (v[:-1], (word.start(), word.start() + len(v)))
        if v[-1] in "은는이가":
            ss.append(row)
        elif v[-1] in "을를":
            oo.append(row)
    return last.start(), ss, oo


def contained(span, args):
    return {(a,b,l) for a,b,l in args if a <= span[0] and span[1] <= b}


def pair_result(ss, oo, args):
    """Return number of legal pairs and pairs meeting each evaluation-only condition."""
    s_hits = [contained(span, args) for _, span in ss]
    o_hits = [contained(span, args) for _, span in oo]
    n = distinct = agt_thm = 0
    for i, (s_root, _) in enumerate(ss):
        for j, (o_root, _) in enumerate(oo):
            if s_root == o_root:
                continue
            n += 1
            sh, oh = s_hits[i], o_hits[j]
            distinct += any((a,b) != (x,y) for a,b,_ in sh for x,y,_ in oh)
            agt_thm += any(l == "AGT" and q == "THM" and (a,b) != (x,y)
                           for a,b,l in sh for x,y,q in oh)
    return n, distinct, agt_thm


def bracket(n):
    if n == 1:
        return "1"
    if n <= 4:
        return "2-4"
    if n <= 16:
        return "5-16"
    if n <= 64:
        return "17-64"
    return "65+"


def main():
    b18 = load_b18()
    lock = json.loads((HERE / "SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths = {"source_sha256": b18.SOURCE, "b18_run_sha256": B18_DIR / "run.py",
             "b18_audit_sha256": B18_DIR / "audit.py",
             "b18_result_sha256": B18_DIR / "RESULT.json",
             "contract_sha256": HERE / "CONTRACT.md", "run_sha256": HERE / "run.py",
             "audit_sha256": HERE / "audit.py", "watch_sha256": HERE / "watch.py"}
    for key, path in paths.items():
        if b18.digest(path) != lock[key]:
            raise RuntimeError("locked file mismatch: " + key)
    frozen = json.loads((B18_DIR / "RESULT.json").read_text(encoding="utf8"))
    base = Counter()
    base_genre = defaultdict(Counter)
    base_labels = {"S": Counter(), "O": Counter()}
    base_docs = set()
    count = Counter()
    genre_stats = defaultdict(Counter)
    bands = defaultdict(Counter)
    expanded_docs = set()
    widths = []
    random_sum = random_agt_sum = 0.0
    total_pairs = total_distinct_pairs = total_agt_pairs = 0
    for did, genre, sentences in b18.documents():
        base["fit_documents"] += 1
        base["sentence_pairs"] += max(len(sentences)-1,0)
        for sent in sentences[:-1]:
            form = sent["form"]
            raw = b18.raw_event(form)
            b18.score_sentence(sent, raw, base, base_genre[genre], did, base_docs, base_labels)
            begin, ss, oo = pool(form, b18)
            index = b18.srl_index(sent, Counter())
            words = list(b18.TOKEN.finditer(form))
            final_begin = words[-1].start() if words else None
            cell = index.get(final_begin)
            if cell is None:
                continue
            n, good, agt_good = (pair_result(ss, oo, cell["args"])
                                 if begin == final_begin else (0,0,0))
            if n:
                count["expanded_matched_events"] += 1
                genre_stats[genre]["expanded_matched_events"] += 1
                expanded_docs.add(did)
                count["expanded_oracle_distinct"] += good > 0
                count["expanded_oracle_AGT_THM"] += agt_good > 0
            if raw is not None:
                if not n:
                    raise AssertionError("B-18 matched event missing from pool")
                count["baseline_matched_events"] += 1
                count["oracle_distinct"] += good > 0
                count["oracle_AGT_THM"] += agt_good > 0
                genre_stats[genre]["baseline_matched_events"] += 1
                genre_stats[genre]["oracle_distinct"] += good > 0
                genre_stats[genre]["oracle_AGT_THM"] += agt_good > 0
                widths.append(n)
                total_pairs += n
                total_distinct_pairs += good
                total_agt_pairs += agt_good
                random_sum += good / n
                random_agt_sum += agt_good / n
                b = bracket(n)
                bands[b]["events"] += 1
                bands[b]["oracle_distinct"] += good > 0
                bands[b]["oracle_AGT_THM"] += agt_good > 0
                sh, oh = contained(raw["S"][1], cell["args"]), contained(raw["O"][1], cell["args"])
                last_distinct = any((a,c)!=(x,y) for a,c,_ in sh for x,y,_ in oh)
                last_agt = any(l=="AGT" and q=="THM" and (a,c)!=(x,y)
                               for a,c,l in sh for x,y,q in oh)
                bands[b]["last_distinct"] += last_distinct
                bands[b]["last_AGT_THM"] += last_agt
                count["last_distinct_recomputed"] += last_distinct
                count["last_AGT_THM_recomputed"] += last_agt
            # Same final-predicate gold opportunities as B-18, including no raw pair.
            agt = {(a,b,l) for a,b,l in cell["args"] if l=="AGT" and b <= final_begin}
            thm = {(a,b,l) for a,b,l in cell["args"] if l=="THM" and b <= final_begin}
            if agt and thm:
                count["gold_final_AGT_THM"] += 1
                count["gold_oracle_distinct"] += good > 0
                count["gold_oracle_AGT_THM"] += agt_good > 0
    base["raw_predicate_match_documents"] = len(base_docs)
    if dict(base) != frozen["counts"]:
        raise AssertionError("B-18 full count reproduction failed")
    expected = {"baseline_matched_events": base["raw_predicate_match"],
                "last_distinct_recomputed": base["both_distinct"],
                "last_AGT_THM_recomputed": base["S_AGT_O_THM"],
                "gold_final_AGT_THM": base["gold_final_AGT_THM"]}
    for key, value in expected.items():
        if count[key] != value:
            raise AssertionError("B-18 target reproduction failed: " + key)
    n = count["baseline_matched_events"]
    oracle_rate = count["oracle_distinct"] / n
    last_rate = count["last_distinct_recomputed"] / n
    gold = count["gold_final_AGT_THM"]
    rates = {
        "last_distinct_same_matched": last_rate,
        "oracle_distinct_same_matched": oracle_rate,
        "oracle_minus_last_distinct": oracle_rate-last_rate,
        "last_AGT_THM_same_matched": count["last_AGT_THM_recomputed"] / n,
        "oracle_AGT_THM_same_matched": count["oracle_AGT_THM"] / n,
        "gold_oracle_distinct_capture": count["gold_oracle_distinct"] / gold,
        "gold_oracle_AGT_THM_capture": count["gold_oracle_AGT_THM"] / gold,
        "gold_last_AGT_THM_capture": base["gold_core_S_AGT_O_THM"] / gold,
        "uniform_random_one_pair_distinct_macro": random_sum / n,
        "uniform_random_one_pair_AGT_THM_macro": random_agt_sum / n,
        "all_pairs_distinct_micro": total_distinct_pairs / total_pairs,
        "all_pairs_AGT_THM_micro": total_agt_pairs / total_pairs,
    }
    sample_ok = n >= 100 and len(base_docs) >= 30
    headroom = (sample_ok and oracle_rate >= .50 and oracle_rate-last_rate >= .15
                and rates["gold_oracle_AGT_THM_capture"] >= .50)
    status = ("INCONCLUSIVE_SAMPLE" if not sample_ok else
              "PAIR_ORACLE_HEADROOM" if headroom else "PAIR_ORACLE_LIMITED")
    widths.sort()
    width_stats = {"median": statistics.median(widths),
                   "p90_nearest_rank": widths[math.ceil(.90*n)-1], "max": widths[-1],
                   "total_pairs": total_pairs, "total_distinct_pairs": total_distinct_pairs,
                   "total_AGT_THM_pairs": total_agt_pairs}
    count["expanded_matched_documents"] = len(expanded_docs)
    result = {"experiment": "B-19", "status": status,
              "scope": "FIT_only_candidate_pool_oracle_upper_bound",
              "counts": dict(count), "rates": rates, "pair_width": width_stats,
              "by_pair_count": {k: dict(bands[k]) for k in ("1","2-4","5-16","17-64","65+")},
              "by_genre": {k: dict(v) for k,v in sorted(genre_stats.items())},
              "b18_full_counts_reproduced": True,
              "claim_boundary": "Gold SRL oracle upper bound; not a learned selector, online LM quality, or GLIM-bit gain"}
    (HERE / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"status": status, "counts": result["counts"], "rates": rates,
                      "pair_width": width_stats, "by_pair_count": result["by_pair_count"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
