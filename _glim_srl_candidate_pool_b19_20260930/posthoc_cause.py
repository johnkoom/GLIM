"""Descriptive decomposition of frozen B-19 AGT/THM opportunity misses."""
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
B18 = HERE.parent / "_glim_srl_surface_precision_b18_20260930"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    b18 = load("posthoc_frozen_b18", B18 / "run.py")
    b19 = load("posthoc_frozen_b19", HERE / "run.py")
    lock = json.loads((HERE / "SOURCE_LOCK.json").read_text(encoding="utf8"))
    assert b18.digest(b18.SOURCE) == lock["source_sha256"]
    assert b18.digest(B18 / "run.py") == lock["b18_run_sha256"]
    assert b18.digest(HERE / "run.py") == lock["run_sha256"]
    frozen = json.loads((HERE / "RESULT.json").read_text(encoding="utf8"))
    categories = Counter()
    by_genre = defaultdict(Counter)
    cross = Counter()
    for _, genre, sentences in b18.documents():
        for sent in sentences[:-1]:
            form = sent["form"]
            words = list(b18.TOKEN.finditer(form))
            if not words:
                continue
            final_begin = words[-1].start()
            idx = b18.srl_index(sent, Counter())
            cell = idx.get(final_begin)
            if cell is None:
                continue
            args = cell["args"]
            agt_gold = any(l == "AGT" and b <= final_begin for _,b,l in args)
            thm_gold = any(l == "THM" and b <= final_begin for _,b,l in args)
            if not (agt_gold and thm_gold):
                continue
            begin, ss, oo = b19.pool(form, b18)
            if not ss:
                cross["no_S_candidate"] += 1
            if not oo:
                cross["no_O_candidate"] += 1
            if begin != final_begin:
                category = "NO_PREDICATE_CANDIDATE"
            else:
                n, _, directed = b19.pair_result(ss, oo, args)
                if directed:
                    category = "MATCH"
                elif n == 0:
                    category = "NO_LEGAL_PAIR"
                else:
                    s_hits = [b19.contained(span, args) for _,span in ss]
                    o_hits = [b19.contained(span, args) for _,span in oo]
                    s_agt = any(any(l == "AGT" for _,_,l in hit) for hit in s_hits)
                    o_thm = any(any(l == "THM" for _,_,l in hit) for hit in o_hits)
                    if not s_agt:
                        category = "S_NOT_IN_AGT"
                    elif not o_thm:
                        category = "O_NOT_IN_THM"
                    else:
                        category = "BOTH_PRESENT_BUT_NO_LEGAL_DISTINCT_PAIR"
            categories[category] += 1
            by_genre[genre][category] += 1
    assert sum(categories.values()) == frozen["counts"]["gold_final_AGT_THM"]
    assert categories["MATCH"] == frozen["counts"]["gold_oracle_AGT_THM"]
    output = {"status": "DESCRIPTIVE_POSTHOC", "gold_opportunities": sum(categories.values()),
              "categories": dict(categories), "candidate_absence_nonexclusive": dict(cross),
              "by_genre": {k:dict(v) for k,v in sorted(by_genre.items())},
              "claim_boundary": "Frozen-rule FIT cause description; not an independent learned prediction test"}
    (HERE / "POSTHOC_CAUSE.json").write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(output,ensure_ascii=False))


if __name__ == "__main__":
    main()
