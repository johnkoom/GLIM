"""Post-result descriptive breakdown of S/O argument span conflation on FIT."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("b18_locked", HERE/"run.py")
b18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b18)

same_only_labels = Counter()
distinct_label_pairs = Counter()
same_widths = []
same_distances = []
matched = both = same_only = distinct = 0
for _, _, sentences in b18.documents():
    for sentence in sentences[:-1]:
        raw = b18.raw_event(sentence["form"])
        if raw is None:
            continue
        index = b18.srl_index(sentence, Counter())
        cell = index.get(raw["predicate_begin"])
        if cell is None:
            continue
        matched += 1
        s, _ = b18.matching(raw["S"][1], cell["args"])
        o, _ = b18.matching(raw["O"][1], cell["args"])
        if not s or not o:
            continue
        both += 1
        different = [(a[2], b[2]) for a in s for b in o if a[:2] != b[:2]]
        if different:
            distinct += 1
            distinct_label_pairs.update(set(different))
        else:
            same_only += 1
            shared = s & o
            same_only_labels.update({x[2] for x in shared})
            same_widths.extend([x[1]-x[0] for x in shared])
            same_distances.append(raw["predicate_begin"]-min(raw["S"][1][0],
                                                               raw["O"][1][0]))
result = {
    "status": "POSTHOC_DESCRIPTIVE",
    "matched_predicate": matched,
    "both_contained": both,
    "same_span_only": same_only,
    "distinct_spans": distinct,
    "same_span_labels": dict(same_only_labels),
    "distinct_label_pairs": [
        {"S": a, "O": b, "events": n}
        for (a,b), n in distinct_label_pairs.most_common()
    ],
    "same_span_width_median_chars": (
        sorted(same_widths)[len(same_widths)//2] if same_widths else None
    ),
    "same_span_role_to_predicate_distance_median_chars": (
        sorted(same_distances)[len(same_distances)//2] if same_distances else None
    ),
    "claim_boundary": "Explanatory FIT reuse after B-18 result; not a preregistered improvement test",
}
(HERE/"POSTHOC_JOINT.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),
                                       encoding="utf8")
print(json.dumps({k:v for k,v in result.items() if k!="distinct_label_pairs"}))
print(json.dumps(result["distinct_label_pairs"][:10],ensure_ascii=False))
