"""Exploratory, post-result recency-versus-genre analysis; no model selection."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (HERE/"TUNE_ROWS.jsonl").read_text(encoding="utf8").splitlines()]
primary = [r for r in rows if r["unseen_pair"] and r["seen_predicate"]]
cross = defaultdict(Counter)
for r in primary:
    cross[(r["genre"], r["last_role"])][r["label"]] += 1


def estimate(selected, seed, suffix):
    by_doc = defaultdict(lambda: [0, 0.])
    for r in selected:
        d = by_doc[r["document_id"]]
        d[0] += 1
        d[1] += r["scores"]["GENRE"][suffix]-r["scores"]["RECENCY"][suffix]
    docs = list(by_doc.values())
    mean = sum(d[1] for d in docs)/sum(d[0] for d in docs)
    rng = random.Random(seed)
    trials = []
    for _ in range(1000):
        sample = [docs[rng.randrange(len(docs))] for __ in docs]
        trials.append(sum(d[1] for d in sample)/sum(d[0] for d in sample))
    trials.sort()
    return {"events": len(selected), "documents": len(docs), "gain": mean,
            "bootstrap_95pct": [trials[24], trials[974]]}


positives = [r for r in primary if r["label"] != "NONE"]
result = {
    "status": "POSTHOC_EXPLORATORY",
    "positive_recency_vs_genre": estimate(positives, 1711, "positive_bits"),
    "all_event_recency_vs_genre": estimate(primary, 1712, "all_bits"),
    "genre_last_role_crosstab": {
        genre+":"+last: dict(counts)
        for (genre, last), counts in sorted(cross.items())
    },
    "claim_boundary": "Existing TUNE rows, question chosen after primary result; not a preregistered success gate",
}
(HERE/"POSTHOC_RECENCY.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                       encoding="utf8")
print(json.dumps(result, ensure_ascii=False))
