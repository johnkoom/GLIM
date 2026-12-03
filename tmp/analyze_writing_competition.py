import collections
import json
import math
import statistics
import sys


def quantiles(values):
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p25": ordered[len(ordered) // 4],
        "median": statistics.median(ordered),
        "p75": ordered[(3 * len(ordered)) // 4],
        "max": ordered[-1],
        "mean": round(statistics.mean(ordered), 2),
    }


def load(path):
    rows = []
    with open(path, encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise RuntimeError(f"{path}:{line_no}: {exc}") from exc
    return rows


for path in sys.argv[1:]:
    rows = load(path)
    print(f"\nFILE {path}")
    print("rows", len(rows))
    print("keys", sorted(rows[0]))
    print("sample_shape", {
        key: (sorted(value) if isinstance(value, dict) else type(value).__name__)
        for key, value in rows[0].items()
    })
    id_field = "essay_id" if "essay_id" in rows[0] else "id"
    prompt_field = "prompt_text" if "prompt_text" in rows[0] else "prompt"
    essay_field = "essay_text" if "essay_text" in rows[0] else "essay"
    score_field = "human_score" if "human_score" in rows[0] else "score"
    print("unique_ids", len({row[id_field] for row in rows}))
    print("unique_prompts", len({row[prompt_field] for row in rows}))
    print("prompt_top_counts", collections.Counter(row[prompt_field] for row in rows).most_common(10))
    for field in (prompt_field, essay_field):
        char_lengths = [len(row[field]) for row in rows]
        whitespace_tokens = [len(row[field].split()) for row in rows]
        print(field, "chars", quantiles(char_lengths), "space_tokens", quantiles(whitespace_tokens))
    if score_field in rows[0]:
        domains = ("content", "organization", "expression")
        for domain in domains:
            values = [float(row[score_field][domain]) for row in rows]
            print(domain, "stats", quantiles(values))
            print(domain, "counts", sorted(collections.Counter(values).items()))
        print("score_vectors_top", collections.Counter(
            tuple(float(row[score_field][d]) for d in domains) for row in rows
        ).most_common(15))
