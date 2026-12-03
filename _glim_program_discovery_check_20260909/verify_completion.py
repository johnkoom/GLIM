"""Verify saved artifacts and record post-hoc attribution without running a model."""
import ast
import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "GLIM_원문기록프로그램_발견_CPU부품_결과_2026-09-09.md"
START = time.perf_counter()


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, data):
    with (HERE / name).open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


r, lock, audit, started = [load(n) for n in ("RESULT.json", "MODEL_LOCK.json", "INDEPENDENT_AUDIT.json", "RUN_STARTED.json")]
assert all(r["gates"].values())
assert sha(HERE / "MODEL_LOCK.json") == r["model_lock_sha256"]
assert not (HERE / "FAILURE.json").exists()
for path, value in started["hashes"].items():
    assert sha(path) == value
for file in HERE.glob("*.py"):
    ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
links = re.findall(r"\]\((D:/[^)]+)\)", REPORT.read_text(encoding="utf-8"))
assert links and all(Path(p).is_file() for p in links)

max_eos_error = 0.
input_chars, input_docs = 0, 0
for condition, info in lock["conditions"].items():
    base = info["base"]
    eos_p = (base["counts"]["<EOS>"] + 1 / base["omega"]) / (base["total"] + 1)
    for result in r["conditions"][condition]["scores"].values():
        totals = result["totals"]
        eos_bits = -math.log2(eos_p) * totals["eos_count"]
        max_eos_error = max(max_eos_error, abs(eos_bits - totals["eos_bits"]))
        assert abs(totals["raw_bits"] + eos_bits - totals["total_bits"]) < 1e-8
        assert totals["raw_chars"] == 6384 and totals["eos_count"] == 48
    split_ids, split_texts, split_lines = [], [], []
    for split in ("PROPOSAL", "CAL", "EVAL"):
        rows = [json.loads(s) for s in (HERE / f"{condition}_{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(set(d) == {"id", "text"} for d in rows)
        split_ids.append({d["id"] for d in rows})
        split_texts.append({d["text"] for d in rows})
        split_lines.append({line for d in rows for line in d["text"].splitlines()})
        input_chars += sum(len(d["text"]) for d in rows)
        input_docs += len(rows)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert not split_ids[i] & split_ids[j]
        assert not split_texts[i] & split_texts[j]
        assert not split_lines[i] & split_lines[j]
assert input_chars == r["resources"]["generated_raw_chars"] == 41496 and input_docs == 312

base = lock["conditions"]["NULL"]["base"]
score = r["conditions"]["NULL"]["scores"]["BIND"]
first_base = sum(-math.log2((base["counts"].get(q["target"], 0) + 1 / base["omega"]) / (base["total"] + 1))
                 for q in score["query_first"])
first_bind = sum(-math.log2(q["probability"]) for q in score["query_first"])
whole_gain = score["totals"]["base_raw_bits"] - score["totals"]["raw_bits"]
save("NULL_READOUT_ATTRIBUTION.json", {"kind": "post_hoc_read_only_decomposition", "new_model_or_tuning": False,
     "result_sha256": sha(HERE / "RESULT.json"), "query_first_events": len(score["query_first"]),
     "first_base_bits": first_base, "first_bind_bits": first_bind, "first_gain_bits": first_base - first_bind,
     "whole_raw_gain_bits": whole_gain, "other_position_gain_bits": whole_gain - (first_base - first_bind),
     "bind_mixing_weight": sum(lock["conditions"]["NULL"]["models"]["BIND"]["alpha_masses"]),
     "interpretation": "Overall unigram gain is not evidence of correct address binding; first-query-character gain is negative"})
files = sorted(p for p in HERE.iterdir() if p.is_file())
bytes_total = sum(p.stat().st_size for p in files)
assert bytes_total < 24 * 2**20 and max_eos_error < 1e-8
assert audit["resources"]["cumulative_model_char_steps"] < 12000000
seconds = audit["resources"]["cumulative_instrumented_sec"] + time.perf_counter() - START
assert seconds < 120
save("COMPLETION.json", {"status": "COMPLETE_LIMITED_PROGRAM_DISCOVERY_COMPONENT__NULL_BLOCKER_RECORDED",
     "verified_utc": datetime.now(timezone.utc).isoformat(), "report": str(REPORT), "report_sha256": sha(REPORT),
     "files_sha256": {p.name: sha(p) for p in files}, "artifact_files_before_completion": len(files),
     "artifact_bytes_before_completion": bytes_total, "protected_hash_comparisons": len(started["hashes"]),
     "report_local_links_validated": len(links), "raw_documents": input_docs, "raw_chars": input_chars,
     "exact_doc_text_line_split_overlaps": 0, "eos_and_total_scores_max_error_bits": max_eos_error,
     "final_verification_sec": time.perf_counter() - START, "cumulative_instrumented_sec_including_final_verification": seconds,
     "new_natural_training_or_gpu": False, "next_component_prepared_not_executed": "NEXT_COMPONENT_PLAN.md"})
print(json.dumps(load("COMPLETION.json") | {"files_sha256": "saved in artifact"}, ensure_ascii=False))
