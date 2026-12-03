"""Bounded mechanism witnesses; never load or rescore natural data."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = ROOT / "_glim_selection_check_20260908"
SELECTOR = PRIOR / "selector_probe.py"
POOL = ROOT / "_glim_rule_birth_check_20260908" / "CANDIDATES_TYPED.jsonl"
CAP_SECONDS = 20
CAP_BYTES = 128 * 1024 * 1024


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(name, value):
    with (HERE / name).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def forbid_natural_reads(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    p = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
    if p.suffix.lower() in (".zip", ".pt", ".pth", ".npz") or p.name in (
        "A.jsonl", "B.jsonl", "C.jsonl", "A_V2.jsonl", "B_V2.jsonl", "C_V2.jsonl"
    ):
        raise RuntimeError(f"Natural/model asset read is outside this diagnostic: {p}")


def saved_audit(selector):
    lock = json.loads((PRIOR / "SELECTION_LOCK.json").read_text(encoding="utf-8"))
    assert sha(SELECTOR) == lock["selector_source_sha256"]
    assert sha(POOL) == lock["pool_sha256"]
    programs = {}
    with POOL.open(encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            if x["index"] in lock["candidate_ids"]:
                programs[x["index"]] = x["program"]
    assert len(programs) == 32
    for p in programs.values():
        # Every derived value is copied from an observed single character, not EOS.
        assert p["rules"][0]["value"][0] == "char"
        assert p["rules"][1]["value"][0] == "latest"
    base = lock["base_B"]
    rows = []
    for arm, table in lock["selection_tables"].items():
        for cid, item in table.items():
            work, score = item["work"], item["selection"]
            eos_delta = score["eos_bits"] - base["eos_bits"]
            eos_reads = round(eos_delta)
            assert abs(eos_delta - eos_reads) < 1e-9
            assert 0 <= eos_reads <= base["paragraphs"]
            char_delta = score["char_bits"] - base["char_bits"]
            source, derived = work["source_rows"], work["derived_rows"]
            # Each event's loss increase is at most one bit at a fixed half mixture.
            min_active_chars = max(0, math.ceil(char_delta - 1e-8))
            rows.append({
                "arm": arm, "candidate_id": int(cid), "mode": programs[int(cid)]["mode"],
                "char_excess_bits_B": char_delta, "eos_excess_bits_B": eos_delta,
                "total_excess_bits_B": score["total_bits"] - base["total_bits"],
                "eos_active_reads_B_inferred": eos_reads,
                "char_active_reads_B_lower_bound": min_active_chars,
                "source_rows_A_B": source, "derived_rows_A_B": derived,
                "source_reuses_A_B_lower_bound": max(0, derived - source),
                "output_write_ref": json.dumps(programs[int(cid)]["rules"][1]["address"]),
                "output_query_ref": json.dumps(programs[int(cid)]["query"]),
            })
    with (HERE / "SAVED_CANDIDATE_AUDIT.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tables = lock["selection_tables"]
    margins = [tables["TRUE"][str(cid)]["selection"]["total_bits"] -
               tables["FIELD_REMOVED"][str(cid)]["selection"]["total_bits"]
               for cid in lock["candidate_ids"]]
    return {
        "candidate_variants": len(rows),
        "true_better_than_field_removed_same_id": sum(d < -1e-9 for d in margins),
        "true_worse_than_field_removed_same_id": sum(d > 1e-9 for d in margins),
        "true_better_than_base": sum(r["total_excess_bits_B"] < -1e-9 for r in rows if r["arm"] == "TRUE"),
        "highlighted": [r for r in rows if r["arm"] == "TRUE" and r["candidate_id"] in (235, 1674, 7470, 8965)],
        "limits": [
            "Source-reuse bound spans A+B and all destinations; it does not establish same-address duplicate votes in B.",
            "Aggregate loss does not recover per-character active reads, q(target), or optimal mixture.",
            "Candidate 1674's zero difference does not by itself prove zero character-query activations.",
            "Same-ID field effects also change coverage and stored evidence; positive relative margins alone do not establish semantic benefit."
        ],
    }


def distinct_origin_counts(engine, address):
    origins = {}
    for rid, (destination, value) in engine.rows.items():
        if rid[1] == 1 and destination == address:
            origin = engine.origins[rid]
            assert origin is not None and engine.rows[origin][1] == value
            if origin in origins:
                assert origins[origin] == value
            origins[origin] = value
    return Counter(origins.values())


def copy_witnesses(selector, checkpoint):
    vm = selector.vm
    program = vm.Program((
        vm.Rule(0, ("mask", vm.char(), "cho", 1, 0), vm.key("source"), vm.char()),
        vm.Rule(1, vm.lit(True), vm.key("output"), vm.latest(vm.key("source")))),
        vm.key("output"), "all")
    address = ("output",)
    fixtures = [(f"copy_{n}", "가" + "🙂" * n + "나🙂", n) for n in (0, 7, 63)]
    fixtures.append(("genuine_repeat", "가가나🙂", None))
    assert sum(len(text) for _, text, _ in fixtures) == 83
    results = []
    for name, text, n in fixtures:
        expected_raw = Counter({"가": n + 1, "나": 1}) if n is not None else Counter({"가": 2, "나": 1})
        expected_origins = Counter({"가": 1, "나": 1}) if n is not None else Counter({"가": 2, "나": 1})
        for mode in ("all", "latest"):
            checkpoint()
            p = replace(program, mode=mode)
            engine = selector.Engine(p)
            records = [{"text": text}]
            contexts, _ = engine.record(records[0], collect=True)
            ref_rows, ref_origins, ref_contexts = selector.reference(p, records)
            assert engine.rows == ref_rows and engine.origins == ref_origins
            assert contexts == ref_contexts[0]
            observed = engine.snapshot(address)
            origin_counts = distinct_origin_counts(engine, address)
            expected = expected_raw if mode == "all" else Counter({"나": 1})
            assert observed == expected and origin_counts == expected_origins
            assert engine.work["source_rows"] == sum(expected_origins.values())
            assert engine.work["derived_rows"] == sum(expected_raw.values())
            # Wrong value-only deduplication must fail to preserve genuine repeated evidence.
            wrong_value_dedup = Counter({c: 1 for c in origin_counts})
            if n is None:
                assert wrong_value_dedup != expected_origins
            results.append({
                "fixture": name, "text": text, "mode": mode,
                "source_rows": engine.work["source_rows"],
                "derived_rows": engine.work["derived_rows"],
                "actual_read_counts": dict(observed),
                "origin_count_reference": dict(origin_counts),
                "q_na_actual": observed["나"] / sum(observed.values()),
                "q_na_origin_reference": origin_counts["나"] / sum(origin_counts.values()),
                "wrong_value_dedup_counts": dict(wrong_value_dedup),
                "full_rows_origins_and_read_contexts_equal_reference": True,
            })
    return {
        "status": "PASS_SCOPED_COPY_MULTIPLICITY_WITNESS",
        "program": {"rules": [repr(r) for r in program.rules], "query": repr(program.query)},
        "fixture_scalars": 83, "scalar_execution_steps_engine_plus_reference": 332,
        "cases": results,
        "scope": "All-mode bag counts can weight derivation residence. This is the specified behavior, not an implementation mismatch; natural causal impact is unmeasured.",
    }


def mixture_witness():
    observed = (Fraction(3, 5), Fraction(2, 5))
    base, expert = (Fraction(1, 2), Fraction(1, 2)), (Fraction(1), Fraction(0))
    def loss(prob):
        assert sum(prob) == 1 and all(p > 0 for p in prob)
        return -sum(float(w) * math.log2(float(p)) for w, p in zip(observed, prob))
    values = []
    for alpha in (Fraction(0), Fraction(1, 2), Fraction(1, 5)):
        p = tuple((1 - alpha) * b + alpha * q for b, q in zip(base, expert))
        values.append({"alpha": str(alpha), "probabilities": [str(x) for x in p], "expected_bits": loss(p)})
    assert values[1]["expected_bits"] > values[0]["expected_bits"] > values[2]["expected_bits"]
    for p in (Fraction(1, 1112065), Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
        assert (p / 2) / p == Fraction(1, 2)
    return {
        "status": "PASS_FIXED_HALF_MIXTURE_COUNTEREXAMPLE",
        "observed_distribution": [str(x) for x in observed], "expert": [str(x) for x in expert],
        "comparisons": values,
        "scope": "Constructed two-outcome distribution; no learned natural mixture, no replay of closed candidates. A loss at alpha=1/2 does not imply every mixture fails.",
        "q_target_zero_half_mixture_penalty_bits": 1,
    }


def main():
    if (HERE / "RUN_STARTED.json").exists():
        raise SystemExit("This diagnostic already started; do not rerun automatically.")
    started = time.perf_counter()
    sys.addaudithook(forbid_natural_reads)
    write_json("RUN_STARTED.json", {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Existing-artifact analysis and synthetic/math witnesses only",
        "contract_sha256": sha(HERE / "CONTRACT.md"), "code_sha256": sha(__file__),
        "cpu_seconds_cap": CAP_SECONDS, "peak_working_set_bytes_cap": CAP_BYTES,
    })
    report = {"status": "INCONCLUSIVE", "natural_data_opened": False, "gpu_calls": 0,
              "natural_training_or_scoring_calls": 0, "new_glim_operation_adopted": False}
    selector = None
    protected = [SELECTOR, PRIOR / "SELECTION_LOCK.json", PRIOR / "RESULT.json",
                 PRIOR / "RESULT_AUDIT.json", PRIOR / "CONTRACT.md", POOL,
                 ROOT / "_glim_rule_birth_check_20260908" / "verify_generator.py",
                 ROOT / "_glim_revision_check_20260907" / "verify_revision.py", ROOT / "glim_encoder.py"]
    before = {str(p): sha(p) for p in protected}
    try:
        audit = json.loads((PRIOR / "RESULT_AUDIT.json").read_text(encoding="utf-8"))
        for p, expected in audit["verified_hashes"].items():
            if p in before:
                assert before[p] == expected, p
        expected_code = {
            ROOT / "glim_encoder.py": "23d3cb94b34a625f158f59c3b8c49328bcd48a8dba4cad68b95cf4ebe90a1184",
            ROOT / "_glim_revision_check_20260907" / "verify_revision.py": "53f285336983b69831523c2238b8853506021c00a0419d0c0d6e11f6fd9eabf0",
            ROOT / "_glim_rule_birth_check_20260908" / "verify_generator.py": "5268806e0aae1ad3c015b1b55b140db6f9484cf72b38c1b97433f517e3f7fdf3",
        }
        for p, expected in expected_code.items():
            assert before[str(p)] == expected, str(p)
        spec = importlib.util.spec_from_file_location("glim_mechanism_prior_selector", SELECTOR)
        selector = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = selector
        spec.loader.exec_module(selector)
        def checkpoint():
            if time.perf_counter() - started >= CAP_SECONDS:
                raise RuntimeError("CPU wall time budget reached")
            peak = selector.peak_working_set()
            if peak is None or peak > CAP_BYTES:
                raise RuntimeError("Peak working set unavailable or above budget")
        checkpoint()
        report["saved_artifact_audit"] = saved_audit(selector)
        checkpoint()
        report["copy_witness"] = copy_witnesses(selector, checkpoint)
        report["mixture_witness"] = mixture_witness()
        after = {str(p): sha(p) for p in protected}
        assert after == before
        checkpoint()
        report.update({"status": "PASS_BOUNDED_MECHANISM_DIAGNOSIS", "protected_inputs_unchanged": True})
    except Exception:
        report.update({"status": "STOPPED_DIAGNOSTIC_ERROR_OR_BUDGET", "error": traceback.format_exc()})
    report["protected_input_hashes"] = before
    report["elapsed_seconds_before_result_serialization"] = time.perf_counter() - started
    report["peak_working_set_bytes"] = selector.peak_working_set() if selector is not None else None
    report["energy_measured"] = False
    report["contract_sha256"] = sha(HERE / "CONTRACT.md")
    report["code_sha256"] = sha(__file__)
    write_json("RESULT.json", report)
    print(json.dumps({k: report[k] for k in ("status", "elapsed_seconds_before_result_serialization", "peak_working_set_bytes")}, ensure_ascii=False))
    return 0 if report["status"] == "PASS_BOUNDED_MECHANISM_DIAGNOSIS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
