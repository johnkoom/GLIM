"""Post-registered initialization-confound control, using the same component."""
from __future__ import annotations

import json
import math
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import evidence_credit as m
import run_check as harness

HERE = Path(__file__).resolve().parent
RATES = (55, 65, 75, 85)


def make_rows(rate, phase):
    rng = random.Random(9101 if phase == "CAL" else 9201)
    rows = []
    for group, cues in enumerate(("가고구기", "나노누니")):
        major, minor = ("가", "나") if group == 0 else ("나", "가")
        yes = rate * 80 // 100
        assert yes * 100 == rate * 80
        targets = [major] * yes + [minor] * (80 - yes)
        rng.shuffle(targets)
        rows.extend({"event_id": f"FOLLOWUP/{rate}/{phase}/{group}/{i}", "cue": cues[i % 4], "target": y}
                    for i, y in enumerate(targets))
    rng.shuffle(rows)
    return rows


def main():
    if (HERE / "FOLLOWUP_STARTED.json").exists():
        raise SystemExit("Follow-up already started; do not repeat automatically")
    started = time.perf_counter()
    original = json.loads((HERE / "RESULT.json").read_text(encoding="utf-8"))
    audit = json.loads((HERE / "POST_RUN_AUDIT.json").read_text(encoding="utf-8"))
    elapsed_before = original["elapsed_seconds_before_result_serialization"] + audit["audit_elapsed_seconds"]
    count = original["prediction_event_calls"]
    harness.write_json("FOLLOWUP_STARTED.json", {"started_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": harness.sha(HERE / "FOLLOWUP_CONTRACT.md"),
        "code_sha256": harness.sha(__file__), "prior_result_sha256": harness.sha(HERE / "RESULT.json"),
        "component_sha256": harness.sha(HERE / "evidence_credit.py"), "post_registered": True})
    results, fit_states = {}, {}
    report = {"status": "INCONCLUSIVE", "post_registered_after_initialization_confound": True,
              "natural_training_or_scoring_calls": 0, "gpu_calls": 0}
    def checkpoint():
        if elapsed_before + time.perf_counter() - started >= 30 or harness.peak_memory() >= 192 * 2**20:
            raise RuntimeError("Cumulative time or peak memory budget reached")
        if count > 12000 or sum(p.stat().st_size for p in HERE.iterdir() if p.is_file()) >= 16 * 2**20:
            raise RuntimeError("Cumulative event or disk budget reached")
    try:
        assert harness.sha(HERE / "evidence_credit.py") == original["hashes"]["evidence_credit.py"]
        source_state = json.loads((HERE / "SOURCE_LEDGER.json").read_text(encoding="utf-8"))
        for rate in RATES:
            rows = make_rows(rate, "CAL")
            harness.write_records(f"FOLLOWUP_CAL_{rate}.jsonl", rows)
            model = m.CreditLearner(m.EvidenceLedger.restore(source_state))
            initial = model.alpha
            for row in rows:
                ticket = model.predict(row["event_id"], row["cue"])
                model.credit(ticket, row["target"])
                count += 1
                assert model.cumulative_bits <= model.base_bits + 1 + 1e-7
            fit_states[rate] = model.snapshot()
            harness.write_json(f"FOLLOWUP_STATE_{rate}.json", model.snapshot())
            results[rate] = {"initial_alpha": initial, "learned_alpha": model.alpha,
                             "calibration_events": len(rows), "batch_check": harness.batch_check(m, model, rows)}
            checkpoint()
        harness.write_json("FOLLOWUP_MODEL_LOCK.json", {"status": "FROZEN_BEFORE_EVALUATION_GENERATION",
            "states": {rate: harness.sha(HERE / f"FOLLOWUP_STATE_{rate}.json") for rate in RATES}})
        for rate in RATES:
            rows = make_rows(rate, "EVAL")
            harness.write_records(f"FOLLOWUP_EVAL_{rate}.jsonl", rows)
            model = m.CreditLearner.restore(fit_states[rate])
            state_hash = m.digest(model.snapshot())
            losses = {k: [] for k in ("BASE", "INITIAL_FROZEN", "LEARNED_FROZEN")}
            for row in rows:
                key, y = m.cue_key(row["cue"]), row["target"]
                probs = {"BASE": m.base_probability(y),
                         "INITIAL_FROZEN": m.mixture_probability(results[rate]["initial_alpha"], model.ledger.read(key), y),
                         "LEARNED_FROZEN": model.frozen_probability(row["cue"], y)}
                for k, p in probs.items():
                    losses[k].append(-math.log2(p))
                count += 1
            assert m.digest(model.snapshot()) == state_hash
            values = {k: math.fsum(v) / len(rows) for k, v in losses.items()}
            results[rate].update({"evaluation_events": len(rows), "bits_per_target": values,
                                 "gain_vs_initial": values["INITIAL_FROZEN"] - values["LEARNED_FROZEN"],
                                 "gain_vs_base": values["BASE"] - values["LEARNED_FROZEN"], "evaluation_state_unchanged": True})
            checkpoint()
        gates = {"weak_rule_downweighted": results[55]["learned_alpha"] < results[55]["initial_alpha"],
                 "stronger_rules_upweighted": all(results[r]["learned_alpha"] > results[r]["initial_alpha"] for r in RATES[1:]),
                 "confidence_monotone": all(results[a]["learned_alpha"] < results[b]["learned_alpha"] for a, b in zip(RATES, RATES[1:])),
                 "every_case_beats_initial_frozen": all(results[r]["gain_vs_initial"] > 0 for r in RATES)}
        assert harness.sha(HERE / "RESULT.json") == audit["result_sha256"]
        report.update({"status": "LIMITED_SIGNAL_IDENTIFIABLE_CALIBRATION" if all(gates.values()) else "NO_GAIN_IN_SCOPE",
                       "cases": results, "gates": gates, "original_result_unchanged": True,
                       "component_unchanged": harness.sha(HERE / "evidence_credit.py") == original["hashes"]["evidence_credit.py"]})
    except Exception:
        report.update({"status": "STOPPED_IMPLEMENTATION_OR_BUDGET", "error": traceback.format_exc(), "partial_cases": results})
    report["followup_elapsed_seconds_before_result"] = time.perf_counter() - started
    report["cumulative_diagnostic_and_audit_seconds"] = elapsed_before + report["followup_elapsed_seconds_before_result"]
    report["peak_working_set_bytes"] = harness.peak_memory()
    report["cumulative_peak_working_set_bytes"] = max(report["peak_working_set_bytes"], original["peak_working_set_bytes"])
    report["cumulative_prediction_events"] = count
    report["energy_measured"] = False
    report["input_and_code_hashes"] = {p.name: harness.sha(p) for p in HERE.iterdir() if p.is_file() and (p.name.startswith("FOLLOWUP_") or p.name in ("evidence_credit.py", "check_initialization_control.py"))}
    harness.write_json("FOLLOWUP_RESULT.json", report)
    print(json.dumps({k: report[k] for k in ("status", "cumulative_diagnostic_and_audit_seconds", "cumulative_prediction_events")}, ensure_ascii=False))
    return 1 if report["status"].startswith("STOPPED") else 0


if __name__ == "__main__":
    raise SystemExit(main())
