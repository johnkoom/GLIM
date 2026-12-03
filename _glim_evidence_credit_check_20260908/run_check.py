"""One preregistered CPU component diagnostic; no natural data or models."""
from __future__ import annotations

import ast
import csv
import ctypes
import hashlib
import json
import math
import random
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAP_SECONDS, CAP_MEMORY, CAP_DISK = 30, 192 * 2**20, 16 * 2**20
COUNTS = {"prediction_events": 0}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(name, value):
    with (HERE / name).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def write_records(name, rows):
    with (HERE / name).open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def forbid_assets(event, args):
    if event == "open" and isinstance(args[0], str):
        p = Path(args[0])
        if p.suffix.lower() in (".zip", ".npz", ".pt", ".pth") or p.name in (
            "A.jsonl", "B.jsonl", "C.jsonl", "A_V2.jsonl", "B_V2.jsonl", "C_V2.jsonl"
        ):
            raise RuntimeError("Natural data/model input is outside this component diagnostic")


class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


def peak_memory():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError(ctypes.get_last_error(), "Cannot measure working set")
    return counters.PeakWorkingSetSize


def predict(model, row):
    COUNTS["prediction_events"] += 1
    return model.predict(row["event_id"], row["cue"])


def source_ledger(m, copies):
    obj = m.EvidenceLedger()
    for cue, major, minor in (("가", "가", "나"), ("나", "나", "가")):
        key = m.cue_key(cue)
        for i in range(10):
            obj.observe(f"ref/{cue}/{i}", key, major if i < 9 else minor)
        source = f"ref/{cue}/0"
        for i in range(copies):
            alias = f"copy/{cue}/{i}"
            obj.derive(alias, source)
            source = alias
    return obj


def generated_records(kind, phase, seed):
    rate = {"SIGNAL": 6, "REVERSED": 4, "NOISE": 5}[kind]
    rng, rows = random.Random(seed), []
    for group, cues in enumerate(("가고구기", "나노누니")):
        major, minor = ("가", "나") if group == 0 else ("나", "가")
        targets = [major] * (64 * rate) + [minor] * (640 - 64 * rate)
        rng.shuffle(targets)
        rows.extend({"event_id": f"{kind}/{phase}/{group}/{i}", "cue": cues[i % 4], "target": y}
                    for i, y in enumerate(targets))
    rng.shuffle(rows)
    assert len(rows) == 1280 and len({x["event_id"] for x in rows}) == 1280
    return rows


def logsumexp(values):
    largest = max(values)
    return largest + math.log(math.fsum(math.exp(x - largest) for x in values))


def batch_check(m, learner, records):
    # Independent group-wise likelihood accumulation, not replay of Credit.
    grouped = Counter((m.cue_key(r["cue"]), r["target"]) for r in records)
    terms = []
    for a, prior in zip(m.ALPHAS, m.PRIORS):
        total = math.log(prior)
        for (key, y), n in grouped.items():
            counts = dict(learner.ledger.read(key))
            q = counts.get(y, 0) / sum(counts.values())
            likelihood = (1 - a) * m.base_probability(y) + a * q
            total += n * math.log(likelihood)
        terms.append(total)
    normalizer = logsumexp(terms)
    expected = [x - normalizer for x in terms]
    err = max(abs(a - b) for a, b in zip(expected, learner.log_weights))
    bit_err = abs(-normalizer / math.log(2) - learner.cumulative_bits)
    assert err <= 2e-10 and bit_err <= 1e-7
    assert learner.cumulative_bits <= learner.base_bits + 1 + 1e-7
    return {"posterior_log_weight_max_abs_error": err, "joint_likelihood_bits_error": bit_err,
            "cumulative_excess_bits_vs_base": learner.cumulative_bits - learner.base_bits}


def contract_checks(m, checkpoint):
    clean, copied = source_ledger(m, 0), source_ledger(m, 63)
    key = m.cue_key("가")
    assert clean.read(key) == copied.read(key) == (("가", 9), ("나", 1))
    assert copied.read(key, bag=True) == (("가", 72), ("나", 1))
    snapshot = m.digest(copied.snapshot())
    assert not copied.observe("ref/가/0", key, "가")
    assert not copied.derive("copy/가/0", "ref/가/0")
    assert m.digest(copied.snapshot()) == snapshot
    rejected = []
    for label, action in (
        ("observation_conflict", lambda: copied.observe("ref/가/0", key, "나")),
        ("alias_conflict", lambda: copied.derive("copy/가/0", "ref/가/9")),
        ("dangling_source", lambda: copied.derive("dangling", "absent")),
    ):
        try:
            action()
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError(label)
        assert m.digest(copied.snapshot()) == snapshot
    merged = clean.compose(copied)
    assert merged.snapshot() == copied.snapshot()
    repeated = m.EvidenceLedger()
    repeated.observe("real/1", key, "가")
    repeated.observe("real/2", key, "가")
    repeated.observe("real/3", key, "나")
    assert repeated.read(key) == (("가", 2), ("나", 1))

    fixture = generated_records("SIGNAL", "contracts", 9101)[:64]
    left, right = m.CreditLearner(clean), m.CreditLearner(copied)
    for row in fixture:
        a, b = predict(left, row), predict(right, row)
        assert a.alpha == b.alpha and a.counts == b.counts
        left.credit(a, row["target"])
        right.credit(b, row["target"])
    assert left.log_weights == right.log_weights
    assert left.cumulative_bits == right.cumulative_bits
    old = m.digest(right.snapshot())
    assert not right.credit(b, fixture[-1]["target"])
    assert m.digest(right.snapshot()) == old
    try:
        right.credit(b, "나" if fixture[-1]["target"] == "가" else "가")
    except ValueError:
        rejected.append("feedback_conflict")
    else:
        raise AssertionError("feedback conflict was accepted")
    assert m.digest(right.snapshot()) == old

    left, right = m.CreditLearner(clean), m.CreditLearner(clean)
    for row in fixture[:16]:
        a, b = predict(left, row), predict(right, row)
        assert a == b
        left.credit(a, row["target"])
        right.credit(b, row["target"])
    row = fixture[16]
    a, b = predict(left, row), predict(right, row)
    assert a == b  # Current prediction is made before the changed future label arrives.
    left.credit(a, row["target"])
    right.credit(b, "나" if row["target"] == "가" else "가")
    assert left.alpha != right.alpha
    resumed = m.CreditLearner.restore(json.loads(json.dumps(left.snapshot(), ensure_ascii=False)))
    for row in fixture[17:]:
        a, b = predict(left, row), predict(resumed, row)
        assert a == b
        left.credit(a, row["target"])
        resumed.credit(b, row["target"])
    assert left.snapshot() == resumed.snapshot()

    eps = Fraction(1, 4096)
    assert (1 - eps) + m.OMEGA * eps / m.OMEGA == 1
    for i in range(16):
        alpha = Fraction(i, 16)
        assert (1 - alpha) * 1 + alpha * 1 == 1
        for y in ("가", "나", " ", "🙂", "\u0301", "\U0010ffff", m.EOS):
            assert 0 < m.mixture_probability(float(alpha), copied.read(key), y) <= 1
    missing = m.CreditLearner(copied)
    ticket = predict(missing, {"event_id": "missing/context", "cue": "🙂"})
    before = missing.log_weights[:]
    assert ticket.counts == () and ticket.probability(m.EOS) == m.base_probability(m.EOS)
    missing.credit(ticket, m.EOS)
    assert missing.log_weights == before
    checkpoint()
    return {"status": "PASS_CONTRACTS", "rejected_conflicts": rejected,
            "copy_invariant_counts": dict(copied.read(key)), "bag_counts": dict(copied.read(key, bag=True)),
            "real_repeated_observations": dict(repeated.read(key)),
            "copy_invariant_credit_prefix_events": 64, "future_change_affects_only_later_predictions": True,
            "checkpoint_continuation_equal": True, "same_feedback_is_idempotent": True,
            "legal_mass_exact_by_decomposition": True, "unseen_scalar_and_eos_positive": True,
            "missing_cue_uses_base_without_reweighting": True}


def train(m, ledger, rows, label, trace, checkpoint, initial=None):
    learner = initial or m.CreditLearner(ledger)
    start_bits, start_base, start_alpha = learner.cumulative_bits, learner.base_bits, learner.alpha
    alpha_samples, max_excess = [], -math.inf
    for i, row in enumerate(rows):
        if i % 128 == 0:
            checkpoint()
            alpha_samples.append({"events_in_this_segment": i, "alpha_before": learner.alpha})
        ticket = predict(learner, row)
        p, p0 = ticket.probability(row["target"]), m.base_probability(row["target"])
        trace.writerow([label, row["event_id"], row["cue"], row["target"], ticket.alpha, p, p0])
        learner.credit(ticket, row["target"])
        max_excess = max(max_excess, learner.cumulative_bits - learner.base_bits)
        assert learner.cumulative_bits <= learner.base_bits + 1 + 1e-7
    alpha_samples.append({"events_in_this_segment": len(rows), "alpha_before": learner.alpha})
    return learner, {"events": len(rows), "alpha_start": start_alpha, "alpha_end": learner.alpha,
                     "segment_bits_per_target": (learner.cumulative_bits - start_bits) / len(rows),
                     "segment_base_bits_per_target": (learner.base_bits - start_base) / len(rows),
                     "segment_excess_bits": (learner.cumulative_bits - start_bits) - (learner.base_bits - start_base),
                     "lifetime_excess_bits": learner.cumulative_bits - learner.base_bits,
                     "maximum_lifetime_prefix_excess_bits_in_segment": max_excess,
                     "alpha_samples": alpha_samples}


def evaluate(m, model, rows, label, trace, checkpoint):
    before = m.digest(model.snapshot())
    sums = {k: [] for k in ("BASE", "FIXED_HALF_UNIQUE", "FIXED_HALF_BAG", "LEARNED_UNIQUE")}
    for i, row in enumerate(rows):
        if i % 128 == 0:
            checkpoint()
        COUNTS["prediction_events"] += 1
        key, y = m.cue_key(row["cue"]), row["target"]
        values = {"BASE": m.base_probability(y),
                  "FIXED_HALF_UNIQUE": m.mixture_probability(.5, model.ledger.read(key), y),
                  "FIXED_HALF_BAG": m.mixture_probability(.5, model.ledger.read(key, bag=True), y),
                  "LEARNED_UNIQUE": model.frozen_probability(row["cue"], y)}
        for k, p in values.items():
            sums[k].append(-math.log2(p))
        trace.writerow([label, row["event_id"], row["cue"], y, model.alpha, values["LEARNED_UNIQUE"], values["BASE"]])
    assert m.digest(model.snapshot()) == before
    return {"events": len(rows), "alpha_frozen": model.alpha,
            "bits_per_target": {k: math.fsum(v) / len(rows) for k, v in sums.items()},
            "state_unchanged": True}


def main():
    if (HERE / "RUN_STARTED.json").exists():
        raise SystemExit("This run already started; no automatic rerun")
    started = time.perf_counter()
    sys.addaudithook(forbid_assets)
    write_json("RUN_STARTED.json", {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "Small synthetic provenance and confidence-learning component",
                "contract_sha256": sha(HERE / "CONTRACT.md"), "runner_sha256": sha(__file__),
                "component_sha256": sha(HERE / "evidence_credit.py"),
                "wall_seconds_cap": CAP_SECONDS, "peak_bytes_cap": CAP_MEMORY, "disk_bytes_cap": CAP_DISK})
    report = {"status": "INCONCLUSIVE", "natural_data_opened": False, "gpu_calls": 0,
              "natural_training_or_scoring_calls": 0, "rule_discovery_implemented": False,
              "new_glim_operation_adopted": False}
    protected = [ROOT / "glim_encoder.py", ROOT / "GLIM_DEFAULT_GOAL.md",
                 ROOT / "_glim_selector_mechanism_check_20260908" / "RESULT.json",
                 ROOT / "_glim_selection_check_20260908" / "selector_probe.py",
                 ROOT / "_glim_selection_check_20260908" / "RESULT.json"]
    before = {str(p): sha(p) for p in protected}
    try:
        assert before[str(ROOT / "glim_encoder.py")] == "23d3cb94b34a625f158f59c3b8c49328bcd48a8dba4cad68b95cf4ebe90a1184"
        import evidence_credit as m
        def checkpoint():
            if time.perf_counter() - started >= CAP_SECONDS or peak_memory() > CAP_MEMORY:
                raise RuntimeError("Time or memory budget reached")
            if COUNTS["prediction_events"] > 12000:
                raise RuntimeError("Event budget reached")
            if sum(p.stat().st_size for p in HERE.iterdir() if p.is_file()) > CAP_DISK:
                raise RuntimeError("Artifact size budget reached")
        report["contracts"] = contract_checks(m, checkpoint)
        source = source_ledger(m, 63)
        write_json("SOURCE_LEDGER.json", source.snapshot())
        models, calibration, training = {}, {}, {}
        with (HERE / "TRACE.csv").open("x", newline="", encoding="utf-8-sig") as f:
            trace = csv.writer(f)
            trace.writerow(["phase", "event_id", "cue", "observed_target", "alpha_before", "predicted_target_probability", "base_target_probability"])
            kinds = ("SIGNAL", "REVERSED", "NOISE")
            for i, kind in enumerate(kinds):
                rows = generated_records(kind, "CAL", 9101 + i)
                calibration[kind] = rows
                write_records(f"CAL_{kind}.jsonl", rows)
                model, metrics = train(m, m.EvidenceLedger.restore(source.snapshot()), rows, f"CAL_{kind}", trace, checkpoint)
                metrics["independent_batch_check"] = batch_check(m, model, rows)
                models[kind], training[kind] = model, metrics
                write_json(f"TRAIN_STATE_{kind}.json", model.snapshot())
            lock = {"status": "CONFIDENCE_FROZEN_BEFORE_EVALUATION_GENERATION", "models": {
                kind: {"alpha": models[kind].alpha, "state_sha256": sha(HERE / f"TRAIN_STATE_{kind}.json"),
                       "calibration_sha256": sha(HERE / f"CAL_{kind}.jsonl")} for kind in kinds}}
            write_json("MODEL_LOCK.json", lock)
            evaluations, evaluation_rows = {}, {}
            for i, kind in enumerate(kinds):
                rows = generated_records(kind, "EVAL", 9201 + i)
                evaluation_rows[kind] = rows
                assert not ({r["event_id"] for r in rows} & {r["event_id"] for r in calibration[kind]})
                write_records(f"EVAL_{kind}.jsonl", rows)
                restored = m.CreditLearner.restore(json.loads((HERE / f"TRAIN_STATE_{kind}.json").read_text(encoding="utf-8")))
                evaluations[kind] = evaluate(m, restored, rows, f"EVAL_{kind}", trace, checkpoint)
            shifted_rows = evaluation_rows["REVERSED"]
            frozen_shift = evaluate(m, models["SIGNAL"], shifted_rows, "SHIFT_FROZEN", trace, checkpoint)
            online = m.CreditLearner.restore(models["SIGNAL"].snapshot())
            online, online_shift = train(m, online.ledger, shifted_rows, "SHIFT_ONLINE", trace, checkpoint, initial=online)
            online_shift["independent_batch_check"] = batch_check(m, online, calibration["SIGNAL"] + shifted_rows)
            write_json("TRAIN_STATE_SHIFT_ONLINE.json", online.snapshot())
        signal = evaluations["SIGNAL"]
        sb = signal["bits_per_target"]
        gates = {"signal_vs_base_at_least_002": sb["BASE"] - sb["LEARNED_UNIQUE"] >= .02,
                 "signal_vs_unique_half_at_least_002": sb["FIXED_HALF_UNIQUE"] - sb["LEARNED_UNIQUE"] >= .02,
                 "signal_alpha_in_range": .15 <= signal["alpha_frozen"] <= .35}
        for kind in ("REVERSED", "NOISE"):
            e = evaluations[kind]
            gates[f"{kind.lower()}_alpha_low"] = e["alpha_frozen"] <= .05
            gates[f"{kind.lower()}_loss_near_base"] = e["bits_per_target"]["LEARNED_UNIQUE"] - e["bits_per_target"]["BASE"] <= .001
        assert {str(p): sha(p) for p in protected} == before
        checkpoint()
        report.update({"status": "LIMITED_SIGNAL_COMPONENT_ONLY" if all(gates.values()) else "NO_GAIN_IN_SCOPE",
                       "training": training, "frozen_evaluation": evaluations,
                       "shift_frozen": frozen_shift, "shift_online": online_shift,
                       "gates": gates, "protected_inputs_unchanged": True,
                       "source_observations": len(source.events), "source_aliases": len(source.aliases),
                       "confidence_hypotheses": len(m.ALPHAS), "generated_main_input_events": 7680})
    except Exception:
        report.update({"status": "STOPPED_IMPLEMENTATION_INPUT_OR_BUDGET", "error": traceback.format_exc()})
    report["elapsed_seconds_before_result_serialization"] = time.perf_counter() - started
    report["peak_working_set_bytes"] = peak_memory()
    report["prediction_event_calls"] = COUNTS["prediction_events"]
    report["artifact_bytes_before_result"] = sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())
    report["energy_measured"] = False
    report["protected_input_hashes"] = before
    report["hashes"] = {p.name: sha(p) for p in HERE.iterdir() if p.is_file()}
    report["limits"] = ["Supplied rule and fixed synthetic source evidence; only confidence was learned.",
                        "Known synthetic cue/target distribution, not natural-language BPC or discovery of semantics.",
                        "Finite Bayesian calibration and provenance bookkeeping are generic components, not GLIM-specific inventions.",
                        "The one-bit bound holds over uninterrupted online updates from the original prior, not an arbitrary later segment or frozen evaluation.",
                        "No Transformer, independent TOKEN/SHUFFLE learner, end-to-end efficiency, or energy comparison."]
    write_json("RESULT.json", report)
    print(json.dumps({k: report[k] for k in ("status", "elapsed_seconds_before_result_serialization", "peak_working_set_bytes", "prediction_event_calls")}, ensure_ascii=False))
    return 1 if report["status"].startswith("STOPPED") else 0


if __name__ == "__main__":
    raise SystemExit(main())
