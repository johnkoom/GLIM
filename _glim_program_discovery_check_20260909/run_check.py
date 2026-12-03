"""One bounded synthetic raw-text discovery diagnostic. Never loads natural corpora."""
from __future__ import annotations

import ast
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAP_SECONDS, CAP_MEMORY, CAP_DISK = 120, 256 * 2**20, 24 * 2**20
CAP_CHARS, CAP_STEPS = 80000, 12000000
STATS = {"model_char_steps": 0, "generated_raw_chars": 0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(name, value):
    with (HERE / name).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def write_jsonl(name, rows):
    with (HERE / name).open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def forbid_assets(event, args):
    if event == "open" and isinstance(args[0], str):
        p = Path(args[0])
        if p.suffix.lower() in (".zip", ".npz", ".pt", ".pth") or p.name in (
                "A.jsonl", "B.jsonl", "C.jsonl", "A_V2.jsonl", "B_V2.jsonl", "C_V2.jsonl"):
            raise RuntimeError("Natural data / weights are outside this CPU component scope")


class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
          "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
          "PagefileUsage", "PeakPagefileUsage")]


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


def check_budget(steps=0):
    STATS["model_char_steps"] += steps
    elapsed = time.perf_counter() - START
    if elapsed > CAP_SECONDS or peak_memory() > CAP_MEMORY or STATS["model_char_steps"] > CAP_STEPS:
        raise RuntimeError("CPU diagnostic cumulative resource limit reached")


VALUES = ("파랑", "노랑", "빨강", "하양", "보라", "검정")
CONDITIONS = {
    "A": {"guards": ("기록", "복사", "조회"), "forms": ((0, 1, 2), (0, 1, 2), (0, 1, 2)), "seed_offset": 0},
    "B": {"guards": ("더짐", "나훌", "새뭇"), "forms": ((1, 2, 0), (2, 0, 1), (1, 0, 2)), "seed_offset": 100},
    "NULL": {"guards": ("기록", "복사", "조회"), "forms": ((0, 1, 2), (0, 1, 2), (0, 1, 2)), "seed_offset": 200},
}
SPLITS = {"PROPOSAL": (24, 93001, 0), "CAL": (32, 93002, 1000), "EVAL": (48, 93003, 2000)}


def entity(index):
    return "이" + chr(0xAC00 + index // 64) + chr(0xAC00 + index % 64)


def generate(condition, split):
    """Generator knows roles; learner only receives the returned raw documents."""
    cfg = CONDITIONS[condition]
    count, seed, offset = SPLITS[split]
    rng = random.Random(seed + cfg["seed_offset"])
    docs, metadata = [], {}
    for index in range(count):
        names = [entity(offset + index * 5 + j + cfg["seed_offset"] * 16) for j in range(5)]
        a, b, c, d, e = names
        v0, v1, v2, v3, v4 = rng.sample(VALUES, 5)
        actions = [
            ("direct", b, v0), ("copy", a, b), ("direct", b, v1),
            ("query_snapshot", a, v0), ("copy", c, a), ("direct", a, v2),
            ("direct", d, v3), ("query_snapshot", c, v0), ("query_direct", b, v1),
            ("query_direct", a, v2), ("copy", e, c), ("direct", c, v4),
            ("query_snapshot", e, v0),
        ]
        text, queries = "", []
        for kind, key, value in actions:
            role = 0 if kind == "direct" else 1 if kind == "copy" else 2
            if role == 2 and condition == "NULL":
                value = rng.choice(VALUES)
            form, guard = cfg["forms"][role], cfg["guards"][role]
            words = [None] * 3
            for loc, word in zip(form, (key, guard, value)):
                words[loc] = word
            line = " ".join(words) + "\n"
            if role == 2:
                queries.append({"start": len(text) + len(words[0]) + len(words[1]) + 2,
                                "kind": kind.removeprefix("query_"), "word": value,
                                "address": key})
            text += line
        docid = f"{condition}-{split}-{index:03d}"
        docs.append({"id": docid, "text": text})
        metadata[docid] = {"entities": names, "queries": queries}
        STATS["generated_raw_chars"] += len(text)
        if STATS["generated_raw_chars"] > CAP_CHARS:
            raise RuntimeError("Raw synthetic text cap reached")
    return docs, metadata


def self_check(m):
    p = m.Program("기록", (0, 1, 2), "복사", (0, 1, 2), "조회", (0, 1, 2))
    text = "가람 기록 파랑\n나래 복사 가람\n가람 기록 노랑\n다래 복사 나래\n나래 기록 빨강\n다래 조회 파랑\n🙂 기록 결합ᄀ\n별 조회 없음\n"

    def reference(prefix):
        pieces = prefix.split("\n")
        memory = {}
        for line in pieces[:-1]:
            parts = line.split(" ")
            if len(parts) != 3:
                continue
            key, guard, value = parts
            if guard == "기록":
                memory[key] = value
            elif guard == "복사" and value in memory:
                memory[key] = memory[value]
        parts = pieces[-1].split(" ")
        if len(parts) != 3 or parts[1] != "조회" or parts[0] not in memory:
            return {}
        value, prefix_word = memory[parts[0]], parts[2]
        if not value.startswith(prefix_word):
            return {}
        return {value[len(prefix_word)] if len(prefix_word) < len(value) else "\n": 1.0}

    vm, raw = m.VM(p, "check"), m.VM(p, "check", key_mode="raw")
    trace = []
    for pos, char in enumerate(text):
        expected = reference(text[:pos])
        assert vm.query() == expected == raw.query(), (pos, vm.query(), expected)
        trace.append(vm.query())
        vm.observe(char)
        raw.observe(char)
    assert vm.writes == raw.writes
    restored_checks = 0
    for cut in range(0, len(text) + 1, 7):
        left = m.VM(p, "check")
        for char in text[:cut]:
            left.observe(char)
        resumed = m.VM.restore(json.loads(json.dumps(left.snapshot(), ensure_ascii=False)))
        for char in text[cut:]:
            assert left.query() == resumed.query()
            left.observe(char)
            resumed.observe(char)
        assert resumed.snapshot() == vm.snapshot()
        restored_checks += 1
    left_text, right_text = "가람 기록 파랑\n", "나래 복사 가람\n나래 조회 "
    joined, right_alone = m.VM(p, "compose"), m.VM(p, "right")
    for char in left_text + right_text:
        joined.observe(char)
    for char in right_text:
        right_alone.observe(char)
    assert joined.query() == {"파": 1.0} and right_alone.query() == {}
    prefix = "가람 기록 파랑\n나래 복사 가람\n가람 기록 노랑\n나래 조회 "
    snap, live, no_copy = m.VM(p, "counter"), m.VM(p, "counter", "LIVE"), m.VM(p, "counter", "NO_COPY")
    for char in prefix:
        for item in (snap, live, no_copy):
            item.observe(char)
    assert snap.query() == {"파": 1.0} and live.query() == {"노": 1.0} and no_copy.query() == {}
    future0, future1 = [], []
    for target_text, collector in ((prefix + "파랑\n", future0), (prefix + "노랑\n", future1)):
        machine = m.VM(p, "future")
        for char in target_text:
            collector.append(machine.query())
            machine.observe(char)
    assert future0[:len(prefix) + 1] == future1[:len(prefix) + 1]
    base = m.Base([{"id": "base", "text": text}])
    observed_mass = sum(base.probability(c) for c in base.counts)
    missing_mass = (m.OMEGA - len(base.counts)) / m.OMEGA / (base.total + 1)
    assert abs(observed_mass + missing_mass - 1) < 1e-12
    for target in (" ", "🙂", "\u0301", "\U0010ffff", m.EOS):
        assert base.probability(target) > 0
    assert len({m.bit_word(c) for c in ("가", "나", "각", "🙂", "\u0301", "\U0010ffff")}) == 6
    try:
        m.bit_word("\ud800")
        raise AssertionError("Surrogate accepted")
    except ValueError:
        pass
    check_budget(len(text) * (3 + restored_checks * 2) + len(prefix) * 7)
    return {"status": "PASS_COMPONENT_CORRECTNESS", "independent_prefix_comparisons": len(text),
            "bit_vs_raw_key_comparisons": len(text), "resume_and_block_cuts": restored_checks,
            "future_target_hidden": True, "naive_independent_map_merge_counterexample": True,
            "snapshot_query": snap.query(), "live_pointer_query": live.query(),
            "no_copy_query": no_copy.query(), "base_mass_error": observed_mass + missing_mass - 1,
            "unicode_and_eos_positive": True, "writes": vm.writes}


def first_loss(result, kind):
    stats = result["totals"]
    return stats[f"query_first_{kind}_bits"] / stats[f"query_first_{kind}_count"]


def main():
    global START
    START = time.perf_counter()
    sys.addaudithook(forbid_assets)
    protected = [ROOT / "glim_encoder.py", ROOT / "GLIM_DEFAULT_GOAL.md",
                 ROOT / "_glim_selection_check_20260908" / "RESULT.json",
                 ROOT / "_glim_selection_check_20260908" / "selector_probe.py",
                 ROOT / "_glim_evidence_credit_check_20260908" / "RESULT.json"]
    source_hashes = {str(p): sha(p) for p in protected + [HERE / "CONTRACT.md", Path(__file__),
                                                        HERE / "program_discovery.py"]}
    write_json("RUN_STARTED.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
               "hashes": source_hashes, "scope": "synthetic CPU component discovery only",
               "caps": {"seconds": CAP_SECONDS, "peak_bytes": CAP_MEMORY, "disk_bytes": CAP_DISK,
                        "raw_chars": CAP_CHARS, "model_char_steps": CAP_STEPS}})
    import program_discovery as m
    write_json("SELF_CHECK.json", self_check(m))
    training, locks, proposal_meta = {}, {}, {}
    for condition in CONDITIONS:
        proposal, prop_meta = generate(condition, "PROPOSAL")
        calibration, cal_meta = generate(condition, "CAL")
        write_jsonl(f"{condition}_PROPOSAL.jsonl", proposal)
        write_jsonl(f"{condition}_CAL.jsonl", calibration)
        write_json(f"{condition}_TRAIN_INPUT_AUDIT.json", {"proposal": prop_meta, "calibration": cal_meta})
        programs, candidates, discovery = m.propose(proposal, limit=64)
        if not programs:
            raise RuntimeError(f"NO_SUPPORTED_PROGRAMS: {condition}")
        write_json(f"{condition}_CANDIDATES.json", {"discovery": discovery, "candidates": candidates})
        base = m.Base(proposal)
        models = {}
        for mode in ("BIND", "POOL", "NO_COPY"):
            models[mode] = m.fit(programs, calibration, base, mode, check_budget)
        lock = {"condition": condition, "programs": [m.asdict(p) for p in programs],
                "base": base.snapshot(), "models": models,
                "proposal_sha256": sha(HERE / f"{condition}_PROPOSAL.jsonl"),
                "calibration_sha256": sha(HERE / f"{condition}_CAL.jsonl")}
        locks[condition] = lock
        training[condition] = (programs, base, models)
        proposal_meta[condition] = (prop_meta, cal_meta)
        print(json.dumps({"stage": "training_locked", "condition": condition, "candidates": len(programs),
                          "proposed": discovery["total_supported_candidates"],
                          "elapsed_sec": time.perf_counter() - START}, ensure_ascii=False), flush=True)
    write_json("MODEL_LOCK.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
               "source_hashes": source_hashes, "evaluation_created": False, "conditions": locks})
    lock_sha = sha(HERE / "MODEL_LOCK.json")
    result, input_audit, selected_traces = {}, {}, {}
    all_gates = {}
    for condition in CONDITIONS:
        evaluation, eval_meta = generate(condition, "EVAL")
        write_jsonl(f"{condition}_EVAL.jsonl", evaluation)
        write_json(f"{condition}_EVAL_META.json", eval_meta)
        prop_meta, cal_meta = proposal_meta[condition]
        names = [set(n for entry in group.values() for n in entry["entities"])
                 for group in (prop_meta, cal_meta, eval_meta)]
        overlaps = [len(names[i] & names[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        assert overlaps == [0, 0, 0]
        programs, base, models = training[condition]
        scores = {}
        for mode in ("BIND", "POOL", "NO_COPY"):
            scores[mode] = m.score(programs, evaluation, eval_meta, base, models[mode]["alpha_masses"], mode, check_budget)
        scores["INITIAL"] = m.score(programs, evaluation, eval_meta, base, [.25 / len(programs)] * len(programs), "BIND", check_budget)
        scores["LIVE"] = m.score(programs, evaluation, eval_meta, base, models["BIND"]["alpha_masses"], "LIVE", check_budget)
        bind = scores["BIND"]["totals"]
        contrasts = {"gain_over_initial_total_bits": scores["INITIAL"]["totals"]["total_bits"] - bind["total_bits"],
                     "gain_over_pool_total_bits": scores["POOL"]["totals"]["total_bits"] - bind["total_bits"],
                     "gain_over_no_copy_total_bits": scores["NO_COPY"]["totals"]["total_bits"] - bind["total_bits"],
                     "live_pointer_extra_total_bits": scores["LIVE"]["totals"]["total_bits"] - bind["total_bits"],
                     "snapshot_first_gain_over_pool": first_loss(scores["POOL"], "snapshot") - first_loss(scores["BIND"], "snapshot")}
        weights = models["BIND"]["program_posterior"]
        top = max(range(len(programs)), key=lambda i: weights[i])
        p = programs[top]
        cfg = CONDITIONS[condition]
        # Oracle metadata is consulted only after the complete model lock and scoring.
        syntax_match = (p.direct_guard == cfg["guards"][0] and p.copy_guard == cfg["guards"][1]
                        and p.query_guard == cfg["guards"][2]
                        and (p.direct_form, p.copy_form, p.query_form) == cfg["forms"])
        program_success, first_count = 0, 0
        for doc in evaluation:
            vm = m.VM(p, doc["id"])
            targets = {r["start"]: r for r in eval_meta[doc["id"]]["queries"] if r["kind"] == "snapshot"}
            for pos, char in enumerate(doc["text"]):
                if pos in targets:
                    first_count += 1
                    program_success += vm.query().get(char, 0) == 1.0
                vm.observe(char)
            if doc["id"].endswith("000"):
                selected_traces[condition] = {"program": m.asdict(p), "text": doc["text"], "writes": vm.writes,
                                              "last_state": vm.snapshot()}
            check_budget(len(doc["text"]))
        summary = {"contrasts": contrasts, "top_program": m.asdict(p), "top_posterior": weights[top],
                   "oracle_syntax_match_after_lock": syntax_match,
                   "top_snapshot_first_correct": program_success, "snapshot_first_count": first_count,
                   "scores": scores}
        result[condition] = summary
        input_audit[condition] = {"split_entity_overlaps": overlaps, "eval_docs": len(evaluation),
                                 "eval_sha256": sha(HERE / f"{condition}_EVAL.jsonl")}
        if condition != "NULL":
            all_gates[f"{condition}_three_instructions_found"] = p.copy_guard is not None and syntax_match
            all_gates[f"{condition}_unseen_name_snapshot_recall"] = program_success == first_count
            all_gates[f"{condition}_learning_beats_initial"] = contrasts["gain_over_initial_total_bits"] > 0
            all_gates[f"{condition}_binding_beats_pool"] = contrasts["gain_over_pool_total_bits"] > 0 and contrasts["snapshot_first_gain_over_pool"] > 0
            all_gates[f"{condition}_copy_beats_no_copy"] = contrasts["gain_over_no_copy_total_bits"] > 0
        else:
            all_gates["NULL_no_large_binding_advantage"] = contrasts["snapshot_first_gain_over_pool"] < .1
        print(json.dumps({"stage": "evaluation_complete", "condition": condition, "contrasts": contrasts,
                          "top_program": m.asdict(p), "snapshot_first_correct": [program_success, first_count],
                          "elapsed_sec": time.perf_counter() - START}, ensure_ascii=False), flush=True)
    assert lock_sha == sha(HERE / "MODEL_LOCK.json")
    assert all(sha(p) == source_hashes[str(p)] for p in protected)
    write_json("INPUT_AUDIT.json", input_audit)
    write_json("SELECTED_TRACE.json", selected_traces)
    check_budget()
    payload = {"status": "LIMITED_SIGNAL_COMPONENT_ONLY" if all(all_gates.values()) else "INCONCLUSIVE_OR_NO_GAIN_IN_COMPONENT_SCOPE",
               "gates": all_gates, "model_lock_sha256": lock_sha, "conditions": result,
               "resources": {**STATS, "elapsed_sec": time.perf_counter() - START, "peak_working_set_bytes": peak_memory()},
               "protected_hashes_unchanged": True, "natural_data_runs": 0, "gpu_runs": 0,
               "limits": ["supplied three-word grammar and instructions", "synthetic within-document recall only",
                          "no GLIM bit ownership comparison", "no natural LM or Transformer comparison"]}
    write_json("RESULT.json", payload)
    disk = sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())
    if disk > CAP_DISK:
        raise RuntimeError("Artifact cap reached")
    write_json("RUN_FINISHED.json", {"status": payload["status"], "result_sha256": sha(HERE / "RESULT.json"),
               "artifact_bytes_before_this_file": disk, "end_utc": datetime.now(timezone.utc).isoformat(),
               "elapsed_sec_through_result_write": time.perf_counter() - START})
    print(json.dumps({"status": payload["status"], "resources": payload["resources"], "artifact_bytes": disk}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if not (HERE / "FAILURE.json").exists():
            write_json("FAILURE.json", {"type": type(exc).__name__, "message": str(exc),
                                       "traceback": traceback.format_exc(), "stats": STATS})
        raise
