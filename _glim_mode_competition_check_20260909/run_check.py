"""A single approved synthetic mode-competition run, with a frozen evaluation."""
from __future__ import annotations
import ctypes
import hashlib
import json
import math
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "_glim_program_discovery_check_20260909"
CAP_SECONDS, CAP_MEMORY, CAP_STEPS, CAP_DISK = 30, 192 * 2**20, 6000000, 16 * 2**20
STATS = {"model_char_steps": 0, "generated_raw_chars": 0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(name, value):
    with (HERE / name).open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)


def save_rows(name, docs):
    with (HERE / name).open("x", encoding="utf-8") as file:
        for doc in docs:
            file.write(json.dumps(doc, ensure_ascii=False) + "\n")


class Memory(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in (
        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
        "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


def peak_memory():
    kernel, psapi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Memory), ctypes.c_ulong]
    info = Memory()
    info.cb = ctypes.sizeof(info)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(info), info.cb):
        raise OSError("Cannot measure memory")
    return info.PeakWorkingSetSize


def budget(n=0):
    STATS["model_char_steps"] += n
    if (STATS["model_char_steps"] > CAP_STEPS or time.perf_counter() - START > CAP_SECONDS or peak_memory() > CAP_MEMORY):
        raise RuntimeError("Cumulative component resource cap reached")


def input_guard(event, args):
    if event == "open" and isinstance(args[0], str):
        path = Path(args[0])
        if path.suffix.lower() in (".zip", ".npz", ".pt", ".pth") or path.name in ("A_V2.jsonl", "B_V2.jsonl", "C_V2.jsonl"):
            raise RuntimeError("Natural corpus and pretrained weights are outside this component scope")


VALUES = ("파랑", "노랑", "빨강", "하양", "보라", "검정")
CONDITIONS = {
    "A": (("기록", "복사", "조회"), ((0, 1, 2), (0, 1, 2), (0, 1, 2)), 0),
    "B": (("더짐", "나훌", "새뭇"), ((1, 2, 0), (2, 0, 1), (1, 0, 2)), 100),
    "NULL": (("기록", "복사", "조회"), ((0, 1, 2), (0, 1, 2), (0, 1, 2)), 200),
}


def entity(index):
    return "이" + chr(0xAC00 + index // 64) + chr(0xAC00 + index % 64)


def generate(condition, split):
    guards, forms, offset = CONDITIONS[condition]
    count, seed, start = (32, 94011, 10000) if split == "CAL" else (48, 94012, 11000)
    rng = random.Random(seed + offset)
    documents, meta = [], {}
    for i in range(count):
        names = [entity(start + i * 5 + j + offset * 16) for j in range(5)]
        a, b, c, d, e = names
        v0, v1, v2, v3, v4 = rng.sample(VALUES, 5)
        actions = [("direct", b, v0), ("copy", a, b), ("direct", b, v1),
                   ("snapshot", a, v0), ("copy", c, a), ("direct", a, v2), ("direct", d, v3),
                   ("snapshot", c, v0), ("query_direct", b, v1), ("query_direct", a, v2),
                   ("copy", e, c), ("direct", c, v4), ("snapshot", e, v0)]
        text, queries = "", []
        for kind, key, value in actions:
            mode = 0 if kind == "direct" else 1 if kind == "copy" else 2
            if condition == "NULL" and mode == 2:
                value = rng.choice(VALUES)
            words = [None] * 3
            for loc, word in zip(forms[mode], (key, guards[mode], value)):
                words[loc] = word
            if mode == 2:
                queries.append({"start": len(text) + len(words[0]) + len(words[1]) + 2,
                                "kind": "snapshot" if kind == "snapshot" else "direct", "word": value})
            text += " ".join(words) + "\n"
        docid = f"COMP-{condition}-{split}-{i:03d}"
        documents.append({"id": docid, "text": text})
        meta[docid] = {"entities": names, "queries": queries}
        STATS["generated_raw_chars"] += len(text)
    if STATS["generated_raw_chars"] > 40000:
        raise RuntimeError("Synthetic raw input cap reached")
    return documents, meta


def self_check(m):
    p = m.core.Program("기록", (0, 1, 2), "복사", (0, 1, 2), "조회", (0, 1, 2))
    text = "가람 기록 파랑\n나래 복사 가람\n새람 복사 가람\n별 기록 노랑\n나래 조회 파랑\n달 기록 파랑\n나래 조회 파랑\n🙂 기록 결합ᄀ\n"
    base = m.core.Base([{"id": "base", "text": text}])
    vm, bound, pooled = m.core.VM(p, "test"), m.core.VM(p, "test"), m.core.VM(p, "test", "POOL")
    learner = m.Learner([p], base)
    query_pairs = []
    saved = None
    for pos, target in enumerate(list(text) + [m.core.EOS]):
        q = m.shared_read(vm)
        assert dict(q[0]) == bound.query() and dict(q[1]) == pooled.query()
        query_pairs.append(q)
        ticket = learner.predict(f"test:{pos}", (q,))
        learner.credit(ticket, target)
        if pos == 17:
            saved = (json.loads(json.dumps(learner.snapshot())), json.loads(json.dumps(vm.snapshot())), pos)
        old_digest = m.core.digest(learner.snapshot()) if pos == 5 else None
        if pos == 5:
            assert learner.credit(ticket, target) is False
            assert m.core.digest(learner.snapshot()) == old_digest
            try:
                learner.credit(ticket, "가" if target != "가" else "나")
                raise AssertionError("Conflicting feedback accepted")
            except ValueError:
                pass
        if target != m.core.EOS:
            for obj in (vm, bound, pooled):
                obj.observe(target)
    assert vm.writes == bound.writes == pooled.writes
    # At the first query two copies still give one vote. A distinct repeated observation gives another vote.
    first = text.index("나래 조회 ") + len("나래 조회 ")
    second = text.index("나래 조회 ", first) + len("나래 조회 ")
    assert dict(query_pairs[first][1]) == {"노": .5, "파": .5}
    assert dict(query_pairs[second][1]) == {"노": 1/3, "파": 2/3}
    state, vm_state, cut = saved
    resumed, resumed_vm = m.Learner.restore(state), m.core.VM.restore(vm_state)
    # Snapshot was taken after feedback and before this position's VM observation.
    resumed_vm.observe(text[cut])
    for pos in range(cut + 1, len(text) + 1):
        target = text[pos] if pos < len(text) else m.core.EOS
        ticket = resumed.predict(f"test:{pos}", (m.shared_read(resumed_vm),))
        resumed.credit(ticket, target)
        if target != m.core.EOS:
            resumed_vm.observe(target)
    assert resumed.snapshot() == learner.snapshot()
    assert resumed_vm.snapshot() == vm.snapshot()
    q = (query_pairs[first],)
    left, right = m.Learner([p], base), m.Learner([p], base)
    t0, t1 = left.predict("future", q), right.predict("future", q)
    assert t0.queries == t1.queries and t0.masses == t1.masses
    for c in ("파", "노", "🙂", "\u0301", "\U0010ffff", m.core.EOS):
        assert left.probability(t0, c) == right.probability(t1, c) > 0
    support = set(base.counts) | {c for pair in q for dist in pair for c, _ in dist}
    mass = sum(left.probability(t0, c) for c in support)
    active = sum(t0.masses[mode][k] for k, pair in enumerate(q) for mode, dist in enumerate(pair) if dist)
    mass += (m.core.OMEGA - len(support)) * (1-active) / m.core.OMEGA / (base.total+1)
    assert abs(mass - 1) < 1e-12
    left.credit(t0, "파")
    right.credit(t1, "노")
    assert left.log_weights != right.log_weights
    closed = m.batch_posterior(learner.delta_bits, 1)
    max_log_error = max(abs(a-b) for a, b in zip(learner.log_weights, closed["log_weights"]))
    assert max_log_error < 1e-10
    budget(16 * (len(text) + 1))
    return {"status": "PASS_SHARED_STATE_AND_CAUSAL_CREDIT", "shared_vs_two_engines_positions": len(text)+1,
            "copies_do_not_add_source_votes": True, "distinct_repeated_observation_preserved": True,
            "feedback_duplicate_and_conflict": True, "future_target_hidden": True,
            "learner_and_vm_resume_equal": True, "legal_mass_error": mass-1, "rare_scalar_and_eos_positive": True,
            "batch_max_log_weight_error": max_log_error}


def input_overlap_audit(condition, calibration, cal_meta, evaluation, eval_meta):
    old_docs = []
    for split in ("PROPOSAL", "CAL", "EVAL"):
        old_docs.extend(json.loads(row) for row in (OLD / f"{condition}_{split}.jsonl").read_text(encoding="utf-8").splitlines())
    old_words = {w for d in old_docs for w in d["text"].split()}
    old_texts = {d["text"] for d in old_docs}
    old_lines = {line for d in old_docs for line in d["text"].splitlines()}
    names0 = {n for data in cal_meta.values() for n in data["entities"]}
    names1 = {n for data in eval_meta.values() for n in data["entities"]}
    new_texts = {d["text"] for d in calibration + evaluation}
    new_lines = {line for d in calibration + evaluation for line in d["text"].splitlines()}
    assert not names0 & names1 and not (names0 | names1) & old_words
    assert not new_texts & old_texts and not new_lines & old_lines
    assert not {d["text"] for d in calibration} & {d["text"] for d in evaluation}
    return {"old_new_name_overlap": 0, "cal_eval_name_overlap": 0, "old_new_text_or_line_overlap": 0,
            "cal_eval_text_overlap": 0, "cal_docs": len(calibration), "eval_docs": len(evaluation)}


def main():
    global START
    START = time.perf_counter()
    sys.addaudithook(input_guard)
    protected = [ROOT / "glim_encoder.py", ROOT / "GLIM_DEFAULT_GOAL.md", OLD / "program_discovery.py",
                 OLD / "MODEL_LOCK.json", OLD / "RESULT.json", OLD / "INDEPENDENT_AUDIT.json", OLD / "NEXT_COMPONENT_PLAN.md",
                 ROOT / "_glim_selection_check_20260908" / "RESULT.json"]
    hashes = {str(p): sha(p) for p in protected + [HERE / "CONTRACT.md", HERE / "mode_competition.py", Path(__file__)]}
    save("RUN_STARTED.json", {"utc": datetime.now(timezone.utc).isoformat(), "hashes": hashes,
        "user_authorization": "Continue the prepared NEXT_COMPONENT_PLAN via ㄱㄱ",
        "scope": "synthetic CPU mode-competition component", "caps": {"seconds": CAP_SECONDS,
        "peak_bytes": CAP_MEMORY, "model_char_steps": CAP_STEPS, "disk_bytes": CAP_DISK, "raw_chars": 40000}})
    import mode_competition as m
    save("SELF_CHECK.json", self_check(m))
    previous = load(OLD / "MODEL_LOCK.json")
    frozen, data = {}, {}
    for condition, prior in previous["conditions"].items():
        programs = [m.core.Program.restore(p) for p in prior["programs"]]
        base = m.core.Base(state=prior["base"])
        calibration, cal_meta = generate(condition, "CAL")
        save_rows(f"{condition}_CAL.jsonl", calibration)
        save(f"{condition}_CAL_META.json", cal_meta)
        state, trace, consistency = m.fit(programs, calibration, base, budget)
        save(f"{condition}_TRAIN_STATE.json", state)
        save(f"{condition}_LEARNING_TRACE.json", trace)
        models = {"COMBINED": state["summary"],
                  "INITIAL": m.summarize(m.prior_logs(len(programs)), len(programs))}
        for mode in m.MODES:
            models[mode] = m.batch_posterior(state["delta_bits"], len(programs), mode)
        frozen[condition] = {"programs": prior["programs"], "base": prior["base"], "models": models,
            "train_state_sha256": sha(HERE / f"{condition}_TRAIN_STATE.json"), "consistency": consistency,
            "cal_sha256": sha(HERE / f"{condition}_CAL.jsonl"), "programs_or_base_changed": False}
        data[condition] = programs, base, calibration, cal_meta
        print(json.dumps({"stage": "calibration_finished", "condition": condition,
            "mode_posterior": models["COMBINED"]["mode_posterior"], "elapsed_sec": time.perf_counter()-START}, ensure_ascii=False), flush=True)
    save("MODEL_LOCK.json", {"utc": datetime.now(timezone.utc).isoformat(), "evaluation_created": False,
        "old_lock_sha256": sha(OLD / "MODEL_LOCK.json"), "source_hashes": hashes, "conditions": frozen})
    lock_sha = sha(HERE / "MODEL_LOCK.json")
    results, overlaps, gates = {}, {}, {}
    for condition, lock in frozen.items():
        programs, base, calibration, cal_meta = data[condition]
        evaluation, eval_meta = generate(condition, "EVAL")
        save_rows(f"{condition}_EVAL.jsonl", evaluation)
        save(f"{condition}_EVAL_META.json", eval_meta)
        overlaps[condition] = input_overlap_audit(condition, calibration, cal_meta, evaluation, eval_meta)
        scores, accuracy = m.score(programs, evaluation, eval_meta, base, lock["models"], budget)
        expected_mode = "POOL" if condition == "NULL" else "BIND"
        posterior = lock["models"]["COMBINED"]["mode_posterior"]
        gates[f"{condition}_expected_mode_over_95_percent"] = posterior[expected_mode] > .95
        if condition != "NULL":
            gates[f"{condition}_bound_snapshot_word_preserved"] = accuracy["correct"] == accuracy["count"]
        total = scores["COMBINED"]["totals"]["total_bits"]
        contrasts = {f"gain_over_{name}_bits": item["totals"]["total_bits"] - total for name, item in scores.items() if name != "COMBINED"}
        results[condition] = {"mode_posterior": posterior, "scores": scores, "contrasts": contrasts,
            "bound_read_of_top_program_word_accuracy": accuracy,
            "note": "The accuracy diagnostic reads BIND even when the learned mode is POOL; it is not NULL model accuracy"}
        print(json.dumps({"stage": "evaluation_finished", "condition": condition, "contrasts": contrasts,
            "mode_posterior": posterior, "elapsed_sec": time.perf_counter()-START}, ensure_ascii=False), flush=True)
    budget()
    assert all(sha(p) == hashes[str(p)] for p in protected)
    assert sha(HERE / "MODEL_LOCK.json") == lock_sha
    save("INPUT_AUDIT.json", overlaps)
    status = "LIMITED_SIGNAL_MODE_SELECTION_COMPONENT" if all(gates.values()) else "NO_GAIN_OR_INCONCLUSIVE_MODE_SELECTION_COMPONENT"
    result = {"status": status, "gates": gates, "conditions": results, "model_lock_sha256": lock_sha,
        "resources": {**STATS, "elapsed_sec": time.perf_counter()-START, "peak_working_set_bytes": peak_memory()},
        "protected_hashes_unchanged": True, "natural_training_runs": 0, "gpu_runs": 0,
        "claim_limits": ["supplied synthetic grammar", "no new program candidates", "no record deletion or storage saving", "no GLIM bit ownership or Transformer evidence"]}
    save("RESULT.json", result)
    disk = sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())
    assert disk < CAP_DISK
    save("RUN_FINISHED.json", {"status": status, "result_sha256": sha(HERE / "RESULT.json"),
        "artifact_bytes_before_this_file": disk, "elapsed_sec_through_result_write": time.perf_counter()-START,
        "utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"status": status, "resources": result["resources"], "artifact_bytes": disk}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    if (HERE / "RUN_STARTED.json").exists():
        raise SystemExit("This run has already started; use its preserved artifacts")
    try:
        main()
    except Exception as error:
        if not (HERE / "FAILURE.json").exists():
            save("FAILURE.json", {"error": str(error), "traceback": traceback.format_exc(), "stats": STATS,
                "elapsed_sec": time.perf_counter() - START})
        raise
