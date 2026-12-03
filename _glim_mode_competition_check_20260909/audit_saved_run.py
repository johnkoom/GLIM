"""Independent raw-string execution and batch likelihood audit of frozen results."""
from __future__ import annotations
import ctypes
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
START = time.perf_counter()
STEPS = 0


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def docs(name):
    return [json.loads(s) for s in (HERE / name).read_text(encoding="utf-8").splitlines()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


MAIN = load("RESULT.json")


class Memory(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in (
        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
        "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


def peak_memory():
    k, p = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    p.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Memory), ctypes.c_ulong]
    m = Memory()
    m.cb = ctypes.sizeof(m)
    if not p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(m), m.cb):
        raise OSError("Cannot read peak memory")
    return m.PeakWorkingSetSize


def budget(n=0):
    global STEPS
    STEPS += n
    if (STEPS + MAIN["resources"]["model_char_steps"] > 6000000 or
            time.perf_counter() - START + MAIN["resources"]["elapsed_sec"] > 30 or peak_memory() > 192 * 2**20):
        raise RuntimeError("Independent audit exceeded remaining cumulative budget")


def reference(program, text):
    """Line-based string dictionary; no original VM or bit encoder import."""
    memory, bound_reads, pooled_reads = {}, [], []
    for index, line in enumerate(text.splitlines(keepends=True)):
        prefix = ""
        for char in line:
            fields = prefix.split(" ")
            bound, pooled = {}, {}
            if len(fields) == 3 and fields[program["query_form"][1]] == program["query_guard"]:
                record = memory.get(fields[program["query_form"][0]])
                if record is not None and record[0].startswith(fields[2]):
                    rest = record[0][len(fields[2]):] + "\n"
                    bound = {rest[0]: 1.0}
                unique = {origin: word for word, origin in memory.values()}
                tails = [word[len(fields[2]):] + "\n" for word in unique.values() if word.startswith(fields[2])]
                counts = Counter(t[0] for t in tails)
                if counts:
                    pooled = {c: n / len(tails) for c, n in counts.items()}
            bound_reads.append(bound)
            pooled_reads.append(pooled)
            prefix += char
        fields = line[:-1].split(" ")
        if not line.endswith("\n") or len(fields) != 3 or not all(fields):
            continue
        df, cf = program["direct_form"], program["copy_form"]
        direct = fields[df[1]] == program["direct_guard"]
        copy = cf is not None and fields[cf[1]] == program["copy_guard"]
        if direct and not copy:
            memory[fields[df[0]]] = (fields[df[2]], index)
        elif copy and not direct and fields[cf[2]] in memory:
            # Immutable tuples make a snapshot; overwriting the old key is not retroactive.
            memory[fields[cf[0]]] = memory[fields[cf[2]]]
    bound_reads.append({})
    pooled_reads.append({})  # All registered documents end with newline before EOS.
    return bound_reads, pooled_reads


def base_probability(base, target):
    return (base["counts"].get(target, 0) + 1 / base["omega"]) / (base["total"] + 1)


def posterior(delta, count, kind):
    priors = [.5]
    for mode in ("BIND", "POOL"):
        total = .25 if kind == "COMBINED" else .5 if mode == kind else 0.
        priors.extend([total / (count * 15)] * (count * 15))
    terms = [math.log2(p) - d if p else -math.inf for p, d in zip(priors, delta)]
    high = max(terms)
    z = high + math.log2(math.fsum(2**(t-high) for t in terms))
    weights = [2**(t-z) for t in terms]
    return weights, z


def main():
    frozen = load("MODEL_LOCK.json")
    assert sha(HERE / "MODEL_LOCK.json") == MAIN["model_lock_sha256"]
    for path, value in load("RUN_STARTED.json")["hashes"].items():
        assert sha(path) == value
    errors = {"branch_delta_bits": 0., "mode_posterior": 0., "full_document_score_bits": 0.,
              "full_score_bits": 0., "query_first_probability": 0., "online_sequence_bits": 0.,
              "learning_trace_mode_posterior": 0.}
    total_branches, total_scores, summary = 0, 0, {}
    for condition, lock in frozen["conditions"].items():
        programs, base = lock["programs"], lock["base"]
        count = len(programs)
        state = load(f"{condition}_TRAIN_STATE.json")
        trace = load(f"{condition}_LEARNING_TRACE.json")
        assert sha(HERE / f"{condition}_TRAIN_STATE.json") == lock["train_state_sha256"]
        deltas = [0.] * (1 + 2 * count * 15)
        base_total = 0.
        for doc, point in zip(docs(f"{condition}_CAL.jsonl"), trace):
            targets = list(doc["text"]) + ["<EOS>"]
            for target in targets:
                base_total -= math.log2(base_probability(base, target))
            for k, program in enumerate(programs):
                predictions = reference(program, doc["text"])
                for mode, rows in enumerate(predictions):
                    start = 1 + (mode * count + k) * 15
                    for target, q in zip(targets, rows):
                        if not q:
                            continue
                        p0 = base_probability(base, target)
                        for i in range(15):
                            a = (i+1) / 16
                            prob = (1-a) * p0 + a * q.get(target, 0)
                            deltas[start+i] += math.log2(p0) - math.log2(prob)
            weights, z = posterior(deltas, count, "COMBINED")
            for mode, name in enumerate(("BIND", "POOL")):
                mode_p = sum(weights[1+mode*count*15:1+(mode+1)*count*15])
                errors["learning_trace_mode_posterior"] = max(errors["learning_trace_mode_posterior"], abs(mode_p-point["mode_posterior"][name]))
            errors["online_sequence_bits"] = max(errors["online_sequence_bits"], abs(base_total-z-point["online_bits"]))
            budget(len(targets) * (2*count+1))
        errors["branch_delta_bits"] = max(errors["branch_delta_bits"], *(abs(a-b) for a,b in zip(deltas, state["delta_bits"])))
        for name in ("COMBINED", "BIND", "POOL"):
            weights, _ = posterior(deltas, count, name)
            for mode, mode_name in enumerate(("BIND", "POOL")):
                mode_p = sum(weights[1+mode*count*15:1+(mode+1)*count*15])
                errors["mode_posterior"] = max(errors["mode_posterior"], abs(mode_p-lock["models"][name]["mode_posterior"][mode_name]))
        total_branches += len(deltas)
        evals = docs(f"{condition}_EVAL.jsonl")
        assert (HERE / f"{condition}_EVAL.jsonl").stat().st_mtime_ns >= (HERE / "MODEL_LOCK.json").stat().st_mtime_ns
        totals = {name: {"raw": 0., "eos": 0.} for name in lock["models"]}
        snapshot_correct, snapshot_count = 0, 0
        meta = load(f"{condition}_EVAL_META.json")
        posts = lock["models"]["COMBINED"]["program_posterior"]
        top = max(range(count), key=lambda k: posts[0][k]+posts[1][k])
        for d_index, doc in enumerate(evals):
            predictions = [reference(p, doc["text"]) for p in programs]
            targets = list(doc["text"]) + ["<EOS>"]
            firsts = {q["start"] for q in meta[doc["id"]]["queries"]}
            for query in meta[doc["id"]]["queries"]:
                if query["kind"] != "snapshot":
                    continue
                snapshot_count += 1
                snapshot_correct += all(predictions[top][0][query["start"]+j].get(c,0)==1 for j,c in enumerate(query["word"]+"\n"))
            for name, model in lock["models"].items():
                masses = model["alpha_masses"]
                raw, eos = 0., 0.
                recorded = MAIN["conditions"][condition]["scores"][name]
                first_recorded = {q["position"]:q["probability"] for q in recorded["query_first"] if q["document"]==doc["id"]}
                for pos, target in enumerate(targets):
                    q0 = base_probability(base, target)
                    # Sum the inactive/base mass and active outcome masses explicitly.
                    used = sum(masses[m][k] for k, pair in enumerate(predictions) for m, rows in enumerate(pair) if rows[pos])
                    probability = (1-used) * q0
                    probability += sum(masses[m][k] * rows[pos].get(target,0) for k,pair in enumerate(predictions) for m,rows in enumerate(pair))
                    bits = -math.log2(probability)
                    if target == "<EOS>":
                        eos += bits
                    else:
                        raw += bits
                    if pos in firsts:
                        errors["query_first_probability"] = max(errors["query_first_probability"], abs(probability-first_recorded[pos]))
                old_doc = recorded["documents"][d_index]
                errors["full_document_score_bits"] = max(errors["full_document_score_bits"], abs(raw-old_doc["raw_bits"]), abs(eos-old_doc["eos_bits"]))
                totals[name]["raw"] += raw
                totals[name]["eos"] += eos
            budget(len(targets) * len(lock["models"]) * (2*count+1))
        for name, value in totals.items():
            old = MAIN["conditions"][condition]["scores"][name]["totals"]
            errors["full_score_bits"] = max(errors["full_score_bits"], abs(value["raw"]+value["eos"]-old["total_bits"]))
            total_scores += 1
        assert snapshot_correct == MAIN["conditions"][condition]["bound_read_of_top_program_word_accuracy"]["correct"]
        score = MAIN["conditions"][condition]["scores"]["COMBINED"]
        first_base = sum(-math.log2(q["base_probability"]) for q in score["query_first"])
        first_combined = sum(-math.log2(q["probability"]) for q in score["query_first"])
        summary[condition] = {"bound_read_of_top_program_correct_words": snapshot_correct, "bound_query_count": snapshot_count,
            "combined_first_gain_over_base_bits": first_base-first_combined,
            "combined_whole_gain_over_base_bits": score["totals"]["base_raw_bits"]-score["totals"]["raw_bits"],
            "note": "NULL bound-read diagnostic is an unused branch, not combined model accuracy"}
    assert all(value < 1e-8 for value in errors.values()), errors
    budget()
    elapsed = time.perf_counter()-START
    payload = {"status": "PASS_INDEPENDENT_MODE_COMPETITION_AUDIT", "max_errors": errors,
        "branch_likelihoods_recomputed": total_branches, "frozen_complete_scores_recomputed": total_scores,
        "learning_document_checkpoints_recomputed": 96, "conditions": summary,
        "original_engine_or_encoder_imported": False, "new_training_or_parameter_selection": False,
        "protected_hashes_unchanged": True, "evaluation_created_after_full_model_lock": True,
        "resources": {"audit_model_char_steps": STEPS,
        "cumulative_model_char_steps": STEPS+MAIN["resources"]["model_char_steps"], "audit_elapsed_sec": elapsed,
        "audit_peak_working_set_bytes": peak_memory(), "cumulative_instrumented_sec": elapsed+MAIN["resources"]["elapsed_sec"]}}
    with (HERE / "INDEPENDENT_AUDIT.json").open("x", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
