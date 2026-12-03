"""Read-only independent string reference for a frozen diagnostic; no new training."""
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
ALPHAS = [i / 16 for i in range(1, 16)]
STEPS = 0


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def docs(name):
    return [json.loads(s) for s in (HERE / name).read_text(encoding="utf-8").splitlines()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Memory(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
          "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


def peak():
    k, p = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    p.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Memory), ctypes.c_ulong]
    m = Memory()
    m.cb = ctypes.sizeof(m)
    if not p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(m), m.cb):
        raise OSError("Cannot read memory")
    return m.PeakWorkingSetSize


RESULT = load("RESULT.json")


def budget(n):
    global STEPS
    STEPS += n
    if (STEPS + RESULT["resources"]["model_char_steps"] > 12000000 or
            time.perf_counter() - START + RESULT["resources"]["elapsed_sec"] > 120 or peak() > 256 * 2**20):
        raise RuntimeError("Audit exceeded remaining cumulative budget")


def reference_predictions(program, text, mode):
    """Completed-line reference, raw string keys, immutable value/origin records."""
    memory, predictions = {}, []

    def lookup(key):
        visited = set()
        while key in memory and key not in visited:
            visited.add(key)
            record = memory[key]
            if mode != "LIVE" or record[2] is None:
                return record
            key = record[2]
        return None

    for index, line in enumerate(text.splitlines(keepends=True)):
        prefix = ""
        for char in line:
            words = prefix.split(" ")
            q = {}
            if len(words) == 3 and words[program["query_form"][1]] == program["query_guard"]:
                if mode == "POOL":
                    distinct = {r[1]: r[0] for r in memory.values()}
                    options = list(distinct.values())
                else:
                    record = lookup(words[program["query_form"][0]])
                    options = [record[0]] if record is not None else []
                remaining = [v[len(words[2]):] + "\n" for v in options if v.startswith(words[2])]
                counts = Counter(s[0] for s in remaining)
                if counts:
                    q = {c: n / len(remaining) for c, n in counts.items()}
            predictions.append(q)
            prefix += char
        fields = line[:-1].split(" ")
        if not line.endswith("\n") or len(fields) != 3 or not all(fields):
            continue
        form = program["direct_form"]
        copy_form = program["copy_form"]
        direct = fields[form[1]] == program["direct_guard"]
        copy = copy_form is not None and fields[copy_form[1]] == program["copy_guard"]
        if direct and not copy:
            memory[fields[form[0]]] = (fields[form[2]], index, None)
        elif copy and not direct and mode != "NO_COPY":
            record = lookup(fields[copy_form[2]])
            if record is not None:
                memory[fields[copy_form[0]]] = (record[0], record[1], fields[copy_form[2]])
    budget(len(text))
    assert len(predictions) == len(text)
    return predictions


def pbase(base, c):
    return (base["counts"].get(c, 0) + 1 / base["omega"]) / (base["total"] + 1)


def audit():
    frozen = load("MODEL_LOCK.json")
    started = load("RUN_STARTED.json")
    assert RESULT["model_lock_sha256"] == sha(HERE / "MODEL_LOCK.json")
    for p, value in started["hashes"].items():
        assert sha(p) == value, p
    max_branch_error, max_score_error, max_weight_error = 0., 0., 0.
    audited_calibration_branches, audited_scores = 0, 0
    output = {}
    for condition, lock in frozen["conditions"].items():
        programs, base = lock["programs"], lock["base"]
        calibration = docs(f"{condition}_CAL.jsonl")
        evaluation = docs(f"{condition}_EVAL.jsonl")
        proposal = docs(f"{condition}_PROPOSAL.jsonl")
        counts = Counter(c for d in proposal for c in d["text"])
        counts["<EOS>"] += len(proposal)
        assert dict(counts) == base["counts"] and sum(counts.values()) == base["total"]
        assert (HERE / f"{condition}_EVAL.jsonl").stat().st_mtime_ns >= (HERE / "MODEL_LOCK.json").stat().st_mtime_ns
        # Recompute fixed branch likelihoods, using only saved records and the independent engine.
        for mode in ("BIND", "POOL", "NO_COPY"):
            expected = lock["models"][mode]
            deltas = []
            for program in programs:
                delta = [0.] * len(ALPHAS)
                for doc in calibration:
                    predicted = reference_predictions(program, doc["text"], mode)
                    for char, distribution in zip(doc["text"], predicted):
                        if distribution:
                            p0 = pbase(base, char)
                            for j, alpha in enumerate(ALPHAS):
                                probability = (1 - alpha) * p0 + alpha * distribution.get(char, 0)
                                delta[j] += math.log2(p0) - math.log2(probability)
                deltas.append(delta)
            for x, y in zip(deltas, expected["branch_delta_bits"]):
                max_branch_error = max(max_branch_error, *(abs(a - b) for a, b in zip(x, y)))
            prior = .5 / (15 * len(programs))
            terms = [math.log2(.5)] + [math.log2(prior) - d for row in deltas for d in row]
            high = max(terms)
            log_z = high + math.log2(math.fsum(2 ** (v - high) for v in terms))
            weights = [2 ** (v - log_z) for v in terms]
            expected_weights = [expected["baseline_posterior"]] + expected["branch_weights"]
            max_weight_error = max(max_weight_error, *(abs(a - b) for a, b in zip(weights, expected_weights)))
            recomputed_base = sum(-math.log2(pbase(base, c)) for d in calibration for c in d["text"])
            recomputed_base -= len(calibration) * math.log2(pbase(base, "<EOS>"))
            assert abs(recomputed_base - log_z - expected["training_sequence_mixture_bits"]) < 1e-8
            assert expected["training_sequence_mixture_bits"] <= expected["base_bits"] + 1 + 1e-8
            audited_calibration_branches += len(programs) * 15 + 1
        meta = load(f"{condition}_EVAL_META.json")
        complete_correct, complete_count = 0, 0
        oracle = RESULT["conditions"][condition]["top_program"]
        for doc in evaluation:
            pred = reference_predictions(oracle, doc["text"], "BIND")
            for query in meta[doc["id"]]["queries"]:
                if query["kind"] != "snapshot":
                    continue
                begin, answer = query["start"], query["word"] + "\n"
                complete_count += 1
                complete_correct += all(pred[begin + j].get(c, 0) == 1 for j, c in enumerate(answer))
        for name in ("BIND", "POOL", "NO_COPY", "INITIAL", "LIVE"):
            mode = "BIND" if name == "INITIAL" else name
            masses = [.25 / len(programs)] * len(programs) if name == "INITIAL" else lock["models"]["BIND" if name == "LIVE" else name]["alpha_masses"]
            total = 0.
            old_scores = RESULT["conditions"][condition]["scores"][name]
            for doc, old in zip(evaluation, old_scores["documents"]):
                predictions = [reference_predictions(program, doc["text"], mode) for program in programs]
                bits = 0.
                for i, char in enumerate(doc["text"]):
                    active = [(masses[k], rows[i]) for k, rows in enumerate(predictions) if rows[i]]
                    prob = pbase(base, char) * (1 - sum(w for w, _ in active))
                    prob += sum(w * q.get(char, 0) for w, q in active)
                    bits -= math.log2(prob)
                assert old["id"] == doc["id"]
                max_score_error = max(max_score_error, abs(bits - old["raw_bits"]))
                total += bits
            max_score_error = max(max_score_error, abs(total - old_scores["totals"]["raw_bits"]))
            audited_scores += 1
        cal = {mode: model["training_sequence_mixture_bits"] for mode, model in lock["models"].items()}
        output[condition] = {"complete_snapshot_words_correct": complete_correct, "complete_snapshot_word_count": complete_count,
                             "training_mixture_bits": cal, "calibration_pool_minus_bind_bits": cal["POOL"] - cal["BIND"],
                             "note": "Calibration contrast only; no post-hoc mode selected or new model evaluated"}
    assert max_branch_error < 1e-8 and max_score_error < 1e-8 and max_weight_error < 1e-8
    budget(0)
    payload = {"status": "PASS_INDEPENDENT_FROZEN_SCORE_AUDIT__NULL_BINDING_FAILURE_CONFIRMED",
               "calibration_branches_recomputed": audited_calibration_branches,
               "frozen_full_text_scores_recomputed": audited_scores,
               "max_branch_delta_error_bits": max_branch_error, "max_probability_weight_error": max_weight_error,
               "max_score_error_bits": max_score_error, "conditions": output,
               "protected_hashes_unchanged": True, "evaluation_created_after_model_lock": True,
               "source_algorithm_imported": False, "new_model_or_training_run": False,
               "resources": {"audit_model_char_steps": STEPS, "cumulative_model_char_steps": STEPS + RESULT["resources"]["model_char_steps"],
                   "audit_elapsed_sec": time.perf_counter() - START, "audit_peak_working_set_bytes": peak(),
                   "cumulative_instrumented_sec": time.perf_counter() - START + RESULT["resources"]["elapsed_sec"]}}
    with (HERE / "INDEPENDENT_AUDIT.json").open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    audit()
