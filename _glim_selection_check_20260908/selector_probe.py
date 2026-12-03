"""Prepared natural selector diagnostic. --self-test never loads natural text."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import pickle
import sys
import time
import traceback
from collections import Counter, deque
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "MANIFEST_V2.json"
CORE_PATH = HERE.parent / "_glim_rule_birth_check_20260908" / "verify_generator.py"
POOL = HERE.parent / "_glim_rule_birth_check_20260908" / "CANDIDATES_TYPED.jsonl"
# The authoritative pool hash is read from the completed typed run and locked by self-test.
IDS = (18,235,626,855,1073,1674,2065,2121,2512,2903,3127,3518,3735,3965,4404,4795,
       5025,5242,5633,6019,6290,6681,7073,7470,7741,7959,8350,8579,8965,9356,9585,9977)
spec = importlib.util.spec_from_file_location("glim_selector_prior_contract", CORE_PATH)
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
vm = core.vm


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(value):
    return tuple(freeze(v) for v in value) if isinstance(value, list) else value


def load_pool():
    provenance = json.loads((POOL.parent / "RESULT_TYPED.json").read_text(encoding="utf-8"))
    expected = provenance["hashes"][str(POOL)]
    assert sha(POOL) == expected
    found, eligible = {}, []
    for line in POOL.open(encoding="utf-8"):
        item = json.loads(line)
        obj = item["program"]
        p = vm.Program(tuple(vm.Rule(r["rid"], freeze(r["guard"]), freeze(r["address"]),
                                     freeze(r["value"])) for r in obj["rules"]),
                       freeze(obj["query"]), obj["mode"])
        if p.rules[0].address[1][0] == "word" and p.rules[1].value[1][1][0] == "word" and p.rules[0].value[0] == "char":
            eligible.append(item["index"])
        if item["index"] in IDS:
            found[item["index"]] = p
    assert len(eligible) == 414
    assert tuple(eligible[i * (len(eligible) - 1) // 31] for i in range(32)) == IDS
    assert len(found) == 32
    return found


class Base:
    def __init__(self, records):
        self.counts = Counter()
        for r in records:
            self.counts.update(r["text"])
            self.counts[vm.EOS] += 1
        self.n = sum(self.counts.values())

    def probability(self, target):
        return (self.counts[target] + 1 / vm.OMEGA_SIZE) / (self.n + 1)

    def exact(self, target):
        return (Fraction(self.counts[target]) + Fraction(1, vm.OMEGA_SIZE)) / (self.n + 1)


def metric(char_bits, eos_bits, chars, paragraphs):
    return {"char_bits": char_bits, "eos_bits": eos_bits, "total_bits": char_bits + eos_bits,
            "raw_scalars": chars, "paragraphs": paragraphs,
            "raw_bpc": char_bits / chars if chars else None,
            "total_bits_per_raw_scalar": (char_bits + eos_bits) / chars if chars else None,
            "bits_per_prediction_event": (char_bits + eos_bits) / (chars + paragraphs)}


class Engine:
    """Sequential indexed execution; individual rows and their origins are retained."""
    def __init__(self, program):
        self.p = program
        self.time = 0
        self.source_latest = {}
        self.output_latest = {}
        self.output_counts = {}
        self.output_totals = Counter()
        self.rows = {}
        self.origins = {}
        self.raw_records = []
        self.fields = {}
        self.work = Counter()

    def expr(self, e, text, t, words):
        op = e[0]
        if op == "lit":
            return e[1]
        if op == "char":
            assert e[1] in core.OFFSETS
            i = t + e[1]
            return text[i] if 0 <= i <= t else None
        if op == "word":
            return words[e[1] - 1] if len(words) >= e[1] else None
        if op == "head":
            word = self.expr(e[1], text, t, words)
            return word[0] if word else None
        if op in ("field", "jfield"):
            c = self.expr(e[1], text, t, words)
            if c is None:
                return None
            if op == "jfield":
                index = core.jamo_number(c, e[2])
                return None if index is None else (e[2], index)
            if c not in self.fields:
                self.fields[c] = vm.encoder.encode_syllable(c)
            bits = self.fields[c]
            if bits is None:
                return None
            lo, hi = vm.ROLE_SLICES[e[2]]
            return (e[2], bits[lo:hi])
        raise AssertionError(("unsupported prepared expression", e))

    def address(self, exprs, text, t, words):
        values = tuple(self.expr(e, text, t, words) for e in exprs)
        return None if any(x is None for x in values) else values

    def guard(self, e, text, t, words):
        if e[0] == "lit":
            return e[1]
        assert e[0] in ("mask", "jmask")
        if e[0] == "jmask":
            c = self.expr(e[1], text, t, words)
            j = core.jamo_number(c, e[2])
            return j is not None and j in e[3]
        part = self.expr(("field", e[1], e[2]), text, t, words)
        return part is not None and int(part[1], 2) & e[3] == e[4]

    def snapshot(self, address):
        if address is None or not self.output_totals[address]:
            return Counter()
        if self.p.mode == "latest":
            return Counter({self.output_latest[address][1]: 1})
        return self.output_counts[address].copy()

    def probability(self, address, target, base):
        p0 = base.probability(target)
        total = self.output_totals.get(address, 0) if address is not None else 0
        if not total:
            return p0
        if self.p.mode == "latest":
            q = int(self.output_latest[address][1] == target)
        else:
            q = self.output_counts[address].get(target, 0) / total
        return p0 / 2 + q / 2

    def record(self, record, base=None, collect=False):
        text = record["text"]
        self.raw_records.append(record)
        words, start = deque(maxlen=3), None
        contexts = [Counter()] if collect else None
        char_losses, eos_losses = [], []
        if base is not None:
            first = text[0] if text else vm.EOS
            (char_losses if text else eos_losses).append(-math.log2(base.probability(first)))
        r0, r1 = self.p.rules
        assert r1.guard == vm.lit(True) and r1.value[0] == "latest"
        for t, c in enumerate(text):
            self.work["observed_scalars"] += 1
            if c in vm.WHITESPACE:
                if start is not None:
                    words.appendleft(text[start:t] if t - start <= 32 else None)
                    start = None
            elif start is None:
                start = t
            # The derived write reads old source memory before either new write commits.
            read_key = self.address(r1.value[1], text, t, words)
            origin = self.source_latest.get(read_key) if read_key is not None else None
            destination = self.address(r1.address, text, t, words)
            self.work["source_queries"] += 1
            pending0 = None
            if self.guard(r0.guard, text, t, words):
                source_key = self.address(r0.address, text, t, words)
                value = self.expr(r0.value, text, t, words)
                if source_key is not None and vm.legal(value):
                    pending0 = (source_key, value)
            if pending0 is not None:
                rid = (self.time, 0)
                self.rows[rid] = pending0
                self.origins[rid] = None
                self.source_latest[pending0[0]] = (rid, pending0[1])
                self.work["source_rows"] += 1
            if origin is not None and destination is not None:
                rid, value = (self.time, 1), origin[1]
                self.rows[rid] = (destination, value)
                self.origins[rid] = origin[0]
                self.output_latest[destination] = (rid, value)
                self.output_counts.setdefault(destination, Counter())[value] += 1
                self.output_totals[destination] += 1
                self.work["derived_rows"] += 1
            if collect or base is not None:
                address = self.address(self.p.query, text, t, words)
                self.work["output_queries"] += 1
                if collect:
                    contexts.append(self.snapshot(address))
                if base is not None:
                    target = text[t + 1] if t + 1 < len(text) else vm.EOS
                    p = self.probability(address, target, base)
                    assert 0 < p <= 1
                    (eos_losses if target == vm.EOS else char_losses).append(-math.log2(p))
            self.time += 1
        return contexts, (math.fsum(char_losses), math.fsum(eos_losses))

    def replay(self, records, deadline=None):
        for record in records:
            if deadline:
                deadline()
            self.record(record)

    def score(self, records, base, deadline=None):
        char_bits, eos_bits = [], []
        for record in records:
            if deadline:
                deadline()
            _, (a, b) = self.record(record, base=base)
            char_bits.append(a)
            eos_bits.append(b)
        return metric(math.fsum(char_bits), math.fsum(eos_bits),
                      sum(len(r["text"]) for r in records), len(records))


def baseline_score(records, base):
    return metric(math.fsum(-math.log2(base.probability(c)) for r in records for c in r["text"]),
                  len(records) * -math.log2(base.probability(vm.EOS)),
                  sum(len(r["text"]) for r in records), len(records))


def save_state(arm, engine):
    sections = {
        "program": asdict(engine.p), "time": engine.time,
        "raw_records": engine.raw_records, "rows": engine.rows, "origins": engine.origins,
        "source_latest": engine.source_latest, "output_latest": engine.output_latest,
        "output_counts": engine.output_counts, "output_totals": engine.output_totals,
        "field_cache": engine.fields,
    }
    path = HERE / ("STATE_" + arm + ".pkl")
    with path.open("xb") as stream:
        pickle.dump(sections, stream, protocol=5)
    return {
        "file": path.name, "bytes": path.stat().st_size, "sha256": sha(path),
        "section_serialized_bytes": {name: len(pickle.dumps(value, protocol=5)) for name, value in sections.items()},
        "accounting_note": "Section byte counts are standalone serializations and are not additive because the full pickle shares objects.",
    }


def reference(program, records):
    """Independent linear-list execution, with native record-local raw references."""
    rows, origins, contexts, global_start = {}, {}, [], 0
    for record in records:
        events = tuple(record["text"])
        local_contexts = [Counter()]
        def read(address, local_cutoff):
            return [(rid, value) for rid, (stored, value) in rows.items()
                    if address is not None and stored == address and rid[0] < global_start + local_cutoff]
        for t in range(len(events)):
            pending, pending_origins = [], {}
            for rule in program.rules:
                row = vm.execute_rule(rule, events, t, read)
                if row is not None:
                    rid = (global_start + t, rule.rid)
                    pending.append((rid, row))
                    if rule.rid == 1:
                        k = vm.eval_key(rule.value[1], events, t, read)
                        possible = read(k, t)
                        pending_origins[rid] = max(possible, key=lambda x: x[0])[0]
                    else:
                        pending_origins[rid] = None
            rows.update(pending)
            origins.update(pending_origins)
            k = vm.eval_key(program.query, events, t, read)
            matches = read(k, t + 1)
            if program.mode == "latest" and matches:
                matches = [max(matches, key=lambda r: r[0])]
            local_contexts.append(Counter(v for _, v in matches))
        contexts.append(local_contexts)
        global_start += len(events)
    return rows, origins, contexts


def choose(baseline, candidates):
    winner, best = None, baseline
    for cid, score in sorted(candidates.items()):
        if score < best - 1e-10:
            winner, best = cid, score
    return winner, best


def peak_working_set():
    if os.name != "nt":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        c = Counters()
        c.cb = ctypes.sizeof(c)
        ok = psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return int(c.PeakWorkingSetSize) if ok else None
    except (OSError, AttributeError):
        return None


def self_test():
    started = time.perf_counter()
    programs = load_pool()
    records = [{"paragraph_id": str(i), "text": s} for i, s in enumerate(
        ("가 나 가 나 ", "다 가 나 각 낙 ", "", "나 가 🙂\n", "x" * 33 + " 나 가 ", "ㄱᅡ\t나 가 "))]
    base = Base(records[:3])
    known = set(base.counts)
    mass = sum((base.exact(c) for c in known), Fraction(0))
    mass += Fraction(vm.OMEGA_SIZE - len(known), vm.OMEGA_SIZE * (base.n + 1))
    assert mass == 1 and base.exact("未") > 0
    tests, distributions, max_error = 0, 0, 0.0
    for cid, p in programs.items():
        for variant in (p, replace(p, rules=(replace(p.rules[0], guard=vm.lit(True)), p.rules[1])), core.compile_program(p)):
            expected_rows, expected_origins, expected_contexts = reference(variant, records)
            engine, got = Engine(variant), []
            for record in records:
                contexts, _ = engine.record(record, collect=True)
                got.append(contexts)
            assert engine.rows == expected_rows
            assert engine.origins == expected_origins
            assert got == expected_contexts
            fresh = Engine(variant)
            measured = fresh.score(records, base)
            char_losses, eos_losses = [], []
            for record, contexts in zip(records, expected_contexts):
                for target, counts in zip(list(record["text"]) + [vm.EOS], contexts):
                    p0 = base.exact(target)
                    q = p0 if not counts else p0 / 2 + Fraction(counts[target], 2 * sum(counts.values()))
                    loss = -math.log2(float(q))
                    (eos_losses if target == vm.EOS else char_losses).append(loss)
                    distributions += 1
            exact_total = math.fsum(char_losses) + math.fsum(eos_losses)
            error = abs(exact_total - measured["total_bits"])
            assert error < 1e-10
            max_error = max(max_error, error)
            tests += 1
    # A uniform baseline can falsely make an unhelpful constant proposal look good.
    prior = Base([{"text": "가" * 90 + "나" * 10}])
    targets = "가" * 90 + "나" * 10
    uniform_plain = len(targets) * math.log2(vm.OMEGA_SIZE)
    uniform_mixed = math.fsum(-math.log2(1 / (2 * vm.OMEGA_SIZE) + (0.5 if c == "나" else 0)) for c in targets)
    empirical_plain = math.fsum(-math.log2(prior.probability(c)) for c in targets)
    empirical_mixed = math.fsum(-math.log2(prior.probability(c) / 2 + (0.5 if c == "나" else 0)) for c in targets)
    assert uniform_mixed < uniform_plain and empirical_mixed > empirical_plain
    # Selection has no heldout argument; baseline and deterministic ties are explicit choices.
    assert choose(10.0, {4: 9.0, 2: 8.0}) == (2, 8.0)
    assert choose(10.0, {1: 10.0, 2: 11.0}) == (None, 10.0)
    assert choose(10.0, {4: 9.0, 2: 9.0}) == (2, 9.0)
    output = {
        "status": "PASS_SELECTOR_SELF_TEST", "natural_text_loaded": False,
        "program_variants": tests, "native_record_cases_per_variant": len(records),
        "all_rows_origins_and_read_counts_equal": True, "target_probabilities_checked": distributions,
        "max_total_bits_error": max_error, "all_scalar_plus_eos_mass": str(mass),
        "selection_baseline_and_tie_tests": 3,
        "uniform_baseline_false_positive_witness": {
            "uniform_gain_bits_per_target": (uniform_plain - uniform_mixed) / len(targets),
            "empirical_gain_bits_per_target": (empirical_plain - empirical_mixed) / len(targets),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "peak_working_set_bytes": peak_working_set(),
        "hashes": {str(p): sha(p) for p in (Path(__file__), HERE / "CONTRACT.md", MANIFEST_PATH,
                                           HERE / "prepare_data.py", HERE / "prepare_data_v2.py",
                                           POOL, CORE_PATH, core.VM_PATH, vm.ENCODER_PATH)},
    }
    (HERE / "SELF_TEST.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=True, indent=2))


def load_data(split, manifest):
    entry = manifest["splits"][split]
    path = HERE / entry["file"]
    assert sha(path) == entry["sha256"]
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    assert sum(len(r["text"]) for r in rows) == entry["raw_scalars"]
    assert len(rows) == entry["paragraphs"]
    return rows


def natural():
    started = time.perf_counter()
    assert not any((HERE / name).exists() for name in ("RESULT.json", "SELECTION_LOCK.json", "RUN_STARTED.json")), "natural probe already started"
    check = json.loads((HERE / "SELF_TEST.json").read_text(encoding="utf-8"))
    assert check["status"] == "PASS_SELECTOR_SELF_TEST"
    assert all(sha(path) == digest for path, digest in check["hashes"].items())
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["status"] == "PASS_NATIVE_INPUT_SCHEMA_AND_EXACT_PARAGRAPH_SEPARATION"
    assert manifest["identical_nonempty_paragraph_texts_across_splits"] == {"A_B": 0, "A_C": 0, "B_C": 0}
    phases = {}
    report = {"status": "RUNNING", "scope": "LOCKED_WORD_RULE_SELECTOR_DIAGNOSTIC",
              "gpu": False, "new_glim_operation_adopted": False, "candidate_ids": IDS,
              "source_manifest_sha256": sha(MANIFEST_PATH), "phases": phases}
    with (HERE / "RUN_STARTED.json").open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "unix_time": time.time(), "input_manifest_sha256": sha(MANIFEST_PATH),
                   "selector_sha256": sha(__file__), "contract_sha256": sha(HERE / "CONTRACT.md")}, stream, indent=2)
    def deadline():
        if time.perf_counter() - started > 180:
            raise RuntimeError("STOP_WALL_TIME_LIMIT_180_SECONDS")
        peak = peak_working_set()
        if peak is not None and peak > 768 * 1024 ** 2:
            raise RuntimeError("STOP_PEAK_WORKING_SET_LIMIT_768_MIB")
    try:
        stage = time.perf_counter()
        programs = load_pool()
        A, B = load_data("A", manifest), load_data("B", manifest)
        base_A = Base(A)
        phases["pool_and_A_B_loading_and_base_seconds"] = time.perf_counter() - stage
        base_B = baseline_score(B, base_A)
        tables, winners, variant_sets = {}, {}, {}
        for arm in ("TRUE", "FIELD_REMOVED"):
            stage = time.perf_counter()
            variants = {cid: p if arm == "TRUE" else replace(p, rules=(replace(p.rules[0], guard=vm.lit(True)), p.rules[1])) for cid, p in programs.items()}
            variant_sets[arm] = variants
            table = {}
            for n, (cid, p) in enumerate(variants.items(), 1):
                deadline()
                candidate_started = time.perf_counter()
                engine = Engine(p)
                engine.replay(A, deadline)
                result = engine.score(B, base_A, deadline)
                table[cid] = {"selection": result, "source_and_derived_rows": len(engine.rows),
                              "work": dict(engine.work), "seconds": time.perf_counter() - candidate_started}
                if n % 8 == 0:
                    print(json.dumps({"phase": "selection", "arm": arm, "completed": n, "of": 32}), flush=True)
            winner, best = choose(base_B["total_bits"], {cid: x["selection"]["total_bits"] for cid, x in table.items()})
            winners[arm] = {"candidate_id": winner, "selection_total_bits": best}
            tables[arm] = table
            phases[arm + "_all_A_replay_and_B_selection_seconds"] = time.perf_counter() - stage
        # C is first opened only after these choices are serialized and locked.
        stage = time.perf_counter()
        lock = {"status": "SELECTION_FROZEN_BEFORE_C", "winners": winners, "base_B": base_B,
                "candidate_ids": IDS, "pool_sha256": sha(POOL), "source_manifest_sha256": report["source_manifest_sha256"],
                "selector_source_sha256": sha(__file__), "selection_tables": tables}
        with (HERE / "SELECTION_LOCK.json").open("x", encoding="utf-8") as stream:
            json.dump(lock, stream, ensure_ascii=False, indent=2)
        phases["selection_lock_serialization_seconds"] = time.perf_counter() - stage
        del engine
        stage = time.perf_counter()
        C = load_data("C", manifest)
        base_final = Base(A + B)
        final = {"BASE": baseline_score(C, base_final)}
        base_state = {"counts": dict(base_final.counts), "observations_including_eos": base_final.n,
                      "target_space": vm.OMEGA_SIZE, "uniform_pseudocount_mass": 1,
                      "source_manifest_sha256": report["source_manifest_sha256"]}
        base_path = HERE / "BASE_STATE.json"
        with base_path.open("x", encoding="utf-8") as stream:
            json.dump(base_state, stream, ensure_ascii=False, separators=(",", ":"))
        report["baseline_state"] = {"file": base_path.name, "bytes": base_path.stat().st_size,
                                    "sha256": sha(base_path), "observed_target_types": len(base_final.counts)}
        phases["C_loading_base_refit_baseline_score_and_serialization_seconds"] = time.perf_counter() - stage
        chosen = {}
        for arm in ("TRUE", "FIELD_REMOVED"):
            cid = winners[arm]["candidate_id"]
            chosen[arm] = variant_sets[arm][cid] if cid is not None else None
        if chosen["TRUE"] is None:
            chosen["READ_SHIFT"] = chosen["COMPILED_JAMO"] = None
        else:
            p = chosen["TRUE"]
            old_slot = p.rules[1].value[1][1][1]
            new_key = (vm.lit(0), ("word", old_slot % 3 + 1))
            chosen["READ_SHIFT"] = replace(p, rules=(p.rules[0], replace(p.rules[1], value=vm.latest(new_key))))
            chosen["COMPILED_JAMO"] = core.compile_program(p)
        state_counts = {}
        for arm, p in chosen.items():
            deadline()
            stage = time.perf_counter()
            if p is None:
                final[arm] = dict(final["BASE"])
                state_counts[arm] = {"selected_base": True}
            else:
                engine = Engine(p)
                engine.replay(A + B, deadline)
                final[arm] = engine.score(C, base_final, deadline)
                state_counts[arm] = {"rows": len(engine.rows), "source_keys": len(engine.source_latest),
                                     "output_keys": len(engine.output_totals), "output_key_value_cells": sum(len(c) for c in engine.output_counts.values()),
                                     "raw_records": len(engine.raw_records), "work": dict(engine.work),
                                     "serialized_state": save_state(arm, engine)}
                del engine
            phases[arm + "_final_replay_and_C_seconds"] = time.perf_counter() - stage
            deadline()
        assert abs(final["TRUE"]["total_bits"] - final["COMPILED_JAMO"]["total_bits"]) < 1e-10
        gains = {arm: {"raw_bpc_gain_vs_base": final["BASE"]["raw_bpc"] - score["raw_bpc"],
                       "total_bits_per_raw_scalar_gain_vs_base": final["BASE"]["total_bits_per_raw_scalar"] - score["total_bits_per_raw_scalar"]}
                 for arm, score in final.items() if arm != "BASE"}
        g = gains["TRUE"]
        positive = winners["TRUE"]["candidate_id"] is not None and g["raw_bpc_gain_vs_base"] >= .01 and g["total_bits_per_raw_scalar_gain_vs_base"] >= .01
        report.update({"status": "LIMITED_NATURAL_SELECTOR_POSITIVE" if positive else "NO_NATURAL_GAIN_IN_LOCKED_PROBE",
                       "winners": winners, "final_scores": final, "gains": gains, "state_counts": state_counts,
                       "field_margin_total_bits_per_raw_scalar": final["FIELD_REMOVED"]["total_bits_per_raw_scalar"] - final["TRUE"]["total_bits_per_raw_scalar"],
                       "compiled_jamo_total_bits_difference": final["TRUE"]["total_bits"] - final["COMPILED_JAMO"]["total_bits"],
                       "test_raw_scalars": manifest["splits"]["C"]["raw_scalars"], "test_eos_predictions": manifest["splits"]["C"]["paragraphs"]})
    except Exception:
        report.update({"status": "STOPPED_INPUT_IMPLEMENTATION_OR_RESOURCE_GATE", "error": traceback.format_exc()})
    report["total_elapsed_seconds"] = time.perf_counter() - started
    report["peak_working_set_bytes"] = peak_working_set()
    report["energy_measured"] = False
    report["limitations"] = ["A small selector diagnostic is not a Transformer comparison or raw58 ownership result.",
                             "Existing candidate-generation artifacts were reused; their historical cost is not a new end-to-end measurement.",
                             "Every candidate is cold replayed; no incremental-correction speed advantage is claimed.",
                             "Selected program and base are frozen on C; causal ledger updates still consume prior C observations.",
                             "Exact cross-split documents and nonempty paragraphs are disjoint; near-duplicate and topic overlap remain unverified."]
    report["hashes"] = {str(p): sha(p) for p in (Path(__file__), HERE / "CONTRACT.md", MANIFEST_PATH, POOL)}
    (HERE / "RESULT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["status"] != "STOPPED_INPUT_IMPLEMENTATION_OR_RESOURCE_GATE" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--run-natural", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        raise SystemExit(natural())
