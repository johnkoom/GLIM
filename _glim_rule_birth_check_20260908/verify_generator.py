"""Generate a fixed family of complete candidates; do not train or score an LM."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
VM_PATH = HERE.parent / "_glim_revision_check_20260907" / "verify_revision.py"
spec = importlib.util.spec_from_file_location("glim_revision_contract_vm", VM_PATH)
vm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = vm
spec.loader.exec_module(vm)

BUDGET = 10000
OFFSETS = (0, -1, -2, -4, -8)
ROLES = ("cho", "jung", "jong")
GROUPS = tuple((role, mode) for role in ROLES for mode in ("all", "latest"))
RAW = tuple(vm.char(o) for o in OFFSETS) + tuple(("word", i) for i in (1, 2, 3)) + tuple(
    vm.field(vm.char(o), role) for role in ROLES for o in OFFSETS
)
VALUES = tuple(vm.char(o) for o in OFFSETS) + tuple(("head", ("word", i)) for i in (1, 2, 3))
FIXTURE = "가나가나가나 각낙각낙각낙 가까가까 나너나너 빠바빠바 하한하한 가 나 다 가 나 라 🙂\n"


def jamo_number(symbol, role):
    if not isinstance(symbol, str) or len(symbol) != 1:
        return None
    n = ord(symbol) - 0xAC00
    if not 0 <= n < 11172:
        return None
    return {"cho": n // 588, "jung": (n // 28) % 21, "jong": n % 28}[role]


def build_catalog():
    parts, masks, mapping = {}, {}, {}
    for role, size in (("cho", 19), ("jung", 21), ("jong", 28)):
        stride = {"cho": 588, "jung": 28, "jong": 1}[role]
        lo, hi = vm.ROLE_SLICES[role]
        bits = [vm.encoder.encode_syllable(chr(0xAC00 + j * stride))[lo:hi]
                for j in range(size)]
        assert len(set(bits)) == size
        parts[role] = bits
        for j, value in enumerate(bits):
            mapping[(role, value)] = (role, j)
        choices = []
        for bit in range(hi - lo):
            mask = 1 << bit
            for wanted in (0, mask):
                allowed = tuple(j for j, value in enumerate(bits)
                                if int(value, 2) & mask == wanted)
                if 0 < len(allowed) < size:
                    choices.append((mask, wanted, allowed))
        masks[role] = tuple(choices)
    return parts, masks, mapping


PARTS, MASKS, ADDRESS_MAP = build_catalog()
original_evaluate = vm.evaluate


def evaluate_with_jamo(expr, events, t, read):
    if expr[0] == "jfield":
        symbol = vm.evaluate(expr[1], events, t, read)
        index = jamo_number(symbol, expr[2])
        return None if index is None else (expr[2], index)
    if expr[0] == "jmask":
        symbol = vm.evaluate(expr[1], events, t, read)
        index = jamo_number(symbol, expr[2])
        return index is not None and index in expr[3]
    return original_evaluate(expr, events, t, read)


# Only adds explicit independent Unicode-jamo primitives for the compiled control.
vm.evaluate = evaluate_with_jamo


def compile_expr(expr):
    if not isinstance(expr, tuple):
        return expr
    if expr and expr[0] == "field":
        return ("jfield", compile_expr(expr[1]), expr[2])
    if expr and expr[0] == "mask":
        _, source, role, mask, wanted = expr
        allowed = tuple(i for i, bits in enumerate(PARTS[role])
                        if int(bits, 2) & mask == wanted)
        return ("jmask", compile_expr(source), role, allowed)
    return tuple(compile_expr(item) for item in expr)


def compile_program(p):
    return vm.Program(tuple(vm.Rule(r.rid, compile_expr(r.guard),
                                    compile_expr(r.address), compile_expr(r.value))
                            for r in p.rules), compile_expr(p.query), p.mode)


def normalize_address(value):
    if isinstance(value, tuple):
        if len(value) == 2 and isinstance(value[0], str) and value[0] in ROLES:
            return ADDRESS_MAP.get(value, value)
        return tuple(normalize_address(item) for item in value)
    return value


def check_compilation(raw, jamo, label):
    assert raw.events == jamo.events, label
    assert raw.outputs == jamo.outputs, (label, "outputs")
    normalized = {rid: (normalize_address(address), value)
                  for rid, (address, value) in raw.rows.items()}
    assert normalized == jamo.rows, (label, "rows")
    assert all(d.valid() for d in jamo.outputs), (label, "probability")


def serialize(p):
    return json.dumps(asdict(p), ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def parameters(role, rank):
    radices = (len(RAW),) * 4 + (len(VALUES), len(OFFSETS), len(MASKS[role]))
    size = math.prod(radices)
    stride = 104729
    while math.gcd(stride, size) != 1:
        stride += 2
    assert rank < size
    n = rank * stride % size
    values = []
    for radix in radices:
        values.append(n % radix)
        n //= radix
    assert n == 0
    return values, size, stride


def candidate(index):
    role, mode = GROUPS[index % len(GROUPS)]
    axes, size, stride = parameters(role, index // len(GROUPS))
    a, b, c, d, value, offset, predicate = axes
    mask, wanted, _ = MASKS[role][predicate]
    source_key = (vm.lit(0), RAW[a])
    read_key = (vm.lit(0), RAW[b])
    target_key = (vm.lit(1), RAW[c])
    query = (vm.lit(1), RAW[d])
    first = vm.Rule(0, ("mask", vm.char(OFFSETS[offset]), role, mask, wanted),
                    source_key, VALUES[value])
    second = vm.Rule(1, vm.lit(True), target_key, vm.latest(read_key))
    p = vm.Program((first, second), query, mode)
    # The output reads only the derived bank, not the raw source bank.
    assert p.rules[0].guard[0] == "mask"
    assert p.rules[1].value[0] == "latest"
    assert p.rules[0].address[0] == vm.lit(0)
    assert p.rules[1].address[0] == p.query[0] == vm.lit(1)
    return p, {"role": role, "mode": mode, "axes": axes,
               "family_parameter_space": size, "stride": stride}


def check_program(p, number):
    baseline = vm.replay(p, FIXTURE)
    engine = vm.Corrector(p, FIXTURE)
    vm.same(engine.trace(), baseline, f"generated:{number}:initial")
    jamo_p = compile_program(p)
    jamo_base = vm.replay(jamo_p, FIXTURE)
    check_compilation(baseline, jamo_base, "compiled_base")
    jamo_engine = vm.Corrector(jamo_p, FIXTURE)
    vm.same(jamo_engine.trace(), jamo_base, "jamo_initial")

    without_field = replace(p, rules=(replace(p.rules[0], guard=vm.lit(True)), p.rules[1]))
    current_read_ref = p.rules[1].value[1][1]
    next_ref = RAW[(RAW.index(current_read_ref) + 1) % len(RAW)]
    shifted_read = replace(p, rules=(p.rules[0], replace(
        p.rules[1], value=vm.latest((vm.lit(0), next_ref)))))
    flags = {"extra_output_mass_present": any(d.extra for d in baseline.outputs)}
    for name, variant in (("field_removed", without_field), ("read_address_changed", shifted_read)):
        expected = vm.replay(variant, FIXTURE)
        actual = engine.revise(variant)
        vm.same(actual, expected, f"generated:{number}:{name}")
        compiled = compile_program(variant)
        jamo_expected = vm.replay(compiled, FIXTURE)
        jamo_actual = jamo_engine.revise(compiled)
        vm.same(jamo_actual, jamo_expected, f"jamo:{number}:{name}")
        check_compilation(actual, jamo_actual, name)
        assert engine.stats == jamo_engine.stats, (number, name, "influence work")
        flags[name + "_changes_output"] = baseline.outputs != expected.outputs
    return flags


def main():
    started = time.perf_counter()
    report = {
        "status": "RUNNING", "scope": "COMPLETE_CANDIDATE_GENERATOR_CONFORMANCE",
        "budget": BUDGET, "natural_corpus_used": False, "training": False,
        "gpu": False, "new_glim_operation_adopted": False,
        "supplied_structure": "two ordered record banks with a read-derived second write",
        "word_literal_dimension": 0,
        "deduplication": "syntactic AST identity, not behavioral equivalence",
        "jamo_control": "same program compiled from GLIM masks, not independent jamo learning",
    }
    try:
        output = HERE / "CANDIDATES.jsonl"
        if output.exists():
            raise FileExistsError("Refusing to overwrite an existing candidate run.")
        programs, seen, counts, group_info = [], set(), Counter(), {}
        generation_start = time.perf_counter()
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            for i in range(BUDGET):
                p, meta = candidate(i)
                body = serialize(p)
                assert body not in seen, (i, "duplicate complete AST")
                seen.add(body)
                group = meta["role"] + ":" + meta["mode"]
                counts[group] += 1
                group_info[group] = {k: v for k, v in meta.items() if k != "axes"}
                stream.write(json.dumps({"index": i, "program": asdict(p)},
                                        ensure_ascii=False, separators=(",", ":")) + "\n")
                programs.append(p)
        report["generation"] = {
            "candidates": len(programs), "syntactic_duplicates": BUDGET - len(seen),
            "missing_required_structure": 0, "group_counts": dict(counts),
            "group_parameters": group_info,
            "proper_single_bit_predicates": {r: len(MASKS[r]) for r in ROLES},
            "wall_seconds": time.perf_counter() - generation_start,
            "jsonl_bytes": output.stat().st_size,
        }
        selected = [i * (BUDGET - 1) // 255 for i in range(256)]
        assert len(set(selected)) == 256
        verification_start = time.perf_counter()
        flags, details = Counter(), []
        for i in selected:
            outcome = check_program(programs[i], i)
            flags.update({k: int(v) for k, v in outcome.items()})
            details.append({"candidate": i, **outcome})
        report["verification"] = {
            "candidates": len(selected), "fixture_scalar_count": len(FIXTURE),
            "fixture": FIXTURE, "selection": "floor(i * 9999 / 255), i=0..255",
            "activity_diagnostics": dict(flags), "details": details,
            "cold_vs_corrected_mismatches": 0, "jamo_compilation_mismatches": 0,
            "corrector_work_count_mismatches": 0, "trace_checks": dict(vm.CHECKS),
            "wall_seconds": time.perf_counter() - verification_start,
        }
        report["status"] = "PASS_GENERATOR_AND_EXECUTION_CONTRACT"
    except Exception:
        report["status"] = "FAIL_GENERATOR_OR_EXECUTION_CONTRACT"
        report["error"] = traceback.format_exc()
    report["total_wall_seconds"] = time.perf_counter() - started
    paths = [Path(__file__), HERE / "CONTRACT.md", VM_PATH, vm.ENCODER_PATH]
    if (HERE / "CANDIDATES.jsonl").exists():
        paths.append(HERE / "CANDIDATES.jsonl")
    report["hashes"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report["limitations"] = [
        "Candidates were generated from a supplied structural family, not discovered from natural text.",
        "No target losses were used to select a predictor; no natural-language quality is measured.",
        "Removing word constants removes those exception rules from this grammar.",
        "Compiled-jamo equality provides no raw58-specific advantage; execution speed is unmeasured.",
        "JSONL bytes are candidate serialization only, not peak RAM or total model memory.",
    ]
    (HERE / "RESULT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {k: v for k, v in report.items() if k != "verification"}
    if "verification" in report:
        compact["verification"] = {k: v for k, v in report["verification"].items()
                                   if k not in ("details", "fixture")}
    print(json.dumps(compact, ensure_ascii=True, indent=2))
    return 0 if report["status"] == "PASS_GENERATOR_AND_EXECUTION_CONTRACT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
