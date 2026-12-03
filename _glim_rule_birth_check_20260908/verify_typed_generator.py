"""Type-compatible complete candidate generation; no natural learner or GPU."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE_PATH = HERE / "verify_generator.py"
spec = importlib.util.spec_from_file_location("glim_candidate_generator_contract", CORE_PATH)
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
vm = core.vm

# Construct joint bindings by disjoint representation domains, not by text targets.
DOMAINS = (tuple(range(8)), tuple(range(8, 13)), tuple(range(13, 18)), tuple(range(18, 23)))
PAIRS = tuple((a, b) for domain in DOMAINS for a in domain for b in domain)
assert len(PAIRS) == 139


def ast_type(expr):
    if expr[0] in ("char", "word"):
        return "raw_string"
    if expr[0] == "field":
        return expr[2]
    raise AssertionError(("unexpected key expression", expr))


def compatible(p):
    a = p.rules[0].address[1]
    b = p.rules[1].value[1][1]
    c = p.rules[1].address[1]
    d = p.query[1]
    return ast_type(a) == ast_type(b) and ast_type(c) == ast_type(d)


def old_ast_audit():
    counts = Counter()
    with (HERE / "CANDIDATES.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            p = json.loads(line)["program"]
            a = p["rules"][0]["address"][1]
            b = p["rules"][1]["value"][1][1]
            c = p["rules"][1]["address"][1]
            d = p["query"][1]
            good = ast_type(a) == ast_type(b) and ast_type(c) == ast_type(d)
            counts["candidates"] += 1
            counts["both_type_compatible"] += good
            counts["statically_uniform_forever"] += not good
    assert counts["candidates"] == 10000
    assert counts["statically_uniform_forever"] == 9244
    return dict(counts)


def candidate(index):
    role, mode = core.GROUPS[index % len(core.GROUPS)]
    radices = (len(PAIRS), len(PAIRS), len(core.VALUES), len(core.OFFSETS), len(core.MASKS[role]))
    size = math.prod(radices)
    stride = 104729
    while math.gcd(stride, size) != 1:
        stride += 2
    rank = index // len(core.GROUPS)
    assert rank < size
    n = rank * stride % size
    axes = []
    for radix in radices:
        axes.append(n % radix)
        n //= radix
    assert n == 0
    ab, cd, value, offset, predicate = axes
    a, b = PAIRS[ab]
    c, d = PAIRS[cd]
    mask, wanted, _ = core.MASKS[role][predicate]
    r0 = vm.Rule(0, ("mask", vm.char(core.OFFSETS[offset]), role, mask, wanted),
                 (vm.lit(0), core.RAW[a]), core.VALUES[value])
    r1 = vm.Rule(1, vm.lit(True), (vm.lit(1), core.RAW[c]),
                 vm.latest((vm.lit(0), core.RAW[b])))
    p = vm.Program((r0, r1), (vm.lit(1), core.RAW[d]), mode)
    assert p.rules[0].guard[0] == "mask" and p.rules[1].value[0] == "latest"
    assert p.rules[0].address[0] == vm.lit(0)
    assert p.rules[1].address[0] == p.query[0] == vm.lit(1)
    assert compatible(p)
    return p, {"role": role, "mode": mode, "family_parameter_space": size, "stride": stride}


def main():
    started = time.perf_counter()
    report = {
        "status": "RUNNING", "scope": "STATIC_TYPE_PRUNING_AND_GENERATOR_CONFORMANCE",
        "natural_corpus_used": False, "training": False, "gpu": False,
        "new_glim_operation_adopted": False,
        "budget": core.BUDGET, "source_read_pairs": len(PAIRS),
        "domain_sizes": [len(x) for x in DOMAINS],
        "supplied_structure": "two record banks, one raw write and one read-derived write",
        "deduplication": "syntactic AST identity, not behavioral equivalence",
        "jamo_control": "same program compiled from raw58; not independently learned",
    }
    try:
        report["previous_generator_ast_audit"] = old_ast_audit()
        output = HERE / "CANDIDATES_TYPED.jsonl"
        if output.exists():
            raise FileExistsError("Refusing to overwrite an existing candidate run.")
        generation_start = time.perf_counter()
        programs, seen, counts, info = [], set(), Counter(), {}
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            for i in range(core.BUDGET):
                p, meta = candidate(i)
                body = core.serialize(p)
                assert body not in seen
                seen.add(body)
                assert compatible(p)
                group = meta["role"] + ":" + meta["mode"]
                counts[group] += 1
                info[group] = meta
                stream.write(json.dumps({"index": i, "program": asdict(p)},
                                        ensure_ascii=False, separators=(",", ":")) + "\n")
                programs.append(p)
        report["generation"] = {
            "candidates": len(programs), "syntactic_duplicates": core.BUDGET - len(seen),
            "missing_required_structure": 0, "type_incompatible_candidates": 0,
            "group_counts": dict(counts), "group_parameters": info,
            "wall_seconds": time.perf_counter() - generation_start,
            "jsonl_bytes": output.stat().st_size,
        }
        selected = [i * (core.BUDGET - 1) // 255 for i in range(256)]
        assert len(set(selected)) == 256
        verification_start = time.perf_counter()
        flags, details = Counter(), []
        for index in selected:
            outcome = core.check_program(programs[index], index)
            flags.update({k: int(v) for k, v in outcome.items()})
            details.append({"candidate": index, **outcome})
        report["verification"] = {
            "candidates": len(selected), "fixture": core.FIXTURE,
            "fixture_scalar_count": len(core.FIXTURE),
            "selection": "floor(i * 9999 / 255), i=0..255",
            "activity_diagnostics": dict(flags), "details": details,
            "active_and_field_effect": sum(x["extra_output_mass_present"] and x["field_removed_changes_output"] for x in details),
            "active_and_read_effect": sum(x["extra_output_mass_present"] and x["read_address_changed_changes_output"] for x in details),
            "active_and_both_effects": sum(x["extra_output_mass_present"] and x["field_removed_changes_output"] and x["read_address_changed_changes_output"] for x in details),
            "cold_vs_corrected_mismatches": 0, "jamo_compilation_mismatches": 0,
            "corrector_work_count_mismatches": 0, "trace_checks": dict(vm.CHECKS),
            "wall_seconds": time.perf_counter() - verification_start,
        }
        report["status"] = "PASS_TYPED_GENERATOR_AND_EXECUTION_CONTRACT"
    except Exception:
        report["status"] = "FAIL_TYPED_GENERATOR_OR_EXECUTION_CONTRACT"
        report["error"] = traceback.format_exc()
    report["total_wall_seconds"] = time.perf_counter() - started
    paths = [Path(__file__), HERE / "TYPED_CONTRACT.md", CORE_PATH, core.VM_PATH, vm.ENCODER_PATH,
             HERE / "CANDIDATES.jsonl"]
    if (HERE / "CANDIDATES_TYPED.jsonl").exists():
        paths.append(HERE / "CANDIDATES_TYPED.jsonl")
    report["hashes"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report["limitations"] = [
        "Type compatibility proves possible domain equality, not useful learned relations.",
        "Static pruning is sound for independent complete programs in this two-bank family only.",
        "Activity in one handwritten fixture is not natural-language prediction quality.",
        "No output losses, trained selection, natural-data cost, peak memory or energy were measured.",
        "Compiled-jamo equality does not measure raw58 versus jamo native execution cost.",
    ]
    (HERE / "RESULT_TYPED.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {k: v for k, v in report.items() if k not in ("verification", "hashes")}
    if "verification" in report:
        compact["verification"] = {k: v for k, v in report["verification"].items()
                                   if k not in ("details", "fixture")}
    print(json.dumps(compact, ensure_ascii=True, indent=2))
    return 0 if report["status"] == "PASS_TYPED_GENERATOR_AND_EXECUTION_CONTRACT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
