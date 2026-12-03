#!/usr/bin/env python3
"""105T: run the frozen 105D pipeline at a larger corpus prefix as an audit only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105


CODE_VERSION = "GLIM3_105T_CORPUS_CONTEXT_SCALE_AUDIT_LOCAL"
CARD = Path(__file__).with_name("GLIM3_105T_실험카드.md")
BASELINE = Path(__file__).with_name(
    "glim3_105d_csc64_subword_context_relation_key_dev_results.json"
)


def scale_configuration_audit(
    args: Any, corpus_sha256: str
) -> dict[str, Any]:
    """Permit only the preregistered 50M/100M audit without claiming 105D registration."""
    expected = {
        "train_chars": d105.TRAIN_CHARS,
        "hash_seed_count": len(d105.HASH_SEEDS),
        "context_controls": d105.CONTEXT_CONTROL_REPEATS,
        "atom_controls": d105.ATOM_CONTROL_REPEATS,
        "bootstrap_samples": d105.BOOTSTRAP_SAMPLES,
        "corpus_sha256": d105.REGISTERED_CORPUS_SHA256,
    }
    actual = {
        "train_chars": args.train_chars,
        "hash_seed_count": args.hash_seed_count,
        "context_controls": args.context_controls,
        "atom_controls": args.atom_controls,
        "bootstrap_samples": args.bootstrap_samples,
        "corpus_sha256": corpus_sha256,
    }
    exact_105d = actual == expected
    allowed = (
        args.train_chars in (50_000_000, 100_000_000)
        and args.hash_seed_count == len(d105.HASH_SEEDS)
        and args.context_controls == d105.CONTEXT_CONTROL_REPEATS
        and args.atom_controls == d105.ATOM_CONTROL_REPEATS
        and args.bootstrap_samples == d105.BOOTSTRAP_SAMPLES
        and corpus_sha256 == d105.REGISTERED_CORPUS_SHA256
        and not args.profile
        and not args.allow_sealed
    )
    if not (exact_105d or allowed):
        raise RuntimeError(f"unregistered 105T scale-audit configuration: {actual}")
    if exact_105d:
        return {
            "profile_exempt_from_full_configuration_gate": False,
            "expected": expected,
            "actual": actual,
            "exact_registered_configuration": True,
            "eligible_for_registered_research_verdict": True,
        }
    return {
        "profile_exempt_from_full_configuration_gate": False,
        "expected_105d": expected,
        "actual": actual,
        "exact_registered_configuration": False,
        "eligible_for_registered_research_verdict": False,
        "eligible_for_105t_scale_audit_only": True,
        "fresh_sealed_locked": True,
    }


def finish_audit(payload: dict[str, Any], args: Any) -> dict[str, Any]:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    if baseline["configuration"]["train_chars"] != 25_000_000:
        raise RuntimeError("105T baseline is not the sealed 25M 105D run")

    candidate = payload["candidate"]["dev_paraphrase"]
    coverage = payload["coverage"]["dev"]["query_valid_fraction_min"]
    ba = candidate["balanced_accuracy_mean"]
    seed_ba = candidate["seed_balanced_accuracy"]
    context_p95 = payload["matched_context_controls"]["dev_paraphrase_ba_p95"]
    atom_p95 = payload["matched_atom_controls"]["dev_paraphrase_ba_p95"]
    baseline_ba = baseline["candidate"]["dev_paraphrase"][
        "balanced_accuracy_mean"
    ]
    gates = {
        "dev_query_coverage_ge_090": coverage >= 0.90,
        "dev_paraphrase_gain_vs_25m_ge_004": ba - baseline_ba >= 0.04,
        "candidate_gt_context_control_p95": ba > context_p95,
        "candidate_gt_atom_control_p95": ba > atom_p95,
        "four_of_five_hash_seeds_ge_050": sum(x >= 0.50 for x in seed_ba) >= 4,
    }
    passed = all(gates.values())
    upstream_verdict = payload["verdict"]
    payload["code_version"] = CODE_VERSION
    payload["upstream_105d_verdict_diagnostic_only"] = upstream_verdict
    payload["verdict"] = (
        "CORPUS_CONTEXT_SCALE_SIGNAL_50M_PASS"
        if passed and args.train_chars == 50_000_000
        else "CORPUS_CONTEXT_SCALE_SIGNAL_100M_PASS"
        if passed
        else "CORPUS_CONTEXT_SCALE_SIGNAL_FAIL"
    )
    payload["scale_audit"] = {
        "wrapper_path": str(Path(__file__).resolve()),
        "wrapper_sha256": d105.sha256_file(Path(__file__).resolve()),
        "card_path": str(CARD.resolve()),
        "card_sha256": d105.sha256_file(CARD.resolve()),
        "baseline_path": str(BASELINE.resolve()),
        "baseline_result_sha256": d105.sha256_file(BASELINE.resolve()),
        "baseline_25m_dev_paraphrase_ba": baseline_ba,
        "candidate_dev_paraphrase_ba": ba,
        "gain_vs_25m": ba - baseline_ba,
        "context_control_p95": context_p95,
        "atom_control_p95": atom_p95,
        "gates": {**gates, "passed": passed},
        "claim_boundary": (
            "Scale-audit evidence only; never a 105D registered verdict or mainline promotion."
        ),
    }
    payload["mainline_promotion_authorized"] = False
    d105.atomic_json_dump(payload, Path(args.results).resolve())
    return payload


def main() -> None:
    args = d105.build_parser().parse_args()
    d105.registered_configuration_audit = scale_configuration_audit
    payload = d105.run(args)
    payload = finish_audit(payload, args)
    audit = payload["scale_audit"]
    print(
        "[105T-SCALE] "
        f"BA={audit['candidate_dev_paraphrase_ba']:.4f} "
        f"gain={audit['gain_vs_25m']:+.4f} "
        f"context_p95={audit['context_control_p95']:.4f} "
        f"atom_p95={audit['atom_control_p95']:.4f}"
    )
    print(f"[105T-VERDICT] {payload['verdict']}")


if __name__ == "__main__":
    main()
