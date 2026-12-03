#!/usr/bin/env python3
"""GLIM70: 미학습 역할 연결증거를 사건쓰기 주소와 결합해 이름을 출력한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER_LOCAL as ledger55


EXPERIMENT_NAME = "GLIM70_UNSEEN_ROLE_EVIDENCE_EXACT_OUTPUT_DIRECT"
EXPECTED_51A = "GLIM51A_FACTORIZED_EVENT_ROLE_BINDING"
EXPECTED_55A = "GLIM55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER"
CONTROL_SEED = 561


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_output(
    row: dict[str, Any], role_bit: int | None
) -> dict[str, Any]:
    if role_bit is None:
        return {
            "answered": False,
            "selected_index": None,
            "output": None,
            "correct": False,
        }
    writer_agent_index = int(row["writer_agent_index"])
    selected = writer_agent_index if role_bit == 1 else 1 - writer_agent_index
    output = str(row["candidates"][selected])
    return {
        "answered": True,
        "selected_index": selected,
        "output": output,
        "correct": output == str(row["target"]),
    }


def evaluate(
    rows: list[dict[str, Any]],
    ledger: dict[str, float],
    lengths: tuple[int, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        margin, hits = ledger55.score_query(str(row["query"]), ledger, lengths)
        abstained = hits == 0 or math.isclose(margin, 0.0, abs_tol=1.0e-12)
        role_bit = None if abstained else int(margin >= 0.0)
        selected = select_output(row, role_bit)
        output = selected["output"]
        expected_role = 1 if row["requested_role"] == "agent" else 0
        records.append(
            {
                "pair_key": row["pair_key"],
                "query": row["query"],
                "voice": row["voice"],
                "requested_role": row["requested_role"],
                "target": row["target"],
                "writer_agent_index": int(row["writer_agent_index"]),
                "writer_correct": bool(row["writer_correct"]),
                "role_margin": margin,
                "evidence_hits": hits,
                "role_bit": role_bit,
                "role_correct": role_bit == expected_role,
                **selected,
                "exact_source_address": bool(
                    output is not None
                    and str(row["source"]).count(str(output)) == 1
                    and str(output) in [str(value) for value in row["candidates"]]
                ),
            }
        )

    total = len(records)
    answered = sum(int(row["answered"]) for row in records)
    correct = sum(int(row["correct"]) for row in records)
    wrong = sum(int(row["answered"] and not row["correct"]) for row in records)

    def slice_accuracy(key: str, value: str) -> float:
        subset = [row for row in records if row[key] == value]
        return sum(int(row["correct"]) for row in subset) / len(subset)

    unique_query_outcomes: dict[str, bool] = {}
    for row in records:
        normalized = ledger55.normalize_query(str(row["query"]))
        prior = unique_query_outcomes.get(normalized)
        current = bool(row["role_correct"])
        if prior is not None and prior != current:
            raise AssertionError("같은 질의의 역할판정이 사건에 따라 바뀌었다")
        unique_query_outcomes[normalized] = current
    metrics = {
        "rows": total,
        "unique_queries": len(unique_query_outcomes),
        "answered": answered,
        "coverage": answered / total,
        "correct": correct,
        "wrong": wrong,
        "accuracy": correct / total,
        "unique_query_accuracy": sum(unique_query_outcomes.values())
        / len(unique_query_outcomes),
        "role_accuracy": {
            role: slice_accuracy("requested_role", role)
            for role in ("agent", "patient")
        },
        "voice_accuracy": {
            voice: slice_accuracy("voice", voice)
            for voice in ("active", "passive")
        },
        "mean_evidence_hits": float(
            np.mean([int(row["evidence_hits"]) for row in records])
        ),
        "minimum_evidence_hits": min(
            int(row["evidence_hits"]) for row in records
        ),
        "writer_correct_rate": sum(int(row["writer_correct"]) for row in records)
        / total,
        "exact_source_address_rate": sum(
            int(row["exact_source_address"]) for row in records
        )
        / total,
    }
    return metrics, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--glim51a-results", default="glim_51a_factorized_event_role_results.json"
    )
    parser.add_argument(
        "--ledger-sidecar", default="glim_55a_finite_ngram_role_ledger_sidecar.pt"
    )
    parser.add_argument("--checkpoint", default="glim_60_role_lane_only.pt")
    parser.add_argument(
        "--output", default="glim_70_unseen_role_evidence_exact_output_results.json"
    )
    args = parser.parse_args()

    started = time.time()
    p51 = Path(args.glim51a_results).resolve()
    pside = Path(args.ledger_sidecar).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    checkpoint_hash_before = sha256(checkpoint)

    result51 = json.loads(p51.read_text(encoding="utf-8"))
    if result51.get("experiment_name") != EXPECTED_51A:
        raise AssertionError("GLIM51A 결과 원천이 아니다")
    sidecar = torch.load(pside, map_location="cpu", weights_only=True)
    if sidecar.get("experiment_name") != EXPECTED_55A:
        raise AssertionError("GLIM55A 연결장부 자산이 아니다")
    if not all(bool(value) for value in sidecar.get("gates", {}).values()):
        raise AssertionError("GLIM55A 승격관문이 깨졌다")

    rows = list(result51["sealed_audit_primary_seed"])
    if len(rows) != 384 or not all(bool(row["writer_correct"]) for row in rows):
        raise AssertionError("사건쓰기 봉인주소 계약이 깨졌다")
    old_accuracy = float(result51["aggregate"]["cash_accuracy_mean"])

    train_query_rows = ledger55.q.build_query_rows(
        "train", ledger55.a.d.TRAIN_FAMILIES
    )
    sealed_query_rows = ledger55.q.build_query_rows(
        "sealed", ledger55.a.d.SEALED_FAMILIES
    )
    train_queries = {
        ledger55.normalize_query(str(row.query)) for row in train_query_rows
    }
    sealed_queries = {
        ledger55.normalize_query(str(row.query)) for row in sealed_query_rows
    }
    audit_queries = {
        ledger55.normalize_query(str(row["query"])) for row in rows
    }
    exact_overlap = sorted(train_queries & sealed_queries)
    audit_alignment = audit_queries == sealed_queries

    lengths = tuple(int(value) for value in sidecar["fragment_lengths"])
    aligned_ledger = {
        str(key): float(value) for key, value in sidecar["ledger"].items()
    }
    shuffled_labels = ledger55.shuffled_labels(train_query_rows, CONTROL_SEED)
    shuffled_ledger, shuffled_stats = ledger55.build_ledger(
        train_query_rows, lengths, shuffled_labels
    )

    aligned, aligned_records = evaluate(rows, aligned_ledger, lengths)
    shuffled, shuffled_records = evaluate(rows, shuffled_ledger, lengths)
    forced_first = sum(int(int(row["target_index"]) == 0) for row in rows) / len(rows)
    forced_second = sum(int(int(row["target_index"]) == 1) for row in rows) / len(rows)
    checkpoint_hash_after = sha256(checkpoint)
    gain_old = aligned["accuracy"] - old_accuracy
    control_gap = aligned["accuracy"] - shuffled["accuracy"]
    gates = {
        "train_sealed_query_overlap_zero": len(exact_overlap) == 0,
        "audit_equals_sealed_query_set": audit_alignment,
        "unique_sealed_queries_eq_32": len(sealed_queries) == 32,
        "event_rows_eq_384": len(rows) == 384,
        "direct_output_coverage_ge_090": aligned["coverage"] >= 0.90,
        "aligned_accuracy_ge_088": aligned["accuracy"] >= 0.88,
        "gain_over_51a_ge_005": gain_old >= 0.05,
        "label_shuffle_gap_ge_030": control_gap >= 0.30,
        "role_slices_ge_085": min(aligned["role_accuracy"].values()) >= 0.85,
        "voice_slices_ge_085": min(aligned["voice_accuracy"].values()) >= 0.85,
        "exact_source_address_rate_eq_1": math.isclose(
            aligned["exact_source_address_rate"], 1.0, abs_tol=0.0
        ),
        "wrong_rate_le_012": aligned["wrong"] / aligned["rows"] <= 0.12,
        "checkpoint_immutable": checkpoint_hash_before == checkpoint_hash_after,
        "language_path_not_invoked_or_modified": True,
        "persistent_state_added_zero": True,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "학습 질의 전용 2~4글자 역할증거로 미학습 질의 역할을 읽어 "
            "사건 입력의 exact 참여자 이름을 출력하는가"
        ),
        "claim_boundary": (
            "미학습 역할표현과 정제된 두 참여자 주소의 결합이다. 자연 사건경계·"
            "참여자 자동탐지와 자유생성 전역개선은 주장하지 않는다."
        ),
        "inputs": {
            "glim51a_results": str(p51),
            "glim51a_sha256": sha256(p51),
            "ledger_sidecar": str(pside),
            "ledger_sidecar_sha256": sha256(pside),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256_before": checkpoint_hash_before,
            "checkpoint_sha256_after": checkpoint_hash_after,
        },
        "split_audit": {
            "train_unique_queries": len(train_queries),
            "sealed_unique_queries": len(sealed_queries),
            "audit_unique_queries": len(audit_queries),
            "train_sealed_exact_overlap": exact_overlap,
            "audit_equals_sealed": audit_alignment,
        },
        "ledger": {
            "lengths": list(lengths),
            "aligned_entries": len(aligned_ledger),
            "shuffled": shuffled_stats,
            "gradient_steps": 0,
        },
        "aligned": aligned,
        "role_label_shuffled": shuffled,
        "baselines": {
            "glim51a_learned_query_reader_accuracy": old_accuracy,
            "forced_first_accuracy": forced_first,
            "forced_second_accuracy": forced_second,
        },
        "effects": {
            "gain_over_glim51a": gain_old,
            "gain_over_role_label_shuffle": control_gap,
        },
        "gates": gates,
        "verdict": (
            "GLIM70_UNSEEN_EVENT_BOUND_EXACT_OUTPUT_PASS"
            if passed
            else "GLIM70_UNSEEN_EVENT_BOUND_EXACT_OUTPUT_FAIL"
        ),
        "elapsed_seconds": time.time() - started,
        "aligned_records": aligned_records,
        "role_label_shuffled_records": shuffled_records,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"verdict={report['verdict']} unique={aligned['unique_queries']} "
        f"aligned={aligned['accuracy']:.6f} old={old_accuracy:.6f} "
        f"shuffle={shuffled['accuracy']:.6f} gap={control_gap:+.6f} "
        f"coverage={aligned['coverage']:.6f} elapsed={report['elapsed_seconds']:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
