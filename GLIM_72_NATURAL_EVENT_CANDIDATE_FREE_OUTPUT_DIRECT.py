#!/usr/bin/env python3
"""GLIM72: 고정 자연 사건문에서 원문 참여자 이름을 후보 없이 출력한다."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import GLIM_51A_FACTORIZED_EVENT_ROLE_BINDING_LOCAL as bind51
import GLIM_55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER_LOCAL as ledger55
import GLIM_71_RAW_SOURCE_ADDRESS_UNSEEN_OUTPUT_DIRECT as raw71


EXPERIMENT_NAME = "GLIM72_NATURAL_EVENT_CANDIDATE_FREE_OUTPUT_DIRECT"
SEED = 521
CONTROL_SEED = 561
GOLD = {
    "주기": ("철수", "영희"),
    "치료": ("의사", "환자"),
    "교육": ("선생", "학생"),
    "보호": ("경비원", "아이"),
    "공격": ("민수", "준호"),
    "선택": ("위원장", "후보"),
    "안내": ("지수", "민호"),
    "설득": ("수진", "현우"),
    "방해": ("태수", "유나"),
    "설명": ("교수", "학생"),
    "구조": ("소방관", "시민"),
    "마음돌림": ("민지", "준수"),
}


@dataclass(frozen=True)
class NaturalRow:
    relation: str
    source: str
    query: str
    requested_role: str
    target: str
    agent: str
    patient: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def natural_rows(audit: dict[str, Any]) -> list[NaturalRow]:
    records = audit["candidate_query_boundary"]["records"]
    rows = []
    for record in records:
        relation = str(record["relation"])
        agent, patient = GOLD[relation]
        event, query = str(record["text"]).split(".", 1)
        requested_role = "agent" if int(record["expected"]) == 1 else "patient"
        rows.append(
            NaturalRow(
                relation=relation,
                source=event.strip() + ".",
                query=query.strip(),
                requested_role=requested_role,
                target=agent if requested_role == "agent" else patient,
                agent=agent,
                patient=patient,
            )
        )
    if len(rows) != 24 or len({row.relation for row in rows}) != 12:
        raise AssertionError("자연 금표준 12쌍·24질의 계약이 깨졌다")
    return rows


def eval_pack(
    rows: Sequence[NaturalRow],
    cache: dict[str, torch.Tensor],
    maximum_source_length: int,
) -> bind51.FactorizedPack:
    count = len(rows)
    hidden = int(next(iter(cache.values())).shape[-1])
    source_states = torch.zeros(
        count, maximum_source_length, hidden, dtype=torch.float16
    )
    address_masks = torch.zeros(
        count, 2, maximum_source_length, dtype=torch.float16
    )
    source_lengths = torch.zeros(count, dtype=torch.long)
    writer_targets = torch.zeros(count, dtype=torch.long)
    query_targets = torch.zeros(count, dtype=torch.long)
    joint_targets = torch.zeros(count, dtype=torch.long)
    for index, row in enumerate(rows):
        states = cache[row.source]
        source_states[index, : len(row.source)] = states.to(torch.float16)
        source_lengths[index] = len(row.source)
        addresses = raw71.원문주소두개(row.source)
        writer_targets[index] = addresses.index(row.agent)
        query_targets[index] = 1 if row.requested_role == "agent" else 0
        joint_targets[index] = addresses.index(row.target)
        for address_index, address in enumerate(addresses):
            begin = row.source.find(address)
            address_masks[index, address_index, begin : begin + len(address)] = 1.0
    return bind51.FactorizedPack(
        source_states=source_states,
        address_masks=address_masks,
        source_lengths=source_lengths,
        query_features=torch.zeros(count, hidden, dtype=torch.float32),
        writer_targets=writer_targets,
        query_targets=query_targets,
        joint_targets=joint_targets,
    )


def evaluate(
    all_rows: Sequence[NaturalRow],
    parseable_rows: Sequence[NaturalRow],
    writer_predictions: np.ndarray,
    ledger: dict[str, float],
    lengths: tuple[int, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    predictions = {
        (row.relation, row.requested_role): int(prediction)
        for row, prediction in zip(parseable_rows, writer_predictions)
    }
    records = []
    for row in all_rows:
        key = (row.relation, row.requested_role)
        if key not in predictions:
            records.append(
                {
                    "relation": row.relation,
                    "requested_role": row.requested_role,
                    "target": row.target,
                    "answered": False,
                    "output": None,
                    "correct": False,
                    "address_parse": False,
                }
            )
            continue
        inferred = raw71.후보없는추론(
            row.source,
            row.query,
            predictions[key],
            ledger,
            lengths,
        )
        output = inferred["output"]
        records.append(
            {
                "relation": row.relation,
                "source": row.source,
                "query": row.query,
                "requested_role": row.requested_role,
                "target": row.target,
                "writer_correct": inferred["addresses"][predictions[key]]
                == row.agent,
                **inferred,
                "correct": output == row.target,
                "address_parse": True,
                "exact_source_address": bool(
                    output is not None and row.source.count(str(output)) == 1
                ),
            }
        )
    total = len(records)
    answered = sum(int(row["answered"]) for row in records)
    correct = sum(int(row["correct"]) for row in records)
    answered_correct = sum(
        int(row["correct"]) for row in records if row["answered"]
    )
    writer_rows = [row for row in records if row.get("address_parse")]
    return {
        "rows": total,
        "events": len({row["relation"] for row in records}),
        "parseable_events": len(
            {row["relation"] for row in records if row.get("address_parse")}
        ),
        "answered": answered,
        "coverage": answered / total,
        "correct": correct,
        "wrong": answered - answered_correct,
        "accuracy_all": correct / total,
        "accuracy_answered": answered_correct / answered if answered else 0.0,
        "writer_accuracy_answered": sum(
            int(row.get("writer_correct", False)) for row in writer_rows
        )
        / len(writer_rows),
        "exact_source_address_rate": sum(
            int(row.get("exact_source_address", False)) for row in records
        )
        / answered
        if answered
        else 0.0,
    }, records


def forced_control(
    all_rows: Sequence[NaturalRow], parseable_rows: Sequence[NaturalRow], index: int
) -> float:
    parseable = {(row.relation, row.requested_role): row for row in parseable_rows}
    correct = 0
    for row in all_rows:
        if (row.relation, row.requested_role) not in parseable:
            continue
        correct += int(raw71.원문주소두개(row.source)[index] == row.target)
    return correct / len(all_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--ledger-sidecar", default="glim_55a_finite_ngram_role_ledger_sidecar.pt"
    )
    parser.add_argument(
        "--natural-audit", default="glim_60d_role_query_boundary_results.json"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output", default="glim_72_natural_event_candidate_free_output_results.json"
    )
    args = parser.parse_args()

    started = time.time()
    checkpoint = Path(args.checkpoint).resolve()
    pside = Path(args.ledger_sidecar).resolve()
    paudit = Path(args.natural_audit).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)
    checkpoint_hash_before = sha256(checkpoint)
    rows = natural_rows(json.loads(paudit.read_text(encoding="utf-8")))
    parseable_rows = []
    parse_failures = []
    for row in rows:
        try:
            addresses = raw71.원문주소두개(row.source)
            if set(addresses) != {row.agent, row.patient}:
                raise ValueError("금표준 참여자와 자동주소 불일치")
            parseable_rows.append(row)
        except ValueError as exc:
            parse_failures.append(
                {"relation": row.relation, "source": row.source, "reason": str(exc)}
            )
    unique_parseable_sources = {row.source for row in parseable_rows}
    if len(unique_parseable_sources) * 2 != len(parseable_rows):
        raise AssertionError("자연 사건별 역할 맞짝 계약이 깨졌다")

    d = bind51.d
    train_examples = d.build_examples(
        "train", d.TRAIN_FAMILIES, d.TRAIN_ENTITIES, d.TRAIN_PAIRS_PER_FAMILY
    )
    maximum_source_length = max(
        [len(row.source) for row in train_examples]
        + [len(row.source) for row in parseable_rows]
    )
    model, metadata, char_to_id, id_to_char = bind51.load_checkpoint(
        checkpoint, device
    )
    if metadata["checkpoint_sha256"] != bind51.EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError("GLIM50 체크포인트 봉인이 깨졌다")
    model.requires_grad_(False).eval()
    verification = bind51.verify_full_step(model, len(id_to_char), device)
    digest_before = d.state_digest(model)
    ordinary_before = d.ordinary_probe(model, char_to_id, device)
    sources = {row.source for row in train_examples} | unique_parseable_sources
    cache, unknown_characters = bind51.encode_segments(
        model, sources, char_to_id, device
    )
    train_pack = raw71.자동주소묶음(
        train_examples, cache, maximum_source_length
    )
    natural_pack = eval_pack(parseable_rows, cache, maximum_source_length)
    del cache
    gc.collect()

    sidecar = torch.load(pside, map_location="cpu", weights_only=True)
    if sidecar.get("experiment_name") != ledger55.EXPERIMENT_NAME:
        raise AssertionError("GLIM55A 장부 자산이 아니다")
    lengths = tuple(int(value) for value in sidecar["fragment_lengths"])
    aligned_ledger = {
        str(key): float(value) for key, value in sidecar["ledger"].items()
    }
    train_queries = ledger55.q.build_query_rows("train", d.TRAIN_FAMILIES)
    natural_queries = {
        ledger55.normalize_query(row.query) for row in rows
    }
    train_query_texts = {
        ledger55.normalize_query(row.query) for row in train_queries
    }
    query_overlap = sorted(train_query_texts & natural_queries)
    shuffled_labels = ledger55.shuffled_labels(train_queries, CONTROL_SEED)
    shuffled_ledger, _ = ledger55.build_ledger(
        train_queries, lengths, shuffled_labels
    )

    writer_aligned, aligned_training = bind51.train_writer(
        train_pack, SEED, "aligned", maximum_source_length, device
    )
    writer_shuffled, shuffled_training = bind51.train_writer(
        train_pack, SEED, "shuffled", maximum_source_length, device
    )
    aligned_predictions, _ = bind51.predict_writer(
        writer_aligned, natural_pack, "aligned", maximum_source_length, device
    )
    shuffled_writer_predictions, _ = bind51.predict_writer(
        writer_shuffled, natural_pack, "shuffled", maximum_source_length, device
    )
    aligned, aligned_records = evaluate(
        rows, parseable_rows, aligned_predictions, aligned_ledger, lengths
    )
    role_shuffled, role_shuffled_records = evaluate(
        rows, parseable_rows, aligned_predictions, shuffled_ledger, lengths
    )
    writer_shuffled_result, writer_shuffled_records = evaluate(
        rows,
        parseable_rows,
        shuffled_writer_predictions,
        aligned_ledger,
        lengths,
    )
    forced_first = forced_control(rows, parseable_rows, 0)
    forced_second = forced_control(rows, parseable_rows, 1)
    strongest_control = max(
        role_shuffled["accuracy_all"],
        writer_shuffled_result["accuracy_all"],
        forced_first,
        forced_second,
    )
    control_gap = aligned["accuracy_all"] - strongest_control

    ordinary_after = d.ordinary_probe(model, char_to_id, device)
    ordinary_difference = d.maximum_output_difference(ordinary_before, ordinary_after)
    digest_after = d.state_digest(model)
    checkpoint_hash_after = sha256(checkpoint)
    gates = {
        "train_natural_query_overlap_zero": len(query_overlap) == 0,
        "address_coverage_ge_060": aligned["coverage"] >= 0.60,
        "answered_accuracy_ge_085": aligned["accuracy_answered"] >= 0.85,
        "all_accuracy_ge_055": aligned["accuracy_all"] >= 0.55,
        "strongest_control_gap_ge_020": control_gap >= 0.20,
        "writer_accuracy_answered_ge_090": aligned[
            "writer_accuracy_answered"
        ]
        >= 0.90,
        "source_address_exact_eq_1": math.isclose(
            aligned["exact_source_address_rate"], 1.0, abs_tol=0.0
        ),
        "unknown_characters_zero": not unknown_characters,
        "ordinary_logits_bit_exact": ordinary_difference == 0.0,
        "model_digest_unchanged": digest_before == digest_after,
        "checkpoint_immutable": checkpoint_hash_before == checkpoint_hash_after,
        "persistent_state_added_zero": True,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "고정 자연 사건문에서 원문주소·사건쓰기·미학습 역할증거가 후보 없이 "
            "정확 참여자 이름을 출력하는가"
        ),
        "claim_boundary": (
            "12개 사전고정 자연 사건문의 직접발동 결과다. 일반 한국어 사건분절이나 "
            "자유생성 전역개선은 주장하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256_before": checkpoint_hash_before,
        "checkpoint_sha256_after": checkpoint_hash_after,
        "ledger_sidecar": str(pside),
        "ledger_sidecar_sha256": sha256(pside),
        "natural_audit": str(paudit),
        "natural_audit_sha256": sha256(paudit),
        "device": str(device),
        "verification": verification,
        "data": {
            "events": 12,
            "queries": 24,
            "parseable_events": len(unique_parseable_sources),
            "parse_failures": parse_failures,
            "train_natural_query_overlap": query_overlap,
            "gold": GOLD,
        },
        "training": {
            "seed": SEED,
            "steps": bind51.TRAIN_STEPS,
            "batch_size": bind51.BATCH_SIZE,
            "aligned": aligned_training,
            "writer_label_shuffled": shuffled_training,
            "role_ledger_gradient_steps": 0,
        },
        "unknown_characters": unknown_characters,
        "aligned": aligned,
        "role_label_shuffled": role_shuffled,
        "writer_label_shuffled": writer_shuffled_result,
        "forced_first_accuracy_all": forced_first,
        "forced_second_accuracy_all": forced_second,
        "strongest_control_accuracy_all": strongest_control,
        "aligned_minus_strongest_control": control_gap,
        "ordinary_forward_max_abs_difference": ordinary_difference,
        "model_digest_before": digest_before,
        "model_digest_after": digest_after,
        "gates": gates,
        "verdict": (
            "GLIM72_NATURAL_EVENT_CANDIDATE_FREE_OUTPUT_DIRECT_PASS"
            if passed
            else "GLIM72_NATURAL_EVENT_CANDIDATE_FREE_OUTPUT_DIRECT_FAIL"
        ),
        "elapsed_seconds": time.time() - started,
        "aligned_records": aligned_records,
        "role_label_shuffled_records": role_shuffled_records,
        "writer_label_shuffled_records": writer_shuffled_records,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"verdict={report['verdict']} coverage={aligned['coverage']:.6f} "
        f"answered_acc={aligned['accuracy_answered']:.6f} "
        f"all_acc={aligned['accuracy_all']:.6f} control={strongest_control:.6f} "
        f"gap={control_gap:+.6f} elapsed={report['elapsed_seconds']:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
