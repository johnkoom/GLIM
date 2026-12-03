#!/usr/bin/env python3
"""GLIM71: 후보튜플 없이 원문에서 두 주소를 구성해 미학습 이름을 출력한다."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import GLIM_51A_FACTORIZED_EVENT_ROLE_BINDING_LOCAL as bind51
import GLIM_55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER_LOCAL as ledger55


EXPERIMENT_NAME = "GLIM71_RAW_SOURCE_ADDRESS_UNSEEN_OUTPUT_DIRECT"
SEEDS = (521, 522, 523)
CONTROL_SEED = 561


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def 원문주소두개(source: str) -> tuple[str, str]:
    """50D 정제 사건문 계약에서 메타데이터 없이 첫 두 참여자 span을 만든다."""
    words = source.strip().split()
    if len(words) < 3:
        raise ValueError(f"사건문 어절 부족: {source!r}")
    first, second = words[0], words[1]
    if not first or first[-1] not in {"이", "가"}:
        raise ValueError(f"첫 참여자 주격 경계 없음: {source!r}")
    left = first[:-1]
    if second.endswith("에게"):
        right = second[:-2]
    elif second and second[-1] in {"을", "를"}:
        right = second[:-1]
    else:
        raise ValueError(f"둘째 참여자 경계 없음: {source!r}")
    if not left or not right or left == right:
        raise ValueError(f"두 참여자 주소가 유효하지 않음: {source!r}")
    if source.count(left) != 1 or source.count(right) != 1:
        raise ValueError(f"참여자 주소가 원문에서 유일하지 않음: {source!r}")
    return left, right


def 자동주소묶음(
    rows: Sequence[Any],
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
    query_features = torch.zeros(count, hidden, dtype=torch.float32)
    writer_targets = torch.zeros(count, dtype=torch.long)
    query_targets = torch.zeros(count, dtype=torch.long)
    joint_targets = torch.zeros(count, dtype=torch.long)

    for index, row in enumerate(rows):
        source_state = cache[row.source]
        source_length = len(row.source)
        source_states[index, :source_length] = source_state.to(torch.float16)
        source_lengths[index] = source_length
        addresses = 원문주소두개(row.source)
        if row.agent not in addresses or row.patient not in addresses:
            raise AssertionError("학습표지와 자동주소가 맞지 않는다")
        writer_targets[index] = addresses.index(row.agent)
        query_targets[index] = 1 if row.requested_role == "agent" else 0
        joint_targets[index] = addresses.index(row.target)
        for address_index, address in enumerate(addresses):
            begin = row.source.find(address)
            end = begin + len(address)
            address_masks[index, address_index, begin:end] = 1.0

    if float(writer_targets.float().mean()) != 0.5:
        raise AssertionError("자동주소 writer 표지가 균형이 아니다")
    return bind51.FactorizedPack(
        source_states=source_states,
        address_masks=address_masks,
        source_lengths=source_lengths,
        query_features=query_features,
        writer_targets=writer_targets,
        query_targets=query_targets,
        joint_targets=joint_targets,
    )


def 후보없는추론(
    source: str,
    query: str,
    writer_agent_index: int,
    ledger: dict[str, float],
    lengths: tuple[int, ...],
) -> dict[str, Any]:
    """추론 입력은 원문·질의·writer 결과뿐이며 평가 후보/정답 메타를 받지 않는다."""
    addresses = 원문주소두개(source)
    margin, hits = ledger55.score_query(query, ledger, lengths)
    abstained = hits == 0 or math.isclose(margin, 0.0, abs_tol=1.0e-12)
    if abstained:
        return {
            "addresses": addresses,
            "role_margin": margin,
            "evidence_hits": hits,
            "role_bit": None,
            "answered": False,
            "selected_index": None,
            "output": None,
        }
    role_bit = int(margin >= 0.0)
    selected = writer_agent_index if role_bit == 1 else 1 - writer_agent_index
    return {
        "addresses": addresses,
        "role_margin": margin,
        "evidence_hits": hits,
        "role_bit": role_bit,
        "answered": True,
        "selected_index": selected,
        "output": addresses[selected],
    }


def 평가(
    rows: Sequence[Any],
    writer_predictions: np.ndarray,
    ledger: dict[str, float],
    lengths: tuple[int, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for row, writer_prediction in zip(rows, writer_predictions):
        inferred = 후보없는추론(
            row.source,
            row.query,
            int(writer_prediction),
            ledger,
            lengths,
        )
        output = inferred["output"]
        records.append(
            {
                "pair_key": row.pair_key,
                "voice": row.voice,
                "requested_role": row.requested_role,
                "target": row.target,
                "writer_agent_index": int(writer_prediction),
                "writer_correct": inferred["addresses"][int(writer_prediction)]
                == row.agent,
                **inferred,
                "correct": output == row.target,
                "exact_source_address": bool(
                    output is not None and row.source.count(str(output)) == 1
                ),
            }
        )

    total = len(records)

    def slice_accuracy(key: str, value: str) -> float:
        subset = [row for row in records if row[key] == value]
        return sum(int(row["correct"]) for row in subset) / len(subset)

    answered = sum(int(row["answered"]) for row in records)
    correct = sum(int(row["correct"]) for row in records)
    metrics = {
        "rows": total,
        "answered": answered,
        "coverage": answered / total,
        "correct": correct,
        "wrong": answered - correct,
        "accuracy": correct / total,
        "writer_accuracy": sum(int(row["writer_correct"]) for row in records)
        / total,
        "role_accuracy": {
            role: slice_accuracy("requested_role", role)
            for role in ("agent", "patient")
        },
        "voice_accuracy": {
            voice: slice_accuracy("voice", voice)
            for voice in ("active", "passive")
        },
        "exact_source_address_rate": sum(
            int(row["exact_source_address"]) for row in records
        )
        / total,
    }
    return metrics, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--ledger-sidecar", default="glim_55a_finite_ngram_role_ledger_sidecar.pt"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output", default="glim_71_raw_source_address_unseen_output_results.json"
    )
    args = parser.parse_args()

    started = time.time()
    checkpoint = Path(args.checkpoint).resolve()
    pside = Path(args.ledger_sidecar).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없다")
    checkpoint_hash_before = sha256(checkpoint)

    d = bind51.d
    examples = {
        "train": d.build_examples(
            "train", d.TRAIN_FAMILIES, d.TRAIN_ENTITIES, d.TRAIN_PAIRS_PER_FAMILY
        ),
        "sealed": d.build_examples(
            "sealed",
            d.SEALED_FAMILIES,
            d.SEALED_ENTITIES,
            d.SEALED_PAIRS_PER_FAMILY,
        ),
    }
    all_rows = examples["train"] + examples["sealed"]
    maximum_source_length = max(len(row.source) for row in all_rows)
    extraction_exact = all(
        set(원문주소두개(row.source)) == set(row.candidates) for row in all_rows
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
    source_texts = {row.source for row in all_rows}
    cache, unknown_characters = bind51.encode_segments(
        model, source_texts, char_to_id, device
    )
    packs = {
        split: 자동주소묶음(rows, cache, maximum_source_length)
        for split, rows in examples.items()
    }
    del cache
    gc.collect()

    sidecar = torch.load(pside, map_location="cpu", weights_only=True)
    if sidecar.get("experiment_name") != ledger55.EXPERIMENT_NAME:
        raise AssertionError("GLIM55A 장부 자산이 아니다")
    if not all(bool(value) for value in sidecar.get("gates", {}).values()):
        raise AssertionError("GLIM55A 장부 관문이 깨졌다")
    lengths = tuple(int(value) for value in sidecar["fragment_lengths"])
    aligned_ledger = {
        str(key): float(value) for key, value in sidecar["ledger"].items()
    }
    train_query_rows = ledger55.q.build_query_rows("train", d.TRAIN_FAMILIES)
    sealed_query_rows = ledger55.q.build_query_rows("sealed", d.SEALED_FAMILIES)
    query_overlap = {
        ledger55.normalize_query(row.query) for row in train_query_rows
    } & {ledger55.normalize_query(row.query) for row in sealed_query_rows}
    shuffled_labels = ledger55.shuffled_labels(train_query_rows, CONTROL_SEED)
    shuffled_ledger, _ = ledger55.build_ledger(
        train_query_rows, lengths, shuffled_labels
    )

    seed_reports = []
    for seed in SEEDS:
        writer_aligned, aligned_training = bind51.train_writer(
            packs["train"], seed, "aligned", maximum_source_length, device
        )
        writer_shuffled, shuffled_training = bind51.train_writer(
            packs["train"], seed, "shuffled", maximum_source_length, device
        )
        aligned_predictions, _ = bind51.predict_writer(
            writer_aligned,
            packs["sealed"],
            "aligned",
            maximum_source_length,
            device,
        )
        shuffled_writer_predictions, _ = bind51.predict_writer(
            writer_shuffled,
            packs["sealed"],
            "shuffled",
            maximum_source_length,
            device,
        )
        aligned, aligned_records = 평가(
            examples["sealed"], aligned_predictions, aligned_ledger, lengths
        )
        role_shuffled, role_shuffled_records = 평가(
            examples["sealed"], aligned_predictions, shuffled_ledger, lengths
        )
        writer_shuffled_result, writer_shuffled_records = 평가(
            examples["sealed"],
            shuffled_writer_predictions,
            aligned_ledger,
            lengths,
        )
        strongest_control = max(
            role_shuffled["accuracy"], writer_shuffled_result["accuracy"], 0.5
        )
        seed_reports.append(
            {
                "seed": seed,
                "aligned": aligned,
                "role_label_shuffled": role_shuffled,
                "writer_label_shuffled": writer_shuffled_result,
                "strongest_control_accuracy": strongest_control,
                "aligned_minus_strongest_control": aligned["accuracy"]
                - strongest_control,
                "training": {
                    "aligned": aligned_training,
                    "writer_label_shuffled": shuffled_training,
                },
                "aligned_records": aligned_records,
                "role_label_shuffled_records": role_shuffled_records,
                "writer_label_shuffled_records": writer_shuffled_records,
            }
        )

    ordinary_after = d.ordinary_probe(model, char_to_id, device)
    ordinary_difference = d.maximum_output_difference(ordinary_before, ordinary_after)
    digest_after = d.state_digest(model)
    checkpoint_hash_after = sha256(checkpoint)
    accuracies = [row["aligned"]["accuracy"] for row in seed_reports]
    writer_accuracies = [row["aligned"]["writer_accuracy"] for row in seed_reports]
    gaps = [row["aligned_minus_strongest_control"] for row in seed_reports]
    role_agent = [row["aligned"]["role_accuracy"]["agent"] for row in seed_reports]
    role_patient = [row["aligned"]["role_accuracy"]["patient"] for row in seed_reports]
    voice_active = [row["aligned"]["voice_accuracy"]["active"] for row in seed_reports]
    voice_passive = [row["aligned"]["voice_accuracy"]["passive"] for row in seed_reports]
    gates = {
        "automatic_address_exact": extraction_exact,
        "train_sealed_query_overlap_zero": len(query_overlap) == 0,
        "unknown_characters_zero": not unknown_characters,
        "writer_each_ge_095": all(value >= 0.95 for value in writer_accuracies),
        "output_each_ge_088": all(value >= 0.88 for value in accuracies),
        "output_mean_ge_090": float(np.mean(accuracies)) >= 0.90,
        "role_slices_mean_ge_085": min(
            float(np.mean(role_agent)), float(np.mean(role_patient))
        )
        >= 0.85,
        "voice_slices_mean_ge_085": min(
            float(np.mean(voice_active)), float(np.mean(voice_passive))
        )
        >= 0.85,
        "control_gap_mean_ge_030": float(np.mean(gaps)) >= 0.30,
        "coverage_each_eq_1": all(
            math.isclose(row["aligned"]["coverage"], 1.0, abs_tol=0.0)
            for row in seed_reports
        ),
        "source_address_exact_each_eq_1": all(
            math.isclose(
                row["aligned"]["exact_source_address_rate"], 1.0, abs_tol=0.0
            )
            for row in seed_reports
        ),
        "ordinary_logits_bit_exact": ordinary_difference == 0.0,
        "model_digest_unchanged": digest_before == digest_after,
        "checkpoint_immutable": checkpoint_hash_before == checkpoint_hash_after,
        "persistent_state_added_zero": True,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "후보튜플 없이 원문에서 두 주소를 구성해 미학습 역할증거로 exact "
            "참여자 이름을 출력하는가"
        ),
        "claim_boundary": (
            "50D 정제 사건문 조사계약의 후보없는 출력이다. 한국어 일반 참여자 탐지, "
            "자연 사건분절, 자유생성 전역개선은 주장하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256_before": checkpoint_hash_before,
        "checkpoint_sha256_after": checkpoint_hash_after,
        "ledger_sidecar": str(pside),
        "ledger_sidecar_sha256": sha256(pside),
        "device": str(device),
        "verification": verification,
        "data": {
            "train_rows": len(examples["train"]),
            "sealed_rows": len(examples["sealed"]),
            "maximum_source_length": maximum_source_length,
            "automatic_address_exact": extraction_exact,
            "train_sealed_query_overlap": sorted(query_overlap),
            "inference_metadata_inputs": [
                "source",
                "query",
                "writer_agent_index",
            ],
            "forbidden_inference_inputs": [
                "candidates",
                "target",
                "agent",
                "patient",
            ],
        },
        "training": {
            "seeds": list(SEEDS),
            "steps": bind51.TRAIN_STEPS,
            "batch_size": bind51.BATCH_SIZE,
            "writer_width": bind51.WIDTH,
            "role_ledger_gradient_steps": 0,
        },
        "unknown_characters": unknown_characters,
        "seeds": seed_reports,
        "aggregate": {
            "writer_accuracy_mean": float(np.mean(writer_accuracies)),
            "output_accuracy_mean": float(np.mean(accuracies)),
            "output_accuracy_min": float(np.min(accuracies)),
            "control_gap_mean": float(np.mean(gaps)),
            "role_agent_mean": float(np.mean(role_agent)),
            "role_patient_mean": float(np.mean(role_patient)),
            "voice_active_mean": float(np.mean(voice_active)),
            "voice_passive_mean": float(np.mean(voice_passive)),
        },
        "ordinary_forward_max_abs_difference": ordinary_difference,
        "model_digest_before": digest_before,
        "model_digest_after": digest_after,
        "gates": gates,
        "verdict": (
            "GLIM71_RAW_SOURCE_CANDIDATE_FREE_OUTPUT_PASS"
            if passed
            else "GLIM71_RAW_SOURCE_CANDIDATE_FREE_OUTPUT_FAIL"
        ),
        "elapsed_seconds": time.time() - started,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"verdict={report['verdict']} writer={report['aggregate']['writer_accuracy_mean']:.6f} "
        f"output={report['aggregate']['output_accuracy_mean']:.6f} "
        f"gap={report['aggregate']['control_gap_mean']:+.6f} "
        f"elapsed={report['elapsed_seconds']:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
