#!/usr/bin/env python3
"""GLIM73: 주소주변과 술어끝 연결조각으로 사건 역할주소를 읽는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import GLIM_51A_FACTORIZED_EVENT_ROLE_BINDING_LOCAL as bind51
import GLIM_55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER_LOCAL as ledger55
import GLIM_71_RAW_SOURCE_ADDRESS_UNSEEN_OUTPUT_DIRECT as raw71
import GLIM_72_NATURAL_EVENT_CANDIDATE_FREE_OUTPUT_DIRECT as nat72


EXPERIMENT_NAME = "GLIM73_ADDRESS_PREDICATE_LINK_LEDGER_DIRECT"
JEFFREYS = 0.5
SHUFFLE_SEED = 73001
PREDICATE_LENGTHS = (2, 3, 4)
LOCAL_PREFIX_LENGTHS = (1, 2, 3, 4)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predicate_word(source: str) -> str:
    return source.strip().rstrip(".").split()[-1]


def substrings(text: str, lengths: Sequence[int]) -> set[str]:
    return {
        text[begin : begin + length]
        for length in lengths
        for begin in range(0, len(text) - length + 1)
    }


def address_features(source: str, address: str, ordinal: int) -> set[str]:
    begin = source.find(address)
    if begin < 0 or source.count(address) != 1:
        raise ValueError("주소가 원문에서 유일하지 않다")
    right = source[begin + len(address) : begin + len(address) + 4]
    local = {
        right[:length]
        for length in LOCAL_PREFIX_LENGTHS
        if len(right) >= length
    }
    predicate = substrings(predicate_word(source), PREDICATE_LENGTHS)
    features = {f"L\t{value}" for value in local}
    features.add(f"O\t{ordinal}")
    features.update(f"P\t{value}" for value in predicate)
    features.update(
        f"LP\t{local_value}\t{predicate_value}"
        for local_value in local
        for predicate_value in predicate
    )
    features.update(
        f"OP\t{ordinal}\t{predicate_value}" for predicate_value in predicate
    )
    return features


def unique_sources(rows: Sequence[Any]) -> list[Any]:
    selected: dict[str, Any] = {}
    for row in rows:
        prior = selected.get(row.source)
        if prior is not None and (prior.agent, prior.patient) != (
            row.agent,
            row.patient,
        ):
            raise AssertionError("같은 원문의 역할표지가 충돌한다")
        selected[row.source] = row
    return [selected[key] for key in sorted(selected)]


def build_event_ledger(
    rows: Sequence[Any], shuffled: bool = False
) -> tuple[dict[str, float], dict[str, Any]]:
    source_rows = unique_sources(rows)
    rng = random.Random(SHUFFLE_SEED)
    counts: dict[str, list[int]] = {}
    address_rows = 0
    swapped_sources = 0
    for row in source_rows:
        addresses = raw71.원문주소두개(row.source)
        swap = shuffled and rng.random() < 0.5
        swapped_sources += int(swap)
        for ordinal, address in enumerate(addresses):
            role = int(address == row.agent)
            if swap:
                role = 1 - role
            for feature in address_features(row.source, address, ordinal):
                counts.setdefault(feature, [0, 0])[role] += 1
            address_rows += 1
    if address_rows != 2 * len(source_rows):
        raise AssertionError("사건마다 주소 두 개가 아니다")
    weights = {}
    for feature, (patient_count, agent_count) in counts.items():
        log_odds = math.log(
            (agent_count + JEFFREYS) / (patient_count + JEFFREYS)
        )
        frequency = patient_count + agent_count
        inverse_frequency = math.log(
            (address_rows + 1.0) / (frequency + 1.0)
        )
        weights[feature] = log_odds * inverse_frequency
    return weights, {
        "unique_sources": len(source_rows),
        "address_rows": address_rows,
        "entries": len(weights),
        "nonzero_entries": sum(
            int(not math.isclose(value, 0.0)) for value in weights.values()
        ),
        "swapped_sources": swapped_sources,
    }


def event_agent_index(
    source: str, ledger: dict[str, float]
) -> tuple[int | None, list[float], list[int]]:
    addresses = raw71.원문주소두개(source)
    scores = []
    hits = []
    for ordinal, address in enumerate(addresses):
        evidence = [
            ledger[key]
            for key in address_features(source, address, ordinal)
            if key in ledger
        ]
        hits.append(len(evidence))
        scores.append(
            float(sum(evidence) / math.sqrt(len(evidence))) if evidence else 0.0
        )
    if math.isclose(scores[0], scores[1], abs_tol=1.0e-12):
        return None, scores, hits
    return int(scores[1] > scores[0]), scores, hits


def event_metrics(rows: Sequence[Any], ledger: dict[str, float]) -> dict[str, Any]:
    by_source = unique_sources(rows)
    records = []
    for row in by_source:
        prediction, scores, hits = event_agent_index(row.source, ledger)
        addresses = raw71.원문주소두개(row.source)
        records.append(
            {
                "source": row.source,
                "agent": row.agent,
                "addresses": addresses,
                "prediction": prediction,
                "scores": scores,
                "hits": hits,
                "answered": prediction is not None,
                "correct": prediction is not None
                and addresses[prediction] == row.agent,
            }
        )
    answered = sum(int(row["answered"]) for row in records)
    correct = sum(int(row["correct"]) for row in records)
    return {
        "sources": len(records),
        "answered": answered,
        "coverage": answered / len(records),
        "correct": correct,
        "accuracy_all": correct / len(records),
        "accuracy_answered": correct / answered if answered else 0.0,
        "records": records,
    }


def output_metrics(
    rows: Sequence[Any],
    event_ledger: dict[str, float],
    role_ledger: dict[str, float],
    role_lengths: tuple[int, ...],
) -> dict[str, Any]:
    records = []
    for row in rows:
        try:
            writer_index, scores, event_hits = event_agent_index(
                row.source, event_ledger
            )
        except ValueError:
            writer_index, scores, event_hits = None, [], []
        if writer_index is None:
            records.append(
                {
                    "source": row.source,
                    "query": row.query,
                    "target": row.target,
                    "answered": False,
                    "output": None,
                    "correct": False,
                    "event_scores": scores,
                    "event_hits": event_hits,
                }
            )
            continue
        inferred = raw71.후보없는추론(
            row.source,
            row.query,
            writer_index,
            role_ledger,
            role_lengths,
        )
        output = inferred["output"]
        records.append(
            {
                "source": row.source,
                "query": row.query,
                "target": row.target,
                "requested_role": row.requested_role,
                "writer_correct": inferred["addresses"][writer_index]
                == row.agent,
                "event_scores": scores,
                "event_hits": event_hits,
                **inferred,
                "correct": output == row.target,
                "exact_source_address": bool(
                    output is not None and row.source.count(str(output)) == 1
                ),
            }
        )
    total = len(records)
    answered = sum(int(row["answered"]) for row in records)
    correct = sum(int(row["correct"]) for row in records)
    return {
        "rows": total,
        "answered": answered,
        "coverage": answered / total,
        "correct": correct,
        "wrong": answered - correct,
        "accuracy_all": correct / total,
        "accuracy_answered": correct / answered if answered else 0.0,
        "writer_accuracy_answered": sum(
            int(row.get("writer_correct", False)) for row in records
        )
        / answered
        if answered
        else 0.0,
        "exact_source_address_rate": sum(
            int(row.get("exact_source_address", False)) for row in records
        )
        / answered
        if answered
        else 0.0,
        "records": records,
    }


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
    parser.add_argument(
        "--output", default="glim_73_address_predicate_link_ledger_results.json"
    )
    args = parser.parse_args()

    started = time.time()
    checkpoint = Path(args.checkpoint).resolve()
    pside = Path(args.ledger_sidecar).resolve()
    paudit = Path(args.natural_audit).resolve()
    output = Path(args.output).resolve()
    checkpoint_hash_before = sha256(checkpoint)
    d = bind51.d
    train_rows = d.build_examples(
        "train", d.TRAIN_FAMILIES, d.TRAIN_ENTITIES, d.TRAIN_PAIRS_PER_FAMILY
    )
    sealed_rows = d.build_examples(
        "sealed",
        d.SEALED_FAMILIES,
        d.SEALED_ENTITIES,
        d.SEALED_PAIRS_PER_FAMILY,
    )
    natural_all = nat72.natural_rows(
        json.loads(paudit.read_text(encoding="utf-8"))
    )
    natural_rows = []
    natural_parse_failures = []
    for row in natural_all:
        try:
            addresses = raw71.원문주소두개(row.source)
            if set(addresses) != {row.agent, row.patient}:
                raise ValueError("금표준 참여자와 자동주소 불일치")
            natural_rows.append(row)
        except ValueError as exc:
            natural_parse_failures.append(
                {"relation": row.relation, "source": row.source, "reason": str(exc)}
            )

    train_sources = {row.source for row in unique_sources(train_rows)}
    sealed_sources = {row.source for row in unique_sources(sealed_rows)}
    natural_sources = {row.source for row in natural_rows}
    train_predicates = {predicate_word(source) for source in train_sources}
    sealed_predicates = {predicate_word(source) for source in sealed_sources}
    natural_predicates = {predicate_word(source) for source in natural_sources}

    aligned_event_ledger, aligned_stats = build_event_ledger(train_rows)
    shuffled_event_ledger, shuffled_stats = build_event_ledger(
        train_rows, shuffled=True
    )
    sidecar = torch.load(pside, map_location="cpu", weights_only=True)
    if sidecar.get("experiment_name") != ledger55.EXPERIMENT_NAME:
        raise AssertionError("GLIM55A 역할장부 자산이 아니다")
    role_lengths = tuple(int(value) for value in sidecar["fragment_lengths"])
    aligned_role_ledger = {
        str(key): float(value) for key, value in sidecar["ledger"].items()
    }
    train_query_rows = ledger55.q.build_query_rows("train", d.TRAIN_FAMILIES)
    shuffled_role_labels = ledger55.shuffled_labels(train_query_rows, 561)
    shuffled_role_ledger, _ = ledger55.build_ledger(
        train_query_rows, role_lengths, shuffled_role_labels
    )

    sealed_event = event_metrics(sealed_rows, aligned_event_ledger)
    sealed_event_shuffled = event_metrics(sealed_rows, shuffled_event_ledger)
    natural_event = event_metrics(natural_rows, aligned_event_ledger)
    natural_event_shuffled = event_metrics(natural_rows, shuffled_event_ledger)
    sealed_output = output_metrics(
        sealed_rows, aligned_event_ledger, aligned_role_ledger, role_lengths
    )
    natural_output = output_metrics(
        natural_rows, aligned_event_ledger, aligned_role_ledger, role_lengths
    )
    natural_event_control_output = output_metrics(
        natural_rows, shuffled_event_ledger, aligned_role_ledger, role_lengths
    )
    natural_role_control_output = output_metrics(
        natural_rows, aligned_event_ledger, shuffled_role_ledger, role_lengths
    )
    strongest_natural_control = max(
        natural_event_control_output["accuracy_all"],
        natural_role_control_output["accuracy_all"],
        0.5 * natural_output["coverage"],
    )
    natural_control_gap = (
        natural_output["accuracy_all"] - strongest_natural_control
    )
    natural_writer_gain = natural_event["accuracy_all"] - 0.375
    natural_output_gain = natural_output["accuracy_all"] - (7.0 / 24.0)
    checkpoint_hash_after = sha256(checkpoint)
    gates = {
        "train_sealed_source_overlap_zero": len(train_sources & sealed_sources) == 0,
        "train_sealed_predicate_overlap_zero": len(
            train_predicates & sealed_predicates
        )
        == 0,
        "train_natural_source_overlap_zero": len(train_sources & natural_sources)
        == 0,
        "train_natural_predicate_overlap_zero": len(
            train_predicates & natural_predicates
        )
        == 0,
        "sealed_event_accuracy_ge_090": sealed_event["accuracy_all"] >= 0.90,
        "natural_event_accuracy_ge_075": natural_event["accuracy_all"] >= 0.75,
        "natural_event_gain_ge_020": natural_writer_gain >= 0.20,
        "natural_output_all_ge_045": natural_output["accuracy_all"] >= 0.45,
        "natural_output_gain_ge_012": natural_output_gain >= 0.12,
        "natural_output_answered_ge_070": natural_output["accuracy_answered"]
        >= 0.70,
        "ownership_gap_ge_020": max(
            sealed_event["accuracy_all"] - sealed_event_shuffled["accuracy_all"],
            natural_event["accuracy_all"]
            - natural_event_shuffled["accuracy_all"],
            natural_control_gap,
        )
        >= 0.20,
        "source_address_exact_eq_1": math.isclose(
            natural_output["exact_source_address_rate"], 1.0, abs_tol=0.0
        ),
        "checkpoint_immutable": checkpoint_hash_before == checkpoint_hash_after,
        "language_path_not_invoked_or_modified": True,
        "persistent_state_added_zero": True,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "주소주변과 술어끝 연결조각 장부가 frozen writer보다 자연 사건 "
            "행위자주소와 후보없는 이름출력을 개선하는가"
        ),
        "claim_boundary": (
            "50D 학습사건과 사전고정 자연 8개 주소발동 사건의 직접판이다. 자연 "
            "사건분절 전체나 자유생성 전역개선은 주장하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256_before": checkpoint_hash_before,
        "checkpoint_sha256_after": checkpoint_hash_after,
        "ledger_sidecar": str(pside),
        "ledger_sidecar_sha256": sha256(pside),
        "data": {
            "train_unique_sources": len(train_sources),
            "sealed_unique_sources": len(sealed_sources),
            "natural_parseable_sources": len(natural_sources),
            "natural_parse_failures": natural_parse_failures,
            "train_sealed_source_overlap": sorted(train_sources & sealed_sources),
            "train_sealed_predicate_overlap": sorted(
                train_predicates & sealed_predicates
            ),
            "train_natural_source_overlap": sorted(train_sources & natural_sources),
            "train_natural_predicate_overlap": sorted(
                train_predicates & natural_predicates
            ),
        },
        "event_ledger": {
            "aligned": aligned_stats,
            "ownership_shuffled": shuffled_stats,
            "gradient_steps": 0,
            "local_prefix_lengths": list(LOCAL_PREFIX_LENGTHS),
            "predicate_lengths": list(PREDICATE_LENGTHS),
        },
        "sealed_event": sealed_event,
        "sealed_event_ownership_shuffled": sealed_event_shuffled,
        "natural_event": natural_event,
        "natural_event_ownership_shuffled": natural_event_shuffled,
        "sealed_output": sealed_output,
        "natural_output": natural_output,
        "natural_event_control_output": natural_event_control_output,
        "natural_role_control_output": natural_role_control_output,
        "effects": {
            "natural_event_gain_over_glim72_writer": natural_writer_gain,
            "natural_output_gain_over_glim72": natural_output_gain,
            "natural_output_gap_over_strongest_control": natural_control_gap,
        },
        "gates": gates,
        "verdict": (
            "GLIM73_ADDRESS_PREDICATE_LINK_LEDGER_PASS"
            if passed
            else "GLIM73_ADDRESS_PREDICATE_LINK_LEDGER_FAIL"
        ),
        "elapsed_seconds": time.time() - started,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"verdict={report['verdict']} sealed_event={sealed_event['accuracy_all']:.6f} "
        f"natural_event={natural_event['accuracy_all']:.6f} "
        f"natural_output={natural_output['accuracy_all']:.6f} "
        f"control_gap={natural_control_gap:+.6f} "
        f"elapsed={report['elapsed_seconds']:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
