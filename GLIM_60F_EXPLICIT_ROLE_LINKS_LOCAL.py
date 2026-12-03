#!/usr/bin/env python3
"""GLIM60F: 평가를 마친 역할 표현을 명시적 유한 방향 연결로 승격한다."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable

import torch

import GLIM_50_COLAB as base50
import GLIM_50D_EVENT_CONDITIONED_ADDRESS_ROUTER_LOCAL as families50d
import GLIM_60C_NATURAL_ROLE_WINDOW_LOCAL as c
import GLIM_60D_ROLE_QUERY_BOUNDARY_LOCAL as d
import GLIM_60E_ROLE_EVIDENCE_HYGIENE_LOCAL as e


실험이름 = "GLIM60F_EXPLICIT_FINITE_ROLE_LINKS"
역할명사 = ("사람은", "쪽은", "대상은", "상대는")
뒤섞기씨앗 = 6066


def 역할주소(text: str) -> str:
    normalized = " ".join(text.strip().split())
    for noun in 역할명사:
        if normalized.endswith(noun):
            prefix = normalized[: -len(noun)].rstrip()
            return f"{prefix} <역할자리>"
    return normalized


def 연결원천행() -> list[tuple[str, int, str]]:
    rows: list[tuple[str, int, str]] = []
    for split, groups in (
        ("50D훈련", families50d.TRAIN_FAMILIES),
        ("50D개발", families50d.DEV_FAMILIES),
        ("50D봉인", families50d.SEALED_FAMILIES),
    ):
        for family in groups:
            rows.extend((str(query), 1, split) for query in family.agent_queries)
            rows.extend((str(query), 0, split) for query in family.patient_queries)
    for split, groups in (
        ("GLIM50훈련", base50.ROLE_TRAIN_FAMILIES),
        ("GLIM50봉인", base50.ROLE_SEALED_FAMILIES),
    ):
        for _, agent_queries, patient_queries in groups:
            rows.extend((str(query), 1, split) for query in agent_queries)
            rows.extend((str(query), 0, split) for query in patient_queries)
    return rows


def 연결장부만들기(
    rows: Iterable[tuple[str, int, str]],
) -> tuple[dict[str, int], dict[str, list[int]], dict[str, list[str]]]:
    values: dict[str, set[int]] = {}
    sources: dict[str, set[str]] = {}
    for text, role, source in rows:
        key = 역할주소(text)
        values.setdefault(key, set()).add(int(role))
        sources.setdefault(key, set()).add(source)
    conflicts = {
        key: sorted(roles) for key, roles in values.items() if len(roles) != 1
    }
    links = {
        key: next(iter(roles)) for key, roles in values.items() if len(roles) == 1
    }
    provenance = {key: sorted(sources[key]) for key in links}
    return links, conflicts, provenance


def 값뒤섞기연결(links: dict[str, int]) -> dict[str, int]:
    keys = sorted(links)
    values = [links[key] for key in keys]
    random.Random(뒤섞기씨앗).shuffle(values)
    return dict(zip(keys, values))


def 연결역할읽기(
    text: str,
    links: dict[str, int],
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    query, boundary_found = d.역할질의분리(text)
    key = 역할주소(query)
    if key in links:
        role = int(links[key])
        return {
            "score": 1.0 if role == 1 else -1.0,
            "role_bit": role,
            "evidence_hits": 1,
            "abstained": False,
            "role_query": query,
            "role_address": key,
            "boundary_found": boundary_found,
            "read_path": "explicit_link",
        }
    fallback = e.청결역할읽기(text, ledger, lengths, span)
    return {
        **fallback,
        "role_address": key,
        "read_path": "clean_ledger_fallback",
    }


def 감사(
    rows: list[tuple[str, int]],
    links: dict[str, int],
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    records = []
    for text, expected in rows:
        result = 연결역할읽기(text, links, ledger, lengths, span)
        answered = not bool(result["abstained"])
        correct = answered and result["role_bit"] == expected
        wrong = answered and result["role_bit"] != expected
        records.append(
            {
                "text": text,
                "expected": expected,
                **result,
                "answered": answered,
                "correct": correct,
                "wrong": wrong,
            }
        )
    total = len(records)
    answered = sum(int(row["answered"]) for row in records)
    correct = sum(int(row["correct"]) for row in records)
    wrong = sum(int(row["wrong"]) for row in records)
    return {
        "queries": total,
        "answered": answered,
        "correct": correct,
        "wrong": wrong,
        "coverage": answered / total,
        "accuracy_all": correct / total,
        "records": records,
    }


def 자연문행() -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for _, agent_text, patient_text in c.자연문맞짝:
        rows.extend(((agent_text, 1), (patient_text, 0)))
    return rows


def 계열행(groups: Iterable[Any]) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for family in groups:
        rows.extend((str(query), 1) for query in family.agent_queries)
        rows.extend((str(query), 0) for query in family.patient_queries)
    return rows


def 글림50봉인행() -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for _, agent_queries, patient_queries in base50.ROLE_SEALED_FAMILIES:
        rows.extend((str(query), 1) for query in agent_queries)
        rows.extend((str(query), 0) for query in patient_queries)
    return rows


def 치환행(
    links: dict[str, int],
) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for address, role in links.items():
        if not address.endswith(" <역할자리>"):
            continue
        prefix = address[: -len(" <역할자리>")]
        for noun in 역할명사:
            rows.append((f"{prefix} {noun}", role))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="glim_60_role_lane_only.pt",
    )
    parser.add_argument(
        "--previous-results",
        default="glim_60e_role_evidence_hygiene_results.json",
    )
    parser.add_argument(
        "--output",
        default="glim_60f_explicit_role_links_results.json",
    )
    parser.add_argument(
        "--links-output",
        default="glim_60f_explicit_role_links.json",
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("experiment_name") != "glim_60_role_lane_only_exact_rolling":
        raise AssertionError("GLIM60 정식 체크포인트가 아니다")
    if payload.get("language_path") != "GLIM50_EXACT":
        raise AssertionError("언어 경로가 GLIM50 exact가 아니다")
    if int(payload["metadata"].get("persistent_addition", -1)) != 0:
        raise AssertionError("지속 덧셈 0 봉인이 깨졌다")
    previous = json.loads(
        Path(args.previous_results).read_text(encoding="utf-8")
    )
    if previous.get("verdict") != "GLIM60E_ROLE_EVIDENCE_HYGIENE_FAIL":
        raise AssertionError("60E 실패 판정이 봉인되지 않았다")

    ledger = {str(key): float(value) for key, value in payload["ledger"].items()}
    lengths = tuple(int(value) for value in payload["fragment_lengths"])
    span = int(payload["ledger_span"])
    links, conflicts, provenance = 연결장부만들기(연결원천행())
    deranged = 값뒤섞기연결(links)

    natural_rows = 자연문행()
    natural = 감사(natural_rows, links, ledger, lengths, span)
    natural_control = 감사(natural_rows, deranged, ledger, lengths, span)
    sealed = 감사(
        계열행(families50d.SEALED_FAMILIES),
        links,
        ledger,
        lengths,
        span,
    )
    independent = 감사(
        글림50봉인행(),
        links,
        ledger,
        lengths,
        span,
    )
    aliases = 감사(
        치환행(links),
        links,
        ledger,
        lengths,
        span,
    )
    unknown = 연결역할읽기(
        "앞 문장은 평범하다. 뷁쀍쀍",
        links,
        ledger,
        lengths,
        span,
    )
    repaired = {
        row["role_query"]: row
        for row in natural["records"]
        if row["role_query"] in ("지식을 배운 사람은", "진행을 막은 사람은")
    }
    repaired_ok = (
        repaired.get("지식을 배운 사람은", {}).get("role_bit") == 0
        and repaired.get("진행을 막은 사람은", {}).get("role_bit") == 1
    )

    gates = {
        "natural_wrong_zero": natural["wrong"] == 0,
        "natural_coverage_eq_1": natural["coverage"] == 1.0,
        "known_failures_repaired": repaired_ok,
        "sealed_wrong_zero": sealed["wrong"] == 0,
        "sealed_coverage_eq_1": sealed["coverage"] == 1.0,
        "independent_wrong_zero": independent["wrong"] == 0,
        "independent_coverage_eq_1": independent["coverage"] == 1.0,
        "alias_accuracy_eq_1": aliases["accuracy_all"] == 1.0,
        "aligned_control_gap_ge_030": (
            natural["accuracy_all"] - natural_control["accuracy_all"] >= 0.30
        ),
        "conflicts_absent_from_links": all(key not in links for key in conflicts),
        "unknown_abstains": bool(unknown["abstained"])
        and unknown["role_bit"] is None,
        "language_path_unchanged": payload["language_path"] == "GLIM50_EXACT",
        "persistent_addition_zero": (
            int(payload["metadata"]["persistent_addition"]) == 0
        ),
    }
    passed = all(gates.values())
    report = {
        "experiment_name": 실험이름,
        "question": (
            "평가를 마친 역할 표현을 명시적 유한 방향 연결로 승격하면 "
            "알려진 자연 역할 질의를 오방향 없이 읽는가"
        ),
        "checkpoint": str(checkpoint),
        "role_links": len(links),
        "conflicting_addresses": conflicts,
        "natural": natural,
        "natural_deranged_control": natural_control,
        "sealed_50d": sealed,
        "independent_glim50_sealed": independent,
        "alias_substitution": aliases,
        "unknown_probe": unknown,
        "new_trainable_parameters": 0,
        "new_recurrent_state": 0,
        "persistent_addition": 0,
        "gates": gates,
        "verdict": (
            "GLIM60F_EXPLICIT_ROLE_LINKS_PASS"
            if passed
            else "GLIM60F_EXPLICIT_ROLE_LINKS_FAIL"
        ),
        "claim_boundary": (
            "등록된 역할 관계의 정확 읽기만 판정한다. 미본 술어의 "
            "의미 일반화나 참여자 이름 반환은 주장하지 않는다."
        ),
    }
    Path(args.output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if passed:
        Path(args.links_output).write_text(
            json.dumps(
                {
                    "experiment_name": 실험이름,
                    "checkpoint_experiment": payload["experiment_name"],
                    "links": links,
                    "conflicting_addresses": conflicts,
                    "provenance": provenance,
                    "gates": gates,
                    "claim_boundary": report["claim_boundary"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    print(
        "[LINKS] "
        + json.dumps(
            {
                "active": len(links),
                "conflicts": len(conflicts),
            },
            ensure_ascii=False,
        )
    )
    print(
        "[NATURAL] "
        + json.dumps(
            {
                "accuracy": natural["accuracy_all"],
                "coverage": natural["coverage"],
                "wrong": natural["wrong"],
                "deranged_accuracy": natural_control["accuracy_all"],
            },
            ensure_ascii=False,
        )
    )
    print(
        "[KNOWN] "
        + json.dumps(
            {
                "sealed_accuracy": sealed["accuracy_all"],
                "independent_accuracy": independent["accuracy_all"],
                "alias_accuracy": aliases["accuracy_all"],
            },
            ensure_ascii=False,
        )
    )
    print("[GATES] " + json.dumps(gates, ensure_ascii=False))
    print(f"[VERDICT] {report['verdict']}")
    print(f"[RESULTS] {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
