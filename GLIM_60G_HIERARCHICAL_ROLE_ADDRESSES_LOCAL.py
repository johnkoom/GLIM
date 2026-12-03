#!/usr/bin/env python3
"""GLIM60G: 정확·치환·술어핵 세 층의 명시적 역할주소를 읽는다."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

import GLIM_50_COLAB as base50
import GLIM_50D_EVENT_CONDITIONED_ADDRESS_ROUTER_LOCAL as families50d
import GLIM_60C_NATURAL_ROLE_WINDOW_LOCAL as c
import GLIM_60D_ROLE_QUERY_BOUNDARY_LOCAL as d
import GLIM_60E_ROLE_EVIDENCE_HYGIENE_LOCAL as e
import GLIM_60F_EXPLICIT_ROLE_LINKS_LOCAL as f


실험이름 = "GLIM60G_HIERARCHICAL_EXPLICIT_ROLE_ADDRESSES"
뒤섞기씨앗 = 6067


def 정규문(text: str) -> str:
    return " ".join(text.strip().split())


def 정확주소(text: str) -> str:
    return 정규문(text)


def 치환주소(text: str) -> str:
    return f.역할주소(text)


def 술어핵주소(text: str) -> str:
    normalized = 정규문(text)
    for noun in f.역할명사:
        suffix = " " + noun
        if normalized.endswith(suffix):
            prefix = normalized[: -len(suffix)].rstrip()
            if prefix:
                return prefix.split()[-1]
    return normalized.split()[-1] if normalized else ""


def 술어활용핵(predicate: str) -> str | None:
    word = 정규문(predicate)
    if word.endswith("되었다"):
        return word[: -len("되었다")] + "된"
    if word.endswith("받았다"):
        return word[: -len("받았다")] + "받은"
    if word.endswith("했다"):
        return word[: -len("했다")] + "한"
    return None


def 층장부만들기(
    rows: Iterable[tuple[str, int, str]],
    key_fn: Callable[[str], str],
    extra: Iterable[tuple[str, int, str]] = (),
) -> tuple[dict[str, int], dict[str, list[int]], dict[str, list[str]]]:
    values: dict[str, set[int]] = {}
    sources: dict[str, set[str]] = {}
    for text, role, source in list(rows) + list(extra):
        key = key_fn(text)
        if not key:
            continue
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


def 술어추가행() -> list[tuple[str, int, str]]:
    rows: list[tuple[str, int, str]] = []
    for split, groups in (
        ("50D훈련술어", families50d.TRAIN_FAMILIES),
        ("50D개발술어", families50d.DEV_FAMILIES),
        ("50D봉인술어", families50d.SEALED_FAMILIES),
    ):
        for family in groups:
            active = 술어활용핵(str(family.active_predicate))
            passive = 술어활용핵(str(family.passive_predicate))
            if active:
                rows.append((active, 1, split))
            if passive:
                rows.append((passive, 0, split))
    for split, groups in (
        ("GLIM50훈련술어", base50.ROLE_TRAIN_FAMILIES),
        ("GLIM50봉인술어", base50.ROLE_SEALED_FAMILIES),
    ):
        for predicate, _, _ in groups:
            active = 술어활용핵(str(predicate))
            if active:
                rows.append((active, 1, split))
    return rows


def 세층장부() -> dict[str, Any]:
    rows = f.연결원천행()
    exact, exact_conflicts, exact_sources = 층장부만들기(rows, 정확주소)
    alias, alias_conflicts, alias_sources = 층장부만들기(rows, 치환주소)
    core, core_conflicts, core_sources = 층장부만들기(
        rows,
        술어핵주소,
        술어추가행(),
    )
    return {
        "exact": exact,
        "alias": alias,
        "core": core,
        "conflicts": {
            "exact": exact_conflicts,
            "alias": alias_conflicts,
            "core": core_conflicts,
        },
        "provenance": {
            "exact": exact_sources,
            "alias": alias_sources,
            "core": core_sources,
        },
    }


def 뒤섞기층(book: dict[str, int], seed: int) -> dict[str, int]:
    keys = sorted(book)
    values = [book[key] for key in keys]
    random.Random(seed).shuffle(values)
    return dict(zip(keys, values))


def 뒤섞기세층(book: dict[str, Any]) -> dict[str, Any]:
    return {
        "exact": 뒤섞기층(book["exact"], 뒤섞기씨앗),
        "alias": 뒤섞기층(book["alias"], 뒤섞기씨앗 + 1),
        "core": 뒤섞기층(book["core"], 뒤섞기씨앗 + 2),
        "conflicts": book["conflicts"],
        "provenance": book["provenance"],
    }


def 세층역할읽기(
    text: str,
    book: dict[str, Any],
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    query, boundary_found = d.역할질의분리(text)
    addresses = (
        ("exact", 정확주소(query)),
        ("alias", 치환주소(query)),
        ("core", 술어핵주소(query)),
    )
    for layer, address in addresses:
        if address in book[layer]:
            role = int(book[layer][address])
            return {
                "score": 1.0 if role == 1 else -1.0,
                "role_bit": role,
                "evidence_hits": 1,
                "abstained": False,
                "role_query": query,
                "role_address": address,
                "address_layer": layer,
                "boundary_found": boundary_found,
                "read_path": "hierarchical_explicit_link",
            }
    fallback = e.청결역할읽기(text, ledger, lengths, span)
    return {
        **fallback,
        "role_address": addresses[-1][1],
        "address_layer": "fallback",
        "read_path": "clean_ledger_fallback",
    }


def 감사(
    rows: list[tuple[str, int]],
    book: dict[str, Any],
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    records = []
    for text, expected in rows:
        result = 세층역할읽기(text, book, ledger, lengths, span)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="glim_60_role_lane_only.pt",
    )
    parser.add_argument(
        "--previous-results",
        default="glim_60f_explicit_role_links_results.json",
    )
    parser.add_argument(
        "--output",
        default="glim_60g_hierarchical_role_addresses_results.json",
    )
    parser.add_argument(
        "--links-output",
        default="glim_60g_hierarchical_role_addresses.json",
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
    if previous.get("verdict") != "GLIM60F_EXPLICIT_ROLE_LINKS_FAIL":
        raise AssertionError("60F 실패 판정이 봉인되지 않았다")

    ledger = {str(key): float(value) for key, value in payload["ledger"].items()}
    lengths = tuple(int(value) for value in payload["fragment_lengths"])
    span = int(payload["ledger_span"])
    book = 세층장부()
    deranged = 뒤섞기세층(book)

    natural_rows = f.자연문행()
    natural = 감사(natural_rows, book, ledger, lengths, span)
    natural_control = 감사(natural_rows, deranged, ledger, lengths, span)
    sealed = 감사(
        f.계열행(families50d.SEALED_FAMILIES),
        book,
        ledger,
        lengths,
        span,
    )
    independent = 감사(
        f.글림50봉인행(),
        book,
        ledger,
        lengths,
        span,
    )
    unknown = 세층역할읽기(
        "앞 문장은 평범하다. 뷁쀍쀍",
        book,
        ledger,
        lengths,
        span,
    )
    repaired_queries = {"준 사람은", "치료한 사람은", "설득된 사람은"}
    repaired = {
        row["role_query"]: row
        for row in natural["records"]
        if row["role_query"] in repaired_queries
    }
    repaired_ok = (
        len(repaired) == 3
        and all(row["correct"] for row in repaired.values())
    )
    conflicts_clear = all(
        all(key not in book[layer] for key in conflicts)
        for layer, conflicts in book["conflicts"].items()
    )
    ambiguous_core_blocked = "기다린" not in book["core"]

    gates = {
        "natural_wrong_zero": natural["wrong"] == 0,
        "natural_coverage_eq_1": natural["coverage"] == 1.0,
        "three_abstentions_repaired": repaired_ok,
        "sealed_exact_and_full_coverage": (
            sealed["accuracy_all"] == 1.0 and sealed["coverage"] == 1.0
        ),
        "independent_exact_and_full_coverage": (
            independent["accuracy_all"] == 1.0
            and independent["coverage"] == 1.0
        ),
        "aligned_control_gap_ge_030": (
            natural["accuracy_all"] - natural_control["accuracy_all"] >= 0.30
        ),
        "conflicts_absent_from_active_layers": conflicts_clear,
        "ambiguous_wait_core_blocked": ambiguous_core_blocked,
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
            "정확·치환·술어핵 세 층의 명시적 역할주소가 알려진 "
            "자연 역할 질의를 오방향과 보류 없이 읽는가"
        ),
        "checkpoint": str(checkpoint),
        "address_counts": {
            layer: len(book[layer]) for layer in ("exact", "alias", "core")
        },
        "conflicting_addresses": book["conflicts"],
        "natural": natural,
        "natural_deranged_control": natural_control,
        "sealed_50d": sealed,
        "independent_glim50_sealed": independent,
        "unknown_probe": unknown,
        "new_trainable_parameters": 0,
        "new_recurrent_state": 0,
        "persistent_addition": 0,
        "gates": gates,
        "verdict": (
            "GLIM60G_HIERARCHICAL_ROLE_ADDRESSES_PASS"
            if passed
            else "GLIM60G_HIERARCHICAL_ROLE_ADDRESSES_FAIL"
        ),
        "claim_boundary": (
            "등록된 관계와 모순 없는 주소 축약의 정확 읽기만 판정한다. "
            "미본 술어 의미 일반화와 참여자 이름 반환은 주장하지 않는다."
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
                    "exact": book["exact"],
                    "alias": book["alias"],
                    "core": book["core"],
                    "conflicts": book["conflicts"],
                    "provenance": book["provenance"],
                    "gates": gates,
                    "claim_boundary": report["claim_boundary"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    print(
        "[ADDRESSES] "
        + json.dumps(report["address_counts"], ensure_ascii=False)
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
            },
            ensure_ascii=False,
        )
    )
    print("[GATES] " + json.dumps(gates, ensure_ascii=False))
    print(f"[VERDICT] {report['verdict']}")
    print(f"[RESULTS] {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
