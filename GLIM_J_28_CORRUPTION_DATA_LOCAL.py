#!/usr/bin/env python3
"""GLIM-J28: deterministic train-only rubric corruption data.

This file implements only the pre-registered data pilot. It does not train or
promote a scorer. See GLIM_J_28_CORRUPTION_ALIGNMENT_CARD.md.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Sequence

from GLIM_J_08_COLAB import SENTENCE_PATTERN


CODE_VERSION = "GLIM_J_28_CORRUPTION_DATA"
SEED = 28042
SCORE_FLOOR = 3.0
EXPECTED_TRAIN_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_VALIDATION_SHA256 = (
    "0805445029328848164cf15f34b90b88fb5f7896d7b73f24f1717b733a9a00a4"
)
AXES = ("content", "organization", "expression")
TOKEN_PATTERN = re.compile(r"[가-힣]{2,}|[A-Za-z]{2,}|[0-9]+")
CORE_PATTERN = re.compile(r"[가-힣A-Za-z0-9]")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_int(*parts: Any) -> int:
    joined = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(joined).digest()[:8], "big")


def atomic_json_dump(value: Any, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


def atomic_jsonl_dump(rows: Sequence[dict[str, Any]], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
    os.replace(temporary, destination)


def load_rows(path: str | Path, expected_sha256: str) -> list[dict[str, Any]]:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise AssertionError(f"data SHA256 changed: {actual} != {expected_sha256}")
    rows = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            required = {"id", "prompt_num", "prompt", "essay", "score"}
            missing = sorted(required - set(row))
            if missing:
                raise AssertionError(f"line {line_number} missing: {missing}")
            if not all(axis in row["score"] for axis in AXES):
                raise AssertionError(f"line {line_number} score axes missing")
            rows.append(row)
    return rows


def load_ids(path: str | Path, expected_sha256: str) -> set[str]:
    """Load only IDs from the held-out file; never expose its text or scores."""
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise AssertionError(f"data SHA256 changed: {actual} != {expected_sha256}")
    identifiers = set()
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "id" not in row:
                raise AssertionError(f"line {line_number} missing: id")
            identifier = str(row["id"])
            if identifier in identifiers:
                raise AssertionError(f"duplicate id at line {line_number}: {identifier}")
            identifiers.add(identifier)
    return identifiers


def sentence_segments(text: str) -> list[str]:
    """Return J08-compatible sentence segments while preserving every character."""
    matches = list(SENTENCE_PATTERN.finditer(text))
    if not matches:
        return [text]
    segments = []
    cursor = 0
    for match in matches:
        segments.append(text[cursor : match.end()])
        cursor = match.end()
    if cursor < len(text):
        segments[-1] += text[cursor:]
    if "".join(segments) != text:
        raise AssertionError("sentence segmentation did not preserve the source")
    return segments


def stripped_segment(segment: str) -> str:
    return segment.strip()


def preferred_middle_index(segments: Sequence[str]) -> int | None:
    if len(segments) < 3:
        return None
    indices = list(range(1, len(segments) - 1))
    eligible = [
        index
        for index in indices
        if 35 <= len(stripped_segment(segments[index])) <= 260
    ]
    candidates = eligible or indices
    return max(
        candidates,
        key=lambda index: (
            len(stripped_segment(segments[index])),
            -abs(index - len(segments) / 2),
        ),
    )


def lexical_tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_PATTERN.findall(text)}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def donor_representatives(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        segments = sentence_segments(str(row["essay"]))
        index = preferred_middle_index(segments)
        if index is None:
            continue
        text = stripped_segment(segments[index])
        if not text:
            continue
        result.append(
            {
                "source_id": str(row["id"]),
                "prompt_num": str(row["prompt_num"]),
                "sentence": text,
                "length": len(text),
                "tokens": lexical_tokens(text),
            }
        )
    return result


def choose_content_donors(
    row: dict[str, Any],
    target_sentence: str,
    donors: Sequence[dict[str, Any]],
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    source_id = str(row["id"])
    source_prompt = str(row["prompt_num"])
    target_length = max(1, len(target_sentence))
    prompt_tokens = lexical_tokens(str(row["prompt"]))

    def length_ok(candidate: dict[str, Any]) -> bool:
        ratio = candidate["length"] / target_length
        return 0.8 <= ratio <= 1.2

    same_prompt = [
        candidate
        for candidate in donors
        if candidate["source_id"] != source_id
        and candidate["prompt_num"] == source_prompt
        and length_ok(candidate)
    ]
    other_prompt = [
        candidate
        for candidate in donors
        if candidate["prompt_num"] != source_prompt and length_ok(candidate)
    ]
    if not same_prompt or not other_prompt:
        return None
    control = min(
        same_prompt,
        key=lambda candidate: (
            abs(candidate["length"] - target_length),
            -jaccard(prompt_tokens, candidate["tokens"]),
            stable_int(seed, source_id, "control", candidate["source_id"]),
        ),
    )
    corruption = min(
        other_prompt,
        key=lambda candidate: (
            jaccard(prompt_tokens, candidate["tokens"]),
            abs(candidate["length"] - target_length),
            stable_int(seed, source_id, "corrupt", candidate["source_id"]),
        ),
    )
    return corruption, control


def replace_segment(
    segments: Sequence[str], index: int, replacement: str
) -> str:
    original = segments[index]
    leading = original[: len(original) - len(original.lstrip())]
    trailing = original[len(original.rstrip()) :]
    updated = list(segments)
    updated[index] = leading + replacement.strip() + trailing
    return "".join(updated)


def organization_corruption(
    essay: str, source_id: str, seed: int
) -> tuple[str, dict[str, Any]] | None:
    segments = sentence_segments(essay)
    if len(segments) < 4:
        return None
    interior = list(range(1, len(segments) - 1))
    shift = 1 + stable_int(seed, source_id, "organization") % (len(interior) - 1)
    rotated = interior[shift:] + interior[:shift]
    order = [0] + rotated + [len(segments) - 1]
    corrupted = "".join(segments[index] for index in order)
    if corrupted == essay:
        raise AssertionError("organization corruption was a no-op")
    if collections.Counter(corrupted) != collections.Counter(essay):
        raise AssertionError("organization corruption changed the character multiset")
    return corrupted, {
        "sentence_count": len(segments),
        "original_order": list(range(len(segments))),
        "corrupted_order": order,
        "character_multiset_preserved": True,
    }


def expression_corruption(
    essay: str, source_id: str, seed: int
) -> tuple[str, dict[str, Any]] | None:
    spaces = [
        index
        for index, character in enumerate(essay)
        if character == " " and 0 < index < len(essay) - 1
    ]
    punctuation = [
        index for index, character in enumerate(essay) if character in ".,!?"
    ]
    if len(spaces) < 8 or len(punctuation) < 2:
        return None
    rng = random.Random(stable_int(seed, source_id, "expression"))
    rng.shuffle(spaces)
    rng.shuffle(punctuation)
    removed_spaces = set(spaces[:4])
    duplicated_spaces = set(spaces[4:8])
    duplicated_punctuation = set(punctuation[: min(4, len(punctuation))])
    output = []
    for index, character in enumerate(essay):
        if index in removed_spaces:
            continue
        output.append(character)
        if index in duplicated_spaces or index in duplicated_punctuation:
            output.append(character)
    corrupted = "".join(output)
    if corrupted == essay:
        raise AssertionError("expression corruption was a no-op")
    original_core = "".join(CORE_PATTERN.findall(essay))
    corrupted_core = "".join(CORE_PATTERN.findall(corrupted))
    if original_core != corrupted_core:
        raise AssertionError("expression corruption changed the lexical core")
    return corrupted, {
        "removed_spaces": len(removed_spaces),
        "duplicated_spaces": len(duplicated_spaces),
        "duplicated_punctuation": len(duplicated_punctuation),
        "lexical_core_preserved": True,
        "length_delta": len(corrupted) - len(essay),
        "length_delta_ratio": (len(corrupted) - len(essay)) / max(1, len(essay)),
    }


def base_record(
    row: dict[str, Any], axis: str, corrupted_essay: str, seed: int
) -> dict[str, Any]:
    source_id = str(row["id"])
    return {
        "record_id": hashlib.sha256(
            f"{CODE_VERSION}|{seed}|{source_id}|{axis}".encode("utf-8")
        ).hexdigest()[:24],
        "code_version": CODE_VERSION,
        "seed": seed,
        "source_id": source_id,
        "document_id": str(row.get("document_id", "")),
        "prompt_num": str(row["prompt_num"]),
        "prompt_text": str(row["prompt"]),
        "axis": axis,
        "original_score": {
            name: float(row["score"][name]) for name in AXES
        },
        "original_essay": str(row["essay"]),
        "corrupted_essay": corrupted_essay,
        "target_relation": {
            "preferred": "original_essay",
            "dispreferred": "corrupted_essay",
            "target_axis": axis,
            "minimum_pair_margin": 0.25,
            "non_target_axes_consistency": True,
        },
    }


def build_records(
    rows: Sequence[dict[str, Any]], seed: int = SEED
) -> list[dict[str, Any]]:
    donors = donor_representatives(rows)
    records: list[dict[str, Any]] = []
    for row in rows:
        source_id = str(row["id"])
        essay = str(row["essay"])

        if float(row["score"]["content"]) >= SCORE_FLOOR:
            segments = sentence_segments(essay)
            target_index = preferred_middle_index(segments)
            if target_index is not None:
                target_sentence = stripped_segment(segments[target_index])
                selected = choose_content_donors(
                    row, target_sentence, donors, seed
                )
                if selected is not None:
                    corruption, control = selected
                    corrupted = replace_segment(
                        segments, target_index, corruption["sentence"]
                    )
                    matched_control = replace_segment(
                        segments, target_index, control["sentence"]
                    )
                    record = base_record(row, "content", corrupted, seed)
                    prompt_tokens = lexical_tokens(str(row["prompt"]))
                    record.update(
                        {
                            "matched_control_essay": matched_control,
                            "matched_control_role": (
                                "same-prompt, same-operation, length-matched "
                                "sentence replacement"
                            ),
                            "transform": {
                                "name": "cross_prompt_sentence_replacement",
                                "target_sentence_index": target_index,
                                "target_sentence": target_sentence,
                                "target_sentence_length": len(target_sentence),
                                "corruption_donor_source_id": corruption[
                                    "source_id"
                                ],
                                "corruption_donor_prompt_num": corruption[
                                    "prompt_num"
                                ],
                                "corruption_donor_sentence": corruption[
                                    "sentence"
                                ],
                                "corruption_donor_length": corruption["length"],
                                "corruption_prompt_overlap": jaccard(
                                    prompt_tokens, corruption["tokens"]
                                ),
                                "control_donor_source_id": control["source_id"],
                                "control_donor_prompt_num": control["prompt_num"],
                                "control_donor_sentence": control["sentence"],
                                "control_donor_length": control["length"],
                                "control_prompt_overlap": jaccard(
                                    prompt_tokens, control["tokens"]
                                ),
                            },
                        }
                    )
                    records.append(record)

        if float(row["score"]["organization"]) >= SCORE_FLOOR:
            result = organization_corruption(essay, source_id, seed)
            if result is not None:
                corrupted, metadata = result
                record = base_record(row, "organization", corrupted, seed)
                record["matched_control_essay"] = essay
                record["matched_control_role"] = (
                    "same characters and sentences in the original order"
                )
                record["transform"] = {
                    "name": "fixed_endpoints_middle_sentence_rotation",
                    **metadata,
                }
                records.append(record)

        if float(row["score"]["expression"]) >= SCORE_FLOOR:
            result = expression_corruption(essay, source_id, seed)
            if result is not None:
                corrupted, metadata = result
                record = base_record(row, "expression", corrupted, seed)
                record["matched_control_essay"] = essay
                record["matched_control_role"] = (
                    "same lexical core and sentence order without injected noise"
                )
                record["transform"] = {
                    "name": "fixed_budget_spacing_punctuation_noise",
                    **metadata,
                }
                records.append(record)
    records.sort(key=lambda row: (row["source_id"], row["axis"]))
    ids = [row["record_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate corruption record IDs")
    return records


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def audit_records(
    records: Sequence[dict[str, Any]],
    train_rows: Sequence[dict[str, Any]],
    validation_ids: set[str],
    rebuilt_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    train_ids = {str(row["id"]) for row in train_rows}
    expected_prompts = {str(row["prompt_num"]) for row in train_rows}
    axis_counts = collections.Counter(row["axis"] for row in records)
    prompt_axis_counts: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    validation_leaks = []
    unknown_ids = []
    organization_total = organization_exact = 0
    expression_total = expression_core_exact = expression_length_ok = 0
    content_total = content_prompt_rules = content_length_ok = 0
    content_overlap_better = 0

    for record in records:
        axis = record["axis"]
        prompt_axis_counts[axis][str(record["prompt_num"])] += 1
        referenced_ids = [str(record["source_id"])]
        transform = record["transform"]
        if axis == "content":
            referenced_ids.extend(
                [
                    str(transform["corruption_donor_source_id"]),
                    str(transform["control_donor_source_id"]),
                ]
            )
        validation_leaks.extend(
            identifier for identifier in referenced_ids if identifier in validation_ids
        )
        unknown_ids.extend(
            identifier for identifier in referenced_ids if identifier not in train_ids
        )

        if axis == "organization":
            organization_total += 1
            original = record["original_essay"]
            corrupted = record["corrupted_essay"]
            exact = (
                collections.Counter(original) == collections.Counter(corrupted)
                and len(sentence_segments(original))
                == len(sentence_segments(corrupted))
                and original != corrupted
            )
            organization_exact += int(exact)
        elif axis == "expression":
            expression_total += 1
            original_core = "".join(CORE_PATTERN.findall(record["original_essay"]))
            corrupted_core = "".join(
                CORE_PATTERN.findall(record["corrupted_essay"])
            )
            expression_core_exact += int(original_core == corrupted_core)
            delta_ratio = abs(float(transform["length_delta_ratio"]))
            expression_length_ok += int(delta_ratio <= 0.02)
        elif axis == "content":
            content_total += 1
            prompt_rule = (
                str(transform["corruption_donor_prompt_num"])
                != str(record["prompt_num"])
                and str(transform["control_donor_prompt_num"])
                == str(record["prompt_num"])
            )
            content_prompt_rules += int(prompt_rule)
            target_length = max(1, int(transform["target_sentence_length"]))
            ratios = (
                int(transform["corruption_donor_length"]) / target_length,
                int(transform["control_donor_length"]) / target_length,
            )
            content_length_ok += int(
                all(0.8 <= ratio <= 1.2 for ratio in ratios)
            )
            content_overlap_better += int(
                float(transform["corruption_prompt_overlap"])
                < float(transform["control_prompt_overlap"])
            )

    per_prompt_minimum = min(
        prompt_axis_counts[axis].get(prompt, 0)
        for axis in AXES
        for prompt in expected_prompts
    )
    record_hash = canonical_sha256(list(records))
    rebuilt_hash = canonical_sha256(list(rebuilt_records))
    checks = {
        "validation_id_leaks_zero": len(validation_leaks) == 0,
        "all_referenced_ids_are_train_ids": len(unknown_ids) == 0,
        "all_axes_present": set(axis_counts) == set(AXES),
        "all_train_prompts_present_in_each_axis": all(
            set(prompt_axis_counts[axis]) == expected_prompts for axis in AXES
        ),
        "each_axis_each_prompt_at_least_50": per_prompt_minimum >= 50,
        "organization_character_and_sentence_preservation_100pct": (
            organization_total > 0 and organization_exact == organization_total
        ),
        "expression_lexical_core_preservation_100pct": (
            expression_total > 0 and expression_core_exact == expression_total
        ),
        "expression_length_delta_at_most_2pct_100pct": (
            expression_total > 0 and expression_length_ok == expression_total
        ),
        "content_prompt_relation_rules_100pct": (
            content_total > 0 and content_prompt_rules == content_total
        ),
        "content_length_ratio_0.8_to_1.2_at_least_95pct": (
            content_total > 0 and content_length_ok / content_total >= 0.95
        ),
        "content_corruption_overlap_lower_at_least_55pct": (
            content_total > 0
            and content_overlap_better / content_total >= 0.55
        ),
        "deterministic_rebuild_sha256_match": record_hash == rebuilt_hash,
    }
    return {
        "code_version": CODE_VERSION,
        "records": len(records),
        "axis_counts": dict(sorted(axis_counts.items())),
        "prompt_axis_counts": {
            axis: dict(sorted(counter.items()))
            for axis, counter in sorted(prompt_axis_counts.items())
        },
        "validation_leak_count": len(validation_leaks),
        "unknown_id_count": len(unknown_ids),
        "organization": {
            "total": organization_total,
            "exact_preservation": organization_exact,
        },
        "expression": {
            "total": expression_total,
            "lexical_core_exact": expression_core_exact,
            "length_delta_within_2pct": expression_length_ok,
        },
        "content": {
            "total": content_total,
            "prompt_relation_rules": content_prompt_rules,
            "both_length_ratios_within_range": content_length_ok,
            "corruption_overlap_lower_than_control": content_overlap_better,
            "corruption_overlap_lower_rate": (
                content_overlap_better / max(1, content_total)
            ),
        },
        "canonical_records_sha256": record_hash,
        "canonical_rebuild_sha256": rebuilt_hash,
        "checks": checks,
        "passed": all(checks.values()),
        "verdict": (
            "J28_CORRUPTION_DATA_PILOT_PASS"
            if all(checks.values())
            else "J28_CORRUPTION_DATA_PILOT_FAIL"
        ),
        "claim_boundary": (
            "This verdict audits deterministic train-only corruption structure. "
            "It does not establish scorer or held-out-prompt improvement."
        ),
    }


def generate_command(args: argparse.Namespace) -> None:
    train_rows = load_rows(args.train_data, EXPECTED_TRAIN_SHA256)
    validation_ids = load_ids(
        args.validation_data, EXPECTED_VALIDATION_SHA256
    )
    records = build_records(train_rows, args.seed)
    rebuilt = build_records(train_rows, args.seed)
    audit = audit_records(records, train_rows, validation_ids, rebuilt)
    atomic_jsonl_dump(records, args.output)
    audit["input"] = {
        "train_data": str(Path(args.train_data).resolve()),
        "train_sha256": EXPECTED_TRAIN_SHA256,
        "validation_used_for_generation": False,
        "validation_used_only_for_id_leak_audit": True,
        "validation_sha256": EXPECTED_VALIDATION_SHA256,
        "seed": args.seed,
        "score_floor": SCORE_FLOOR,
    }
    audit["output"] = {
        "pairs_jsonl": str(Path(args.output).resolve()),
        "pairs_jsonl_sha256": sha256_file(args.output),
        "pairs_jsonl_bytes": Path(args.output).stat().st_size,
    }
    atomic_json_dump(audit, args.audit)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "records": audit["records"],
                "axis_counts": audit["axis_counts"],
                "content": audit["content"],
                "checks": audit["checks"],
                "passed": audit["passed"],
                "verdict": audit["verdict"],
                "output": audit["output"],
                "audit": str(Path(args.audit).resolve()),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def audit_command(args: argparse.Namespace) -> None:
    train_rows = load_rows(args.train_data, EXPECTED_TRAIN_SHA256)
    validation_ids = load_ids(
        args.validation_data, EXPECTED_VALIDATION_SHA256
    )
    records = read_jsonl(args.input)
    rebuilt = build_records(train_rows, args.seed)
    audit = audit_records(records, train_rows, validation_ids, rebuilt)
    audit["input_pairs_sha256"] = sha256_file(args.input)
    if args.output:
        atomic_json_dump(audit, args.output)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


def self_test_command(_: argparse.Namespace) -> None:
    essay = (
        "첫째 문장입니다. 둘째 근거 문장입니다. 셋째 설명 문장입니다. "
        "넷째 보충 문장입니다. 마지막 결론입니다."
    )
    organization = organization_corruption(essay, "A", SEED)
    expression = expression_corruption(
        essay + " 문장을 더 쓰고, 표현을 점검합니다.", "A", SEED
    )
    assert organization is not None
    assert expression is not None
    assert collections.Counter(organization[0]) == collections.Counter(essay)
    assert "".join(CORE_PATTERN.findall(expression[0])) == "".join(
        CORE_PATTERN.findall(
            essay + " 문장을 더 쓰고, 표현을 점검합니다."
        )
    )
    rows = []
    for prompt_num in ("Q1", "Q2"):
        for index in range(2):
            rows.append(
                {
                    "id": f"{prompt_num}-{index}",
                    "document_id": f"D-{prompt_num}-{index}",
                    "prompt_num": prompt_num,
                    "prompt": f"{prompt_num} 주제에 대한 의견을 쓰시오.",
                    "essay": essay + f" {prompt_num} 관련 내용입니다.",
                    "score": {
                        "content": 4.0,
                        "organization": 4.0,
                        "expression": 4.0,
                    },
                }
            )
    first = build_records(rows, SEED)
    second = build_records(rows, SEED)
    assert canonical_sha256(first) == canonical_sha256(second)
    assert {row["axis"] for row in first} == set(AXES)
    print(f"[SELF-TEST] {CODE_VERSION} PASS records={len(first)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--train-data", default="glim_j_train.jsonl")
    generate.add_argument(
        "--validation-data", default="glim_j_validation.jsonl"
    )
    generate.add_argument(
        "--output",
        default=".codex_tmp/GLIM_J_28_RESULTS/glim_j_28_corruption_pairs.jsonl",
    )
    generate.add_argument(
        "--audit",
        default=".codex_tmp/GLIM_J_28_RESULTS/glim_j_28_corruption_data_audit.json",
    )
    generate.add_argument("--seed", type=int, default=SEED)
    generate.set_defaults(function=generate_command)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--input", required=True)
    audit.add_argument("--train-data", default="glim_j_train.jsonl")
    audit.add_argument(
        "--validation-data", default="glim_j_validation.jsonl"
    )
    audit.add_argument("--output")
    audit.add_argument("--seed", type=int, default=SEED)
    audit.set_defaults(function=audit_command)

    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
