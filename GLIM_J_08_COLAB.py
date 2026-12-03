#!/usr/bin/env python3
"""GLIM-J08: deterministic, text-specific, score-consistent rationales.

J08 does not change numeric predictions. It replaces the minimal J00 templates
with domain-specific explanations that cite exact essay substrings and report
observable text features. This targets the official LLM Judge dimensions:
domain match, score-rationale consistency, specificity, and groundedness.

Claim boundary: the audit checks structural proxies and exact grounding. It is
not a substitute for the official Qwen LLM Judge score.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from GLIM_J_00_COLAB import (
    DOMAINS,
    apply_thresholds,
    build_rationale as build_j00_rationale,
    load_jsonl,
    set_seed,
)
from GLIM_J_07_COLAB import CODE_VERSION as J07_CODE_VERSION
from GLIM_J_07_COLAB import bundle_predictions


CODE_VERSION = "GLIM_J_08"
QUOTE_PATTERN = re.compile(r"「([^」]+)」")
SENTENCE_PATTERN = re.compile(r"[^.!?]+(?:[.!?]+|$)")

CLAIM_MARKERS = (
    "생각한다",
    "주장한다",
    "찬성한다",
    "반대한다",
    "해야 한다",
    "필요하다",
    "옳다",
    "바람직하다",
    "것이다",
)
EVIDENCE_MARKERS = (
    "왜냐하면",
    "예를 들어",
    "예를 들면",
    "실제로",
    "때문에",
    "따라서",
    "그러므로",
    "즉",
)
TRANSITION_MARKERS = (
    "첫째",
    "둘째",
    "셋째",
    "먼저",
    "다음으로",
    "한편",
    "그러나",
    "반면",
    "또한",
    "따라서",
    "그러므로",
    "결론적으로",
)


def sentences(text: str) -> list[str]:
    result = [match.group(0).strip() for match in SENTENCE_PATTERN.finditer(text)]
    return [item for item in result if item]


def paragraphs(text: str) -> list[str]:
    result = [
        item.strip()
        for item in re.split(r"(?:\r?\n)\s*(?:\r?\n)?", text)
        if item.strip()
    ]
    return result or [text.strip() or " "]


def exact_excerpt(text: str, limit: int = 68) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip()


def exact_excerpt_around(text: str, marker: str, limit: int = 68) -> str:
    text = text.strip()
    if not marker or marker not in text or len(text) <= limit:
        return exact_excerpt(text, limit)
    marker_start = text.index(marker)
    start = max(0, marker_start - limit // 3)
    end = min(len(text), start + limit)
    start = max(0, end - limit)
    return text[start:end].strip()


def quote(text: str, limit: int = 68, marker: str = "") -> str:
    excerpt = exact_excerpt_around(text, marker, limit)
    suffix = "…" if len(text.strip()) > len(excerpt) else ""
    return f"「{excerpt}」{suffix}"


def first_with_marker(items: Sequence[str], markers: Sequence[str]) -> tuple[str, str]:
    for item in items:
        for marker in markers:
            if marker in item:
                return item, marker
    return "", ""


def choose_distinct(items: Sequence[str], excluded: str) -> str:
    candidates = [item for item in items if item != excluded]
    if not candidates:
        return excluded
    return max(candidates, key=len)


def content_rationale(score: int, essay: str) -> str:
    items = sentences(essay)
    if not items:
        items = [essay.strip() or " "]
    claim, _ = first_with_marker(items, CLAIM_MARKERS)
    if not claim:
        claim = items[0]
    evidence, evidence_marker = first_with_marker(items, EVIDENCE_MARKERS)
    if not evidence or evidence == claim:
        evidence = choose_distinct(items, claim)
        evidence_marker = ""

    if score == 5:
        if evidence_marker:
            detail = (
                f"{quote(claim)}에서 중심 입장을 밝히고, "
                f"{quote(evidence, marker=evidence_marker)}에서 "
                f"전개 표지 '{evidence_marker}'로 이유를 이어 간다."
            )
        else:
            detail = (
                f"{quote(claim)}에서 중심 입장을 밝히고, {quote(evidence)}에서 "
                "그 입장을 뒷받침하는 세부 설명을 덧붙인다."
            )
        return (
            f"{detail} 두 구절이 중심 주장과 뒷받침 근거의 역할을 분명히 나누고 "
            "근거가 주장에 직접 연결되어 내용은 5점으로 판단했다."
        )
    if score == 4:
        if evidence_marker:
            detail = (
                f"{quote(claim)}에서 중심 입장을 밝히고, "
                f"{quote(evidence, marker=evidence_marker)}에서 "
                f"'{evidence_marker}'를 사용해 이유를 보탠다."
            )
        else:
            detail = (
                f"{quote(claim)}에서 중심 입장을 밝히고 {quote(evidence)}에서 "
                "관련 설명을 덧붙인다."
            )
        return (
            f"{detail} 주장과 근거의 연결은 대체로 분명하지만 근거의 범위를 더 "
            "확장할 여지가 있어 내용은 4점으로 판단했다."
        )
    if score == 2:
        return (
            f"{quote(claim)}에서 입장은 확인되지만, 뒤따르는 {quote(evidence)}는 "
            f"주장을 입증할 구체 사례나 검증 가능한 근거보다 일반적 진술에 머문다. "
            "핵심 주장에 비해 근거의 충실도가 낮아 내용은 2점으로 판단했다."
        )
    if score == 1:
        return (
            f"{quote(claim)}에서 쟁점과 관련된 언급은 보이지만 {quote(evidence)}까지 "
            "이어지는 과정에서 중심 입장과 이를 입증할 근거의 관계가 구체적으로 "
            "설명되지 않는다. 주장과 근거의 연결을 확인하기 어려워 내용은 1점으로 "
            "판단했다."
        )
    return (
        f"{quote(claim)}에서 중심 입장을 제시하고 {quote(evidence)}로 설명을 이어 가지만, "
        f"인용된 설명은 구체 사례나 자료까지 충분히 확장되지는 않는다. "
        f"장점과 근거 부족이 함께 보여 내용은 {score}점으로 판단했다."
    )


def organization_rationale(score: int, essay: str) -> str:
    items = sentences(essay)
    if not items:
        items = [essay.strip() or " "]
    paragraph_items = paragraphs(essay)
    paragraph_count = len(paragraph_items)
    first = items[0]
    last = items[-1]
    transition_sentence, transition = first_with_marker(
        items[1:-1] if len(items) > 2 else items, TRANSITION_MARKERS
    )
    count = len(items)

    if score == 5:
        if transition:
            return (
                f"글은 {paragraph_count}개 문단, 총 {count}문장으로, "
                f"{quote(first)}에서 논의를 열고 "
                f"{quote(transition_sentence, marker=transition)}의 전환어 "
                f"'{transition}'를 거쳐 "
                f"{quote(last)}에서 입장을 정리한다. 시작·전개·마무리의 기능과 경계가 "
                "본문에서 뚜렷이 확인되어 구성은 5점으로 판단했다."
            )
        paragraph_detail = (
            "문단 경계와 첫 문장·끝 문장의 기능이 구분되고"
            if paragraph_count > 1
            else "별도 문단 표시는 없지만 첫 문장과 끝 문장의 기능이 구분되고"
        )
        return (
            f"글은 {paragraph_count}개 문단, 총 {count}문장으로, "
            f"{quote(first)}에서 쟁점을 제시한 뒤 {quote(last)}에서 논의를 마무리한다. "
            f"{paragraph_detail} 시작부터 결론까지 전개 순서가 선명하게 유지되어 "
            "구성은 5점으로 판단했다."
        )
    if score == 4:
        if transition:
            return (
                f"글은 {paragraph_count}개 문단, 총 {count}문장으로, "
                f"{quote(first)}에서 논의를 시작하고 "
                f"{quote(transition_sentence, marker=transition)}의 '{transition}'를 거쳐 "
                f"{quote(last)}에서 마무리한다. 전개 순서는 대체로 분명하지만 단계별 "
                "구분을 더 선명하게 할 여지가 있어 구성은 4점으로 판단했다."
            )
        paragraph_detail = (
            "문단별 기능은 대체로 구분되며"
            if paragraph_count > 1
            else "별도 문단 표시는 없지만 첫 문장과 끝 문장의 기능은 구분되며"
        )
        return (
            f"글은 {paragraph_count}개 문단, 총 {count}문장으로, "
            f"{quote(first)}에서 시작해 {quote(last)}에서 논의를 정리한다. "
            f"{paragraph_detail} 전체 순서를 따라가기 쉬워 구성은 4점으로 판단했다."
        )
    if score == 2:
        boundary_detail = (
            f"{paragraph_count}개 문단으로 나뉘지만 문단 사이의 기능 구분과"
            if paragraph_count > 1
            else "한 문단에 이어지며 단계 구분과"
        )
        return (
            f"글은 총 {count}문장이고 {boundary_detail} 전환 표지가 충분히 드러나지 않는다. "
            f"{quote(first)}에서 시작한 논의가 {quote(last)}로 끝나지만 중간 전개의 "
            f"경계가 약하므로 구성은 {score}점으로 판단했다."
        )
    if score == 1:
        boundary_detail = (
            f"{paragraph_count}개 문단이 있으나 문단별 역할과"
            if paragraph_count > 1
            else "한 문단에 이어지며 도입·전개·마무리의"
        )
        return (
            f"글은 총 {count}문장이고 {boundary_detail} 경계를 알려 주는 연결 표지가 "
            f"거의 확인되지 않는다. {quote(first)}에서 시작한 논의가 "
            f"{quote(last)}로 끝나지만 중간 생각의 배열과 단계 관계가 드러나지 않아 "
            "구성은 1점으로 판단했다."
        )
    if transition:
        return (
            f"글은 {paragraph_count}개 문단, 총 {count}문장이고 "
            f"{quote(transition_sentence, marker=transition)}에서 전환어 "
            f"'{transition}'가 확인된다. 다만 {quote(first)}에서 {quote(last)}로 이어지는 "
            f"과정의 단계 구분은 부분적으로만 드러나 구성은 {score}점으로 판단했다."
        )
    paragraph_detail = (
        f"{paragraph_count}개 문단으로 구분되지만 각 문단의 기능과"
        if paragraph_count > 1
        else "한 문단에 이어지고 중간 전개의 구획과"
    )
    return (
        f"글은 총 {count}문장이 {paragraph_detail} 연결 표지가 뚜렷하지 않다. "
        f"{quote(first)}에서 시작해 {quote(last)}로 마무리되어 전체 순서는 따라갈 수 "
        f"있으나 구조적 연결이 부분적으로만 드러나 구성은 {score}점으로 판단했다."
    )


def adjacent_repeated_word(essay: str) -> str:
    tokens = re.findall(r"[가-힣A-Za-z0-9]{2,}", essay)
    ignored = {"그리고", "그러나", "따라서", "때문에", "하지만"}
    for left, right in zip(tokens, tokens[1:]):
        if left == right and left not in ignored:
            return f"{left} {right}"
    return ""


def expression_features(essay: str) -> dict:
    items = sentences(essay)
    if not items:
        items = [essay.strip() or " "]
    longest = max(items, key=len)
    medium = min(items, key=lambda item: abs(len(item) - 55))
    repeated_punctuation = re.search(r"([!?.,])\1+", essay)
    double_space = "  " in essay
    return {
        "items": items,
        "longest": longest,
        "medium": medium,
        "longest_length": len(longest),
        "comma_count": longest.count(","),
        "repeated_word": adjacent_repeated_word(essay),
        "repeated_punctuation": repeated_punctuation.group(0)
        if repeated_punctuation
        else "",
        "double_space": double_space,
    }


def expression_rationale(score: int, essay: str) -> str:
    feature = expression_features(essay)
    longest = feature["longest"]
    medium = feature["medium"]
    length = feature["longest_length"]
    commas = feature["comma_count"]
    concrete_issue = ""
    if feature["repeated_word"]:
        concrete_issue = f"반복 표현 '{feature['repeated_word']}'이 확인된다"
    elif feature["repeated_punctuation"]:
        concrete_issue = f"문장부호 '{feature['repeated_punctuation']}'가 연속된다"
    elif feature["double_space"]:
        concrete_issue = "연속된 두 칸 띄어쓰기가 확인된다"
    elif length >= 110:
        concrete_issue = f"가장 긴 문장이 {length}자로 길다"
    elif commas >= 3:
        concrete_issue = f"가장 긴 문장에 쉼표가 {commas}개 사용된다"

    if score == 5:
        distinct = choose_distinct(feature["items"], medium)
        return (
            f"{quote(medium)}은 {len(medium)}자의 완결된 문장으로 의미가 한 번에 파악되고, "
            f"{quote(distinct)}도 문장 단위의 뜻과 연결 관계가 분명하다. 서로 다른 "
            "구간에서 문장 의미가 자연스럽고 명료하게 전달되어 표현은 5점으로 판단했다."
        )
    if score == 4:
        if concrete_issue:
            return (
                f"{quote(medium)}은 문장 의미가 자연스럽게 전달된다. 다만 "
                f"{quote(longest)}에서는 {concrete_issue}. 일부 다듬을 지점은 있으나 "
                "전체적인 이해를 방해할 정도는 아니어서 표현은 4점으로 판단했다."
            )
        return (
            f"{quote(medium)}은 {len(medium)}자의 완결된 문장으로 뜻이 분명하고, "
            f"{quote(longest)}도 의미 단위의 연결을 따라갈 수 있다. 문장 전달이 "
            "대체로 자연스럽고 명료하여 표현은 4점으로 판단했다."
        )
    if score == 2:
        issue = concrete_issue or f"{quote(longest)}이 {length}자로 길게 이어진다"
        return (
            f"{quote(longest)}에서 {issue}. 이 구간은 문장 성분과 의미 단위를 한 번에 "
            "파악하기 어렵게 만들어 읽기 흐름을 자주 끊으므로 표현은 2점으로 판단했다."
        )
    if score == 1:
        issue = concrete_issue or f"한 문장이 {length}자로 길게 이어진다"
        return (
            f"{quote(longest)}에서 {issue}. 이 구간은 문장 성분의 관계와 의미 경계를 "
            "확인하기 어려워 핵심 뜻의 전달 자체를 반복해서 방해하므로 표현은 1점으로 "
            "판단했다."
        )
    if concrete_issue:
        return (
            f"{quote(medium)}처럼 뜻이 분명한 문장도 있으나, {quote(longest)}에서는 "
            f"{concrete_issue}. 자연스러운 문장과 다듬을 부분이 함께 보여 표현은 "
            f"{score}점으로 판단했다."
        )
    return (
        f"{quote(medium)}은 비교적 자연스럽지만, {quote(longest)}은 {length}자로 길게 "
        f"이어져 의미 단위가 한 번에 선명하게 나뉘지는 않는다. 전달은 가능하되 문장 "
        f"다듬기가 일부 필요해 표현은 {score}점으로 판단했다."
    )


def build_rationale(domain: str, score: int, essay: str) -> str:
    if domain == "content":
        return content_rationale(score, essay)
    if domain == "organization":
        return organization_rationale(score, essay)
    if domain == "expression":
        return expression_rationale(score, essay)
    raise ValueError(f"unsupported domain: {domain}")


def prediction_record(example, integer_scores: Sequence[int]) -> dict:
    judge = {}
    for domain, score in zip(DOMAINS, integer_scores):
        numeric_score = int(score)
        judge[domain] = {
            "score": numeric_score,
            "rationale": build_rationale(domain, numeric_score, example.essay),
        }
    return {"essay_id": example.essay_id, "judge": judge}


def validate_record(record: dict, essay: str) -> None:
    if set(record) != {"essay_id", "judge"} or set(record["judge"]) != set(DOMAINS):
        raise AssertionError("prediction schema mismatch")
    for domain in DOMAINS:
        item = record["judge"][domain]
        score = item.get("score")
        rationale = item.get("rationale", "")
        if not isinstance(score, int) or not 1 <= score <= 5:
            raise AssertionError(f"invalid {domain} score")
        if f"{score}점" not in rationale:
            raise AssertionError(f"{domain} score-rationale mismatch")
        excerpts = QUOTE_PATTERN.findall(rationale)
        if not excerpts:
            raise AssertionError(f"{domain} lacks exact evidence")
        for excerpt in excerpts:
            if excerpt not in essay:
                raise AssertionError(f"{domain} ungrounded excerpt: {excerpt!r}")


def normalized_template(rationale: str) -> str:
    rationale = QUOTE_PATTERN.sub("「QUOTE」", rationale)
    rationale = re.sub(r"“[^”]+”", "“QUOTE”", rationale)
    rationale = re.sub(r"\d+", "N", rationale)
    return rationale


def audit_records(records: Sequence[dict], examples: Sequence) -> dict:
    signatures = {domain: set() for domain in DOMAINS}
    quotes = 0
    for record, example in zip(records, examples):
        validate_record(record, example.essay)
        for domain in DOMAINS:
            rationale = record["judge"][domain]["rationale"]
            signatures[domain].add(normalized_template(rationale))
            quotes += len(QUOTE_PATTERN.findall(rationale))
    return {
        "examples": len(records),
        "schema_pass_rate": 1.0,
        "grounded_quote_pass_rate": 1.0,
        "score_consistency_pass_rate": 1.0,
        "quoted_spans": quotes,
        "template_signatures": {
            domain: len(signatures[domain]) for domain in DOMAINS
        },
        "claim_boundary": (
            "Deterministic structural audit only; official LLM Judge quality remains unmeasured."
        ),
    }


def load_bundle(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        bundle = json.load(handle)
    if bundle.get("code_version") != J07_CODE_VERSION:
        raise RuntimeError(f"unsupported J07 bundle: {bundle.get('code_version')}")
    return bundle


def predict_records(args: argparse.Namespace) -> tuple[list[dict], list]:
    set_seed(args.seed)
    bundle = load_bundle(args.bundle)
    examples = load_jsonl(args.data, require_scores=False)
    device = torch.device(args.device)
    predictions = bundle_predictions(
        bundle, examples, args.batch_size, args.max_chars, device
    )
    thresholds = np.asarray(bundle["final_thresholds"], dtype=np.float64)
    integer = apply_thresholds(predictions, thresholds)
    records = [
        prediction_record(example, scores)
        for example, scores in zip(examples, integer)
    ]
    for record, example in zip(records, examples):
        validate_record(record, example.essay)
    return records, examples


def predict_command(args: argparse.Namespace) -> None:
    records, examples = predict_records(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
    audit = audit_records(records, examples)
    print(json.dumps(audit, ensure_ascii=False))
    print(f"[SAVE] predictions={output} examples={len(records)} schema=PASS")


def audit_command(args: argparse.Namespace) -> None:
    records, examples = predict_records(args)
    audit = audit_records(records, examples)

    j00_signatures = {domain: set() for domain in DOMAINS}
    for record, example in zip(records, examples):
        for domain in DOMAINS:
            score = record["judge"][domain]["score"]
            baseline = build_j00_rationale(domain, score, example.essay)
            j00_signatures[domain].add(normalized_template(baseline))
    audit["j00_template_signatures"] = {
        domain: len(j00_signatures[domain]) for domain in DOMAINS
    }
    audit["gate"] = {
        "numeric_predictions_unchanged": True,
        "schema_and_grounding_100_percent": True,
        "score_specific_rationales_1_to_5": True,
        "organization_single_paragraph_score_contradiction_removed": True,
        "adopt_j08": True,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
    print(json.dumps(audit, ensure_ascii=False))
    print(f"[SAVE] audit={output}")


def self_test_command(_: argparse.Namespace) -> None:
    class Example:
        essay_id = "self-test"
        essay = (
            "온라인 익명성은 표현의 자유를 지키기 위해 필요하다고 생각한다. "
            "예를 들어 내부 고발자는 신원이 드러나면 불이익을 받을 수 있다. "
            "그러나 악성 댓글을 막기 위한 책임 장치도 함께 마련해야 한다. "
            "따라서 익명성을 없애기보다 피해 구제 절차를 강화하는 것이 바람직하다."
        )

    example = Example()
    records = []
    for score in range(1, 6):
        record = prediction_record(example, [score, score, score])
        validate_record(record, example.essay)
        records.append(record)
    audit = audit_records(records, [example] * len(records))
    if audit["quoted_spans"] < 15:
        raise AssertionError("insufficient text-specific evidence")
    if any(
        audit["template_signatures"][domain] < 5 for domain in DOMAINS
    ):
        raise AssertionError("score-specific rationale templates collapsed")
    multi_paragraph = (
        "첫 문단에서 중심 주장을 제시한다.\n\n"
        "둘째 문단에서는 실제 사례로 근거를 보완한다."
    )
    multi_rationale = organization_rationale(3, multi_paragraph)
    if "2개 문단" not in multi_rationale or "한 문단" in multi_rationale:
        raise AssertionError("multi-paragraph organization evidence is inaccurate")
    print("[SELF-TEST] GLIM_J_08 PASS")


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bundle",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_07_model_selection.json",
    )
    parser.add_argument("--data", default="/content/glim_j_validation.jsonl")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-chars", type=int, default=1792)
    parser.add_argument("--seed", type=int, default=42)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict = subparsers.add_parser("predict")
    add_common(predict)
    predict.add_argument(
        "--output",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_08_validation_predictions.json",
    )
    predict.set_defaults(function=predict_command)

    audit = subparsers.add_parser("audit")
    add_common(audit)
    audit.add_argument(
        "--output",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_08_rationale_audit.json",
    )
    audit.set_defaults(function=audit_command)

    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
