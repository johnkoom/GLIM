#!/usr/bin/env python3
"""GLIM3 102D: frozen natural-context binding diagnostic.

No parameter is trained or changed.  The diagnostic compares the frozen 101
baseline, the CE-only static 102 read, and the CE-only query-conditioned 102C
read on naturally occurring validation-corpus continuations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp


CODE_VERSION = "GLIM3_102D_FROZEN_NATURAL_BINDING_DIAGNOSTIC_LOCAL"
DEFAULT_ANCHOR = "glim3_101_100m_ep1_final.pt"
DEFAULT_BRANCH = "glim3_102c_query_read_branch.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_102d_natural_binding_results.json"

SEED = 102_6101
VAL_START = 45_000_000
VAL_END = 50_000_000
CONTEXT_CHARS = 128
MAX_SOURCE_SENTENCE = 260
MAX_REMENTION_DISTANCE = 220
MAX_ENTITY_CHARS = 8
ENTITY_CASES_PER_ROLE = 128
PRONOUN_CASES_PER_ROLE = 64
BATCH_SIZE = 8
BOOTSTRAP_SAMPLES = 2_000

ACCURACY_GAIN_GATE = 0.03
ROLE_NON_REGRESSION = 0.02
OBJECT_SKEW_MARGIN = 0.02
OBJECT_GATE_CEILING = 0.25
GATE_SEPARATION_CEILING = 0.02

HANGUL_RANGE = "가-힣"
# Match the frozen 102C router exactly.  It only commits 이/가 and 을/를
# when the following character is one of its registered boundaries.
SUBJECT_PARTICLES = exp.SUBJECT_PARTICLES
OBJECT_PARTICLES = exp.OBJECT_PARTICLES
PARTICLES = SUBJECT_PARTICLES + OBJECT_PARTICLES
BOUNDARY_CLASS = re.escape("".join(exp.BOUNDARY_CHARACTERS))
MENTION_RE = re.compile(
    rf"(?<![{HANGUL_RANGE}])([{HANGUL_RANGE}]{{2,{MAX_ENTITY_CHARS}}}?)"
    rf"({'|'.join(PARTICLES)})(?=[{BOUNDARY_CLASS}])"
)
SENTENCE_RE = re.compile(rf"[^.!?\n]{{20,{MAX_SOURCE_SENTENCE}}}[.!?]")
PRONOUN_RE = re.compile(r"(?<![가-힣])(그녀는|그녀가|그녀를|그는|그가|그를)(?=[^가-힣]|$)")
PRONOUN_ALTERNATIVE = {
    "그는": ("그를", "S"),
    "그가": ("그를", "S"),
    "그를": ("그는", "O"),
    "그녀는": ("그녀를", "S"),
    "그녀가": ("그녀를", "S"),
    "그녀를": ("그녀는", "O"),
}
ENTITY_STOP = {
    "것",
    "경우",
    "사람",
    "자신",
    "우리",
    "그들",
    "이들",
    "때문",
    "동안",
    "통해",
    "대해",
    "위해",
    "중에",
    "다음",
    "이것",
    "그것",
}
ENTITY_BAD_ENDINGS = ("하", "되", "있", "없", "않", "같", "싶", "에", "도")


@dataclass(frozen=True)
class NaturalCase:
    kind: str
    role: str
    context: str
    actual: str
    distractor: str
    source: str
    target_offset: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def module_state_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def load_validation_text(corpus_path: Path) -> str:
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    print(f"[102D-DATA] reading first {VAL_END:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as corpus_file:
        text = corpus_file.read(VAL_END)
    if len(text) < VAL_END:
        raise RuntimeError(f"corpus too short: {len(text):,} < {VAL_END:,}")
    return text[VAL_START:VAL_END]


def valid_entity(entity: str) -> bool:
    return (
        2 <= len(entity) <= MAX_ENTITY_CHARS
        and entity not in ENTITY_STOP
        and not entity.endswith(ENTITY_BAD_ENDINGS)
        and all("가" <= character <= "힣" for character in entity)
    )


def mention_role(particle: str) -> str:
    return "S" if particle in SUBJECT_PARTICLES else "O"


def find_exact_word(text: str, entity: str):
    suffixes = "은|는|이|가|을|를|의|도|에게|한테|에서|으로|로|와|과"
    return re.search(
        rf"(?<![{HANGUL_RANGE}]){re.escape(entity)}(?=(?:{suffixes})|[^{HANGUL_RANGE}]|$)",
        text,
    )


def extract_entity_cases(text: str, seed: int) -> tuple[list[NaturalCase], dict[str, Any]]:
    mention_counts: dict[str, int] = {}
    for match in MENTION_RE.finditer(text):
        entity = match.group(1)
        if valid_entity(entity):
            mention_counts[entity] = mention_counts.get(entity, 0) + 1

    candidates: list[NaturalCase] = []
    seen_targets: set[tuple[int, str, str]] = set()
    rejected = {"no_pair": 0, "bad_entity": 0, "distance": 0, "duplicate": 0}
    for sentence_match in SENTENCE_RE.finditer(text):
        sentence = sentence_match.group(0)
        mentions = []
        for match in MENTION_RE.finditer(sentence):
            entity = match.group(1)
            if not valid_entity(entity) or mention_counts.get(entity, 0) < 2:
                continue
            mentions.append(
                (
                    entity,
                    mention_role(match.group(2)),
                    sentence_match.start() + match.start(1),
                )
            )
        subjects = [mention for mention in mentions if mention[1] == "S"]
        objects = [mention for mention in mentions if mention[1] == "O"]
        if not subjects or not objects:
            rejected["no_pair"] += 1
            continue

        tail_start = sentence_match.end()
        tail = text[tail_start : min(len(text), tail_start + MAX_REMENTION_DISTANCE)]
        accepted = False
        for subject in subjects[:3]:
            for object_state in objects[:3]:
                subject_text, _, subject_position = subject
                object_text, _, object_position = object_state
                if (
                    subject_text == object_text
                    or subject_text in object_text
                    or object_text in subject_text
                ):
                    rejected["bad_entity"] += 1
                    continue
                found = []
                for entity, role, source_position in (subject, object_state):
                    match = find_exact_word(tail, entity)
                    if match is not None:
                        found.append((match.start(), entity, role, source_position))
                if not found:
                    continue
                relative, actual, role, source_position = min(found)
                distractor = object_text if role == "S" else subject_text
                target = tail_start + relative
                earliest_source = min(subject_position, object_position)
                if target - earliest_source > CONTEXT_CHARS - 4 or target - source_position > CONTEXT_CHARS:
                    rejected["distance"] += 1
                    continue
                context_start = target - CONTEXT_CHARS
                if context_start < 0:
                    continue
                key = (target, actual, distractor)
                if key in seen_targets:
                    rejected["duplicate"] += 1
                    continue
                seen_targets.add(key)
                candidates.append(
                    NaturalCase(
                        kind="entity_remention",
                        role=role,
                        context=text[context_start:target],
                        actual=actual,
                        distractor=distractor,
                        source=sentence[-160:],
                        target_offset=VAL_START + target,
                    )
                )
                accepted = True
                break
            if accepted:
                break

    rng = random.Random(seed)
    selected = []
    available = {}
    for role in ("S", "O"):
        role_cases = [case for case in candidates if case.role == role]
        rng.shuffle(role_cases)
        available[role] = len(role_cases)
        if len(role_cases) < ENTITY_CASES_PER_ROLE:
            raise RuntimeError(f"only {len(role_cases)} natural {role} remention cases")
        selected.extend(role_cases[:ENTITY_CASES_PER_ROLE])
    rng.shuffle(selected)
    return selected, {"available": available, "rejected": rejected}


def extract_pronoun_cases(text: str, seed: int) -> tuple[list[NaturalCase], dict[str, int]]:
    candidates: list[NaturalCase] = []
    seen_targets: set[int] = set()
    for sentence_match in SENTENCE_RE.finditer(text):
        sentence = sentence_match.group(0)
        roles = {mention_role(match.group(2)) for match in MENTION_RE.finditer(sentence)}
        if roles != {"S", "O"}:
            continue
        tail_start = sentence_match.end()
        tail = text[tail_start : min(len(text), tail_start + MAX_REMENTION_DISTANCE)]
        pronoun_match = PRONOUN_RE.search(tail)
        if pronoun_match is None:
            continue
        actual = pronoun_match.group(1)
        distractor, role = PRONOUN_ALTERNATIVE[actual]
        target = tail_start + pronoun_match.start(1)
        if target - sentence_match.start() > CONTEXT_CHARS - 4 or target in seen_targets:
            continue
        context_start = target - CONTEXT_CHARS
        if context_start < 0:
            continue
        seen_targets.add(target)
        candidates.append(
            NaturalCase(
                kind="pronoun_role",
                role=role,
                context=text[context_start:target],
                actual=actual,
                distractor=distractor,
                source=sentence[-160:],
                target_offset=VAL_START + target,
            )
        )

    rng = random.Random(seed)
    selected = []
    available = {}
    for role in ("S", "O"):
        role_cases = [case for case in candidates if case.role == role]
        rng.shuffle(role_cases)
        available[role] = len(role_cases)
        count = min(PRONOUN_CASES_PER_ROLE, len(role_cases))
        selected.extend(role_cases[:count])
    rng.shuffle(selected)
    return selected, available


def verify_extractor() -> dict[str, Any]:
    synthetic = (
        "철수가 영희를 도왔다. 잠시 뒤 철수는 다시 말했다. "
        "민수가 지수를 불렀다. 잠시 뒤 지수는 대답했다. "
        "준호가 수진을 칭찬했다. 그러자 그는 웃었다."
    )
    old_count = globals()["ENTITY_CASES_PER_ROLE"]
    # Direct structural checks avoid changing registered sample counts.
    mentions = [(match.group(1), mention_role(match.group(2))) for match in MENTION_RE.finditer(synthetic)]
    if ("철수", "S") not in mentions or ("영희", "O") not in mentions:
        raise AssertionError("synthetic S/O mentions were not parsed")
    if find_exact_word(" 잠시 뒤 철수는", "철수") is None:
        raise AssertionError("synthetic exact remention was not found")
    if PRONOUN_RE.search(" 그러자 그는 웃었다") is None:
        raise AssertionError("synthetic pronoun was not found")
    return {"mentions": mentions, "registered_entity_cases_per_role": old_count, "passed": True}


def ids_for_text(text: str, char_to_id: dict[str, int]) -> list[int]:
    return [char_to_id.get(character, 0) for character in text]


@torch.no_grad()
def score_natural_cases(
    model,
    control,
    candidate,
    cache,
    cases: list[NaturalCase],
    char_to_id: dict[str, int],
    device: torch.device,
    batch_size: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    model.eval()
    control.eval()
    candidate.eval()
    for offset in range(0, len(cases), batch_size):
        batch_cases = cases[offset : offset + batch_size]
        variants = []
        lengths = []
        for case in batch_cases:
            if len(case.context) != CONTEXT_CHARS:
                raise AssertionError("natural case context length changed")
            for completion in (case.actual, case.distractor):
                variants.append(case.context + completion)
                lengths.append(len(completion))
        maximum = max(len(text) for text in variants)
        token_ids = torch.zeros(len(variants), maximum, device=device, dtype=torch.long)
        completion_mask = torch.zeros(len(variants), maximum - 1, device=device, dtype=torch.bool)
        for row, (text, completion_length) in enumerate(zip(variants, lengths)):
            encoded = ids_for_text(text, char_to_id)
            token_ids[row, : len(encoded)] = torch.tensor(encoded, device=device)
            start = CONTEXT_CHARS - 1
            completion_mask[row, start : start + completion_length] = True
        x = token_ids[:, :-1]
        y = token_ids[:, 1:]
        with exp.autocast_context(device):
            base_states = exp.encode_base_states(model, x)
            control_states, control_active = control(base_states, x, read_enabled=True)
            candidate_states, candidate_active, diagnostics = candidate(
                base_states, x, read_enabled=True, return_diagnostics=True
            )
            logits_by_arm = {
                "baseline": exp.score_states(base_states, cache),
                "static": exp.score_states(control_states, cache),
                "query": exp.score_states(candidate_states, cache),
            }
        if not torch.equal(control_active, candidate_active):
            raise AssertionError("frozen branch activity diverged")
        gathered = {}
        for arm, logits in logits_by_arm.items():
            log_probs = F.log_softmax(logits.float(), dim=-1)
            token_log_probs = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            totals = (token_log_probs * completion_mask).sum(-1)
            gathered[arm] = (totals / torch.tensor(lengths, device=device)).cpu().numpy()

        prompt_position = CONTEXT_CHARS - 1
        gate_values = diagnostics["subject_weights"][:, prompt_position].float().cpu().numpy()
        active_values = candidate_active[:, prompt_position].cpu().numpy()
        for index, case in enumerate(batch_cases):
            actual_row = 2 * index
            distractor_row = actual_row + 1
            if not bool(active_values[actual_row]) or not bool(active_values[distractor_row]):
                raise AssertionError("natural case did not activate both S/O registers")
            record = asdict(case)
            for arm in ("baseline", "static", "query"):
                actual_score = float(gathered[arm][actual_row])
                distractor_score = float(gathered[arm][distractor_row])
                record[f"{arm}_actual"] = actual_score
                record[f"{arm}_distractor"] = distractor_score
                record[f"{arm}_margin"] = actual_score - distractor_score
            record["subject_weight"] = float(gate_values[actual_row])
            records.append(record)
    return records


def bootstrap_ci(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for index in range(BOOTSTRAP_SAMPLES):
        sample = rng.choice(values, size=len(values), replace=True)
        means[index] = sample.mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_records(records: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    result: dict[str, Any] = {"count": len(records), "roles": {}}
    for role_index, role in enumerate(("S", "O")):
        selected = [record for record in records if record["role"] == role]
        role_summary: dict[str, Any] = {"count": len(selected)}
        for arm in ("baseline", "static", "query"):
            margins = np.asarray([record[f"{arm}_margin"] for record in selected])
            role_summary[arm] = {
                "accuracy": float(np.mean(margins > 0)),
                "margin": float(margins.mean()),
            }
        deltas = np.asarray(
            [record["query_margin"] - record["static_margin"] for record in selected]
        )
        role_summary["query_vs_static"] = {
            "accuracy_gain": role_summary["query"]["accuracy"]
            - role_summary["static"]["accuracy"],
            "margin_gain": float(deltas.mean()),
            "margin_gain_ci95": bootstrap_ci(deltas, seed + role_index),
        }
        role_summary["subject_weight"] = float(
            np.mean([record["subject_weight"] for record in selected])
        )
        result["roles"][role] = role_summary

    for arm in ("baseline", "static", "query"):
        margins = np.asarray([record[f"{arm}_margin"] for record in records])
        result[arm] = {
            "accuracy": float(np.mean(margins > 0)),
            "margin": float(margins.mean()),
        }
    deltas = np.asarray(
        [record["query_margin"] - record["static_margin"] for record in records]
    )
    result["query_vs_static"] = {
        "accuracy_gain": result["query"]["accuracy"] - result["static"]["accuracy"],
        "margin_gain": float(deltas.mean()),
        "margin_gain_ci95": bootstrap_ci(deltas, seed + 10),
    }
    result["gate_separation"] = (
        result["roles"]["S"]["subject_weight"]
        - result["roles"]["O"]["subject_weight"]
    )
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    anchor_path = Path(args.anchor).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print("[MODE] frozen natural binding diagnostic; training=0 backward=0 optimizer=0")

    extractor_test = verify_extractor()
    model, anchor_metadata, char_to_id, _ = exp.load_101_checkpoint(anchor_path, device)
    model.requires_grad_(False).eval()
    payload = torch.load(branch_path, map_location=device, weights_only=False)
    anchor_sha = sha256_file(anchor_path)
    if payload.get("source_checkpoint_sha256") != anchor_sha:
        raise AssertionError("102C branch does not belong to the selected 101 anchor")
    if payload.get("code_version") != exp.CODE_VERSION:
        raise AssertionError("checkpoint is not a GLIM3 102C branch")

    control = exp.SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, exp.READ_SCALE, False
    ).to(device)
    candidate = exp.SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, exp.READ_SCALE, True
    ).to(device)
    control.load_state_dict(payload["control_branch_state"], strict=True)
    candidate.load_state_dict(payload["candidate_branch_state"], strict=True)
    control.requires_grad_(False).eval()
    candidate.requires_grad_(False).eval()
    cache = exp.build_score_cache(model)
    state_hash_before = {
        "model": module_state_sha256(model),
        "control": module_state_sha256(control),
        "candidate": module_state_sha256(candidate),
    }

    text = load_validation_text(corpus_path)
    entity_cases, entity_extraction = extract_entity_cases(text, SEED + 1)
    pronoun_cases, pronoun_available = extract_pronoun_cases(text, SEED + 2)
    if not all(any(case.role == role for case in pronoun_cases) for role in ("S", "O")):
        pronoun_cases = []
    print(
        f"[102D-CASES] entity={len(entity_cases)} "
        f"S/O={sum(c.role == 'S' for c in entity_cases)}/"
        f"{sum(c.role == 'O' for c in entity_cases)} | pronoun={len(pronoun_cases)}"
    )

    entity_records = score_natural_cases(
        model,
        control,
        candidate,
        cache,
        entity_cases,
        char_to_id,
        device,
        args.batch_size,
    )
    pronoun_records = score_natural_cases(
        model,
        control,
        candidate,
        cache,
        pronoun_cases,
        char_to_id,
        device,
        args.batch_size,
    ) if pronoun_cases else []
    entity_summary = summarize_records(entity_records, SEED + 100)
    pronoun_summary = summarize_records(pronoun_records, SEED + 200) if pronoun_records else None
    state_hash_after = {
        "model": module_state_sha256(model),
        "control": module_state_sha256(control),
        "candidate": module_state_sha256(candidate),
    }
    if state_hash_before != state_hash_after:
        raise AssertionError("frozen diagnostic changed model or branch state")

    s_summary = entity_summary["roles"]["S"]
    o_summary = entity_summary["roles"]["O"]
    natural_support = (
        entity_summary["query_vs_static"]["accuracy_gain"] >= ACCURACY_GAIN_GATE
        and entity_summary["query_vs_static"]["margin_gain_ci95"][0] > 0
        and s_summary["query_vs_static"]["accuracy_gain"] >= -ROLE_NON_REGRESSION
        and o_summary["query_vs_static"]["accuracy_gain"] >= -ROLE_NON_REGRESSION
    )
    object_filter = (
        o_summary["query_vs_static"]["margin_gain"]
        >= s_summary["query_vs_static"]["margin_gain"] + OBJECT_SKEW_MARGIN
        and entity_summary["roles"]["S"]["subject_weight"] <= OBJECT_GATE_CEILING
        and entity_summary["roles"]["O"]["subject_weight"] <= OBJECT_GATE_CEILING
        and abs(entity_summary["gate_separation"]) <= GATE_SEPARATION_CEILING
    )
    if natural_support:
        verdict = "NATURAL_BINDING_SUPPORT"
    elif object_filter:
        verdict = "GLOBAL_OBJECT_FILTER_SUPPORTED"
    else:
        verdict = "NATURAL_BINDING_INCONCLUSIVE"

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Did 102C fail only because synthetic role questions were absent from training, "
            "or is its gate a global object filter on natural corpus continuations too?"
        ),
        "source": {
            "anchor": str(anchor_path),
            "anchor_sha256": anchor_sha,
            "anchor_metadata": anchor_metadata,
            "branch_checkpoint": str(branch_path),
            "branch_sha256": sha256_file(branch_path),
            "branch_verdict": payload.get("verdict"),
            "strict_load": True,
        },
        "configuration": {
            "seed": SEED,
            "validation_region": [VAL_START, VAL_END],
            "context_chars": CONTEXT_CHARS,
            "entity_cases_per_role": ENTITY_CASES_PER_ROLE,
            "pronoun_cases_per_role_max": PRONOUN_CASES_PER_ROLE,
            "batch_size": args.batch_size,
            "training": 0,
            "backward": 0,
            "optimizer": 0,
            "parameter_change": 0,
            "external_model": None,
            "packed_xnor_executed": 0,
        },
        "extractor_self_test": extractor_test,
        "entity_extraction": entity_extraction,
        "pronoun_available": pronoun_available,
        "entity_summary": entity_summary,
        "pronoun_summary": pronoun_summary,
        "state_hash_before": state_hash_before,
        "state_hash_after": state_hash_after,
        "entity_records": entity_records,
        "pronoun_records": pronoun_records,
        "gates": {
            "natural_binding_support": natural_support,
            "global_object_filter_support": object_filter,
        },
        "verdict": verdict,
        "claim_boundary": (
            "Natural exact remention is a corpus-intrinsic binding proxy, not proof of "
            "coreference resolution. Pure ellipsis is excluded because deterministic "
            "parser-free labels are not reliable."
        ),
    }
    atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 102D - FROZEN NATURAL BINDING DIAGNOSTIC VERDICT")
    print("=" * 118)
    print(
        f"entity accuracy baseline/static/query="
        f"{entity_summary['baseline']['accuracy']:.3f}/"
        f"{entity_summary['static']['accuracy']:.3f}/"
        f"{entity_summary['query']['accuracy']:.3f} | query-static="
        f"{entity_summary['query_vs_static']['accuracy_gain']:+.3f}"
    )
    print(
        f"margin gain S/O={s_summary['query_vs_static']['margin_gain']:+.4f}/"
        f"{o_summary['query_vs_static']['margin_gain']:+.4f} | gate S/O="
        f"{s_summary['subject_weight']:.3f}/{o_summary['subject_weight']:.3f} "
        f"sep={entity_summary['gate_separation']:+.3f}"
    )
    if pronoun_summary is not None:
        print(
            f"pronoun accuracy static/query={pronoun_summary['static']['accuracy']:.3f}/"
            f"{pronoun_summary['query']['accuracy']:.3f} | gain="
            f"{pronoun_summary['query_vs_static']['accuracy_gain']:+.3f}"
        )
    print("training=0 backward=0 optimizer=0 parameter-change=0 packed-XNOR=0")
    print(f"[GATES] {result['gates']}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor", default=DEFAULT_ANCHOR)
    parser.add_argument("--branch-checkpoint", default=DEFAULT_BRANCH)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    run(args)


if __name__ == "__main__":
    main()
