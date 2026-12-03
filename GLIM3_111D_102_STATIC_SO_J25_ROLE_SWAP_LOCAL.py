#!/usr/bin/env python3
"""GLIM3 111D: J25 natural role-swap audit of the frozen 102 static S/O read."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_102D_NATURAL_BINDING_DIAGNOSTIC_LOCAL as d102
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as exact104a


CODE_VERSION = "GLIM3_111D_102_STATIC_SO_J25_ROLE_SWAP_LOCAL"
CARD_PATH = Path("GLIM3_111D_실험카드.md")
DEFAULT_ANCHOR = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_BRANCH = Path("glim3_102c_query_read_branch.pt")
DEFAULT_ARCHIVE = Path(
    r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip"
)
DEFAULT_RESULTS = Path("glim3_111d_102_static_so_j25_role_swap_results.json")

SEED = 111_401
MAX_CASES = 1_024
MAX_CASES_PER_LEMMA = 4
MIN_CASES = 512
MIN_LEMMAS = 256
MAX_WINDOW = 128
BATCH_SIZE = 8
BOOTSTRAP_REPEATS = 2_000


@dataclass(frozen=True)
class RoleSwapCase:
    uid: str
    document_id: str
    lemma: str
    actual: str
    swapped: str
    predicate_begin: int
    predicate_end: int
    subject_stem: str
    object_stem: str


def stable_int(*parts: str) -> int:
    return int.from_bytes(
        hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()[:8], "big"
    )


def split_particle(form: str, particles: tuple[str, ...]) -> tuple[str, str] | None:
    for particle in sorted(particles, key=len, reverse=True):
        if form.endswith(particle) and len(form) > len(particle):
            return form[: -len(particle)], particle
    return None


def replace_spans(
    text: str,
    left_span: tuple[int, int, str],
    right_span: tuple[int, int, str],
) -> str:
    spans = sorted((left_span, right_span), reverse=True)
    output = text
    for begin, end, replacement in spans:
        output = output[:begin] + replacement + output[end:]
    return output


def collect_cases(
    archive_path: Path, char_to_id: dict[str, int], max_cases: int
) -> tuple[list[RoleSwapCase], dict[str, Any]]:
    candidates: dict[str, list[RoleSwapCase]] = defaultdict(list)
    audit: dict[str, int] = defaultdict(int)
    with zipfile.ZipFile(archive_path) as archive:
        for entry_name in sorted(
            name for name in archive.namelist() if name.lower().endswith(".json")
        ):
            payload = json.loads(archive.read(entry_name).decode("utf-8-sig"))
            for document in payload.get("document", []):
                document_id = str(document.get("id", ""))
                for sentence_index, sentence in enumerate(document.get("sentence", [])):
                    text = str(sentence.get("form", ""))
                    for srl_index, item in enumerate(sentence.get("SRL", [])):
                        audit["raw_predicates"] += 1
                        predicate = item.get("predicate", {})
                        predicate_form = str(predicate.get("form", ""))
                        lemma = str(predicate.get("lemma", ""))
                        predicate_begin = int(predicate.get("begin", -1))
                        predicate_end = int(predicate.get("end", -1))
                        arguments = item.get("argument", [])
                        subjects = [arg for arg in arguments if arg.get("label") == "AGT"]
                        objects = [arg for arg in arguments if arg.get("label") == "THM"]
                        if not subjects or not objects:
                            audit["excluded_missing_roles"] += 1
                            continue
                        made = False
                        for subject in subjects:
                            for object_row in objects:
                                subject_form = str(subject.get("form", "")).strip()
                                object_form = str(object_row.get("form", "")).strip()
                                subject_split = split_particle(subject_form, tuple(exp.SUBJECT_PARTICLES))
                                object_split = split_particle(object_form, tuple(exp.OBJECT_PARTICLES))
                                if subject_split is None or object_split is None:
                                    continue
                                sb, se = int(subject.get("begin", -1)), int(subject.get("end", -1))
                                ob, oe = int(object_row.get("begin", -1)), int(object_row.get("end", -1))
                                if not (
                                    0 <= sb < se <= len(text)
                                    and 0 <= ob < oe <= len(text)
                                    and text[sb:se] == subject_form
                                    and text[ob:oe] == object_form
                                    and se <= predicate_begin
                                    and oe <= predicate_begin
                                    and (se <= ob or oe <= sb)
                                    and 0 <= predicate_begin < predicate_end <= len(text)
                                    and text[predicate_begin:predicate_end] == predicate_form
                                ):
                                    continue
                                subject_stem, subject_particle = subject_split
                                object_stem, object_particle = object_split
                                if subject_stem == object_stem:
                                    continue
                                earliest = min(sb, ob)
                                window_start = max(0, earliest - 12)
                                if predicate_end - window_start > MAX_WINDOW:
                                    continue
                                actual = text[window_start:predicate_end]
                                local_sb, local_se = sb - window_start, se - window_start
                                local_ob, local_oe = ob - window_start, oe - window_start
                                swapped = replace_spans(
                                    actual,
                                    (local_sb, local_se, object_stem + subject_particle),
                                    (local_ob, local_oe, subject_stem + object_particle),
                                )
                                if len(actual) != len(swapped) or sorted(actual) != sorted(swapped):
                                    raise AssertionError("role swap failed exact character-multiset preservation")
                                if actual == swapped or any(ch not in char_to_id for ch in actual + swapped):
                                    continue
                                local_predicate_begin = predicate_begin - window_start
                                local_predicate_end = predicate_end - window_start
                                if actual[local_predicate_begin:local_predicate_end] != predicate_form:
                                    continue
                                uid = f"{document_id}:{sentence_index}:{srl_index}:{sb}:{ob}"
                                candidates[lemma].append(
                                    RoleSwapCase(
                                        uid=uid,
                                        document_id=document_id,
                                        lemma=lemma,
                                        actual=actual,
                                        swapped=swapped,
                                        predicate_begin=local_predicate_begin,
                                        predicate_end=local_predicate_end,
                                        subject_stem=subject_stem,
                                        object_stem=object_stem,
                                    )
                                )
                                made = True
                                break
                            if made:
                                break
                        if not made:
                            audit["excluded_no_exact_swap"] += 1
    selected: list[RoleSwapCase] = []
    for lemma, rows in sorted(candidates.items()):
        rows.sort(key=lambda row: stable_int("lemma", row.uid))
        selected.extend(rows[:MAX_CASES_PER_LEMMA])
    selected.sort(key=lambda row: stable_int("global", row.uid))
    selected = selected[:max_cases]
    return selected, {
        **dict(audit),
        "cases": len(selected),
        "lemmas": len({row.lemma for row in selected}),
        "documents": len({row.document_id for row in selected}),
        "length_preserved_fraction": float(
            np.mean([len(row.actual) == len(row.swapped) for row in selected])
        ) if selected else 0.0,
        "character_multiset_preserved_fraction": float(
            np.mean([sorted(row.actual) == sorted(row.swapped) for row in selected])
        ) if selected else 0.0,
    }


def make_role_swapped_control(
    model, char_to_id: dict[str, int], source: exp.SubjectObjectRelationBranch, device
):
    control = exp.SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, exp.READ_SCALE, False
    ).to(device)
    control.load_state_dict(source.state_dict(), strict=True)
    lut = control.role_lut.clone()
    control.role_lut.copy_(
        torch.where(lut == 1, torch.full_like(lut, 2), torch.where(lut == 2, torch.full_like(lut, 1), lut))
    )
    control.requires_grad_(False).eval()
    return control


@torch.no_grad()
def score_cases(
    model,
    static,
    query,
    role_swapped,
    cache,
    cases: list[RoleSwapCase],
    char_to_id: dict[str, int],
    device,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arms = {
        "101_baseline": None,
        "102_static_so_read": static,
        "102c_query_read": query,
        "102_static_role_swapped_control": role_swapped,
    }
    scores = {name: np.zeros((len(cases), 2), dtype=np.float64) for name in arms}
    active = {name: 0 for name in arms if name != "101_baseline"}
    token_total = 0
    for offset in range(0, len(cases), BATCH_SIZE):
        batch = cases[offset : offset + BATCH_SIZE]
        variants = [text for case in batch for text in (case.actual, case.swapped)]
        maximum = max(len(text) for text in variants)
        ids = torch.zeros((len(variants), maximum), dtype=torch.long, device=device)
        mask = torch.zeros((len(variants), maximum - 1), dtype=torch.bool, device=device)
        for row_index, (case, text) in enumerate(
            (item for case in batch for item in ((case, case.actual), (case, case.swapped)))
        ):
            encoded = [char_to_id[character] for character in text]
            ids[row_index, : len(encoded)] = torch.tensor(encoded, dtype=torch.long, device=device)
            begin = case.predicate_begin - 1
            end = case.predicate_end - 1
            if begin < 0 or end <= begin:
                raise AssertionError("invalid predicate score span")
            mask[row_index, begin:end] = True
            token_total += end - begin
        x, y = ids[:, :-1], ids[:, 1:]
        with exp.autocast_context(device):
            base_states = exp.encode_base_states(model, x)
            states_by_arm = {"101_baseline": base_states}
            active_by_arm = {}
            for name, branch in arms.items():
                if branch is None:
                    continue
                states, live = branch(base_states, x, read_enabled=True)
                states_by_arm[name] = states
                active_by_arm[name] = live
            for name, states in states_by_arm.items():
                logits = exp.score_states(states, cache)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                gathered = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                totals = (gathered * mask).sum(-1) / mask.sum(-1).clamp_min(1)
                values = totals.cpu().numpy().reshape(len(batch), 2)
                scores[name][offset : offset + len(batch)] = values
            for name, live in active_by_arm.items():
                active[name] += int((live & mask).sum().cpu())
    return scores, {
        "predicate_tokens": token_total,
        "active_token_fraction": {
            name: count / max(1, token_total) for name, count in active.items()
        },
    }


def preference(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gap = scores[:, 0] - scores[:, 1]
    outcome = np.where(gap > 0, 1.0, np.where(gap == 0, 0.5, 0.0))
    return outcome, gap


def cluster_bootstrap(values: np.ndarray, documents: list[str], seed: int) -> dict[str, float]:
    by_document: dict[str, list[float]] = defaultdict(list)
    for value, document in zip(values, documents):
        by_document[document].append(float(value))
    keys = sorted(by_document)
    arrays = [np.asarray(by_document[key], dtype=np.float64) for key in keys]
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        chosen = rng.integers(0, len(arrays), size=len(arrays))
        samples[repeat] = np.concatenate([arrays[index] for index in chosen]).mean()
    return {
        "mean": float(np.mean(values)),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "clusters": len(arrays),
    }


def exact_address_audit(cases: list[RoleSwapCase]) -> dict[str, int]:
    words = sorted(
        {
            word
            for case in cases
            for stem in (case.subject_stem, case.object_stem)
            for word in exact104a.token_events(stem)
            if word is not None
        }
    )
    seen: dict[bytes, str] = {}
    collisions = 0
    for word in words:
        address = exact104a.exact_word_address(word)
        prior = seen.get(address)
        collisions += int(prior is not None and prior != word)
        seen[address] = word
    return {"word_types": len(words), "collisions": collisions}


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    anchor_path = Path(args.anchor).resolve()
    branch_path = Path(args.branch).resolve()
    archive_path = Path(args.archive).resolve()
    results_path = Path(args.results).resolve()
    card_path = CARD_PATH.resolve()
    for path in (anchor_path, branch_path, archive_path, card_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    model, metadata, char_to_id, _ = exp.load_101_checkpoint(anchor_path, device)
    model.requires_grad_(False).eval()
    branch_payload = torch.load(branch_path, map_location=device, weights_only=False)
    if branch_payload.get("source_checkpoint_sha256") != d102.sha256_file(anchor_path):
        raise AssertionError("102 branch and 101 anchor mismatch")
    static = exp.SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, exp.READ_SCALE, False
    ).to(device)
    query = exp.SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, exp.READ_SCALE, True
    ).to(device)
    static.load_state_dict(branch_payload["control_branch_state"], strict=True)
    query.load_state_dict(branch_payload["candidate_branch_state"], strict=True)
    static.requires_grad_(False).eval(); query.requires_grad_(False).eval()
    role_swapped = make_role_swapped_control(model, char_to_id, static, device)
    cache = exp.build_score_cache(model)
    before = {
        "model": d102.module_state_sha256(model),
        "static": d102.module_state_sha256(static),
        "query": d102.module_state_sha256(query),
        "role_swapped": d102.module_state_sha256(role_swapped),
    }
    cases, data_audit = collect_cases(archive_path, char_to_id, args.max_cases)
    print(
        f"[111D-DATA] cases={len(cases):,} lemmas={data_audit['lemmas']:,} "
        f"documents={data_audit['documents']:,}"
    )
    scores, runtime_audit = score_cases(
        model, static, query, role_swapped, cache, cases, char_to_id, device
    )
    after = {
        "model": d102.module_state_sha256(model),
        "static": d102.module_state_sha256(static),
        "query": d102.module_state_sha256(query),
        "role_swapped": d102.module_state_sha256(role_swapped),
    }
    documents = [case.document_id for case in cases]
    summaries = {}
    outcomes = {}
    for index, (name, values) in enumerate(scores.items()):
        outcome, gap = preference(values)
        outcomes[name] = outcome
        summaries[name] = {
            "paired_preference": float(outcome.mean()),
            "mean_predicate_logscore_gap": float(gap.mean()),
            "cluster_bootstrap": cluster_bootstrap(outcome, documents, SEED + index),
        }
    primary = summaries["102_static_so_read"]
    baseline_delta = outcomes["102_static_so_read"] - outcomes["101_baseline"]
    role_delta = (
        outcomes["102_static_so_read"]
        - outcomes["102_static_role_swapped_control"]
    )
    baseline_gain = cluster_bootstrap(baseline_delta, documents, SEED + 100)
    role_gain = cluster_bootstrap(role_delta, documents, SEED + 101)
    address_audit = exact_address_audit(cases)
    frozen = before == after
    gates = {
        "enough_cases": len(cases) >= MIN_CASES,
        "enough_lemmas": data_audit["lemmas"] >= MIN_LEMMAS,
        "length_and_multiset_preserved": data_audit["length_preserved_fraction"] == 1.0
        and data_audit["character_multiset_preserved_fraction"] == 1.0,
        "register_active_coverage_100pct": all(
            value == 1.0 for value in runtime_audit["active_token_fraction"].values()
        ),
        "static_preference_ge_0p55": primary["paired_preference"] >= 0.55,
        "static_bootstrap_low_gt_chance": primary["cluster_bootstrap"]["ci95_low"] > 0.5,
        "static_baseline_gain_ge_0p02": baseline_gain["mean"] >= 0.02,
        "static_baseline_gain_ci_low_gt_zero": baseline_gain["ci95_low"] > 0.0,
        "static_role_swapped_gain_ge_0p02": role_gain["mean"] >= 0.02,
        "static_role_swapped_gain_ci_low_gt_zero": role_gain["ci95_low"] > 0.0,
        "static_positive_logscore_gap": primary["mean_predicate_logscore_gap"] > 0.0,
        "frozen_hashes_unchanged": frozen,
        "exact_address_collision_zero": address_audit["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    verdict = (
        "102_STATIC_SO_NATURAL_ROLE_BINDING_RESURRECTION_PASS"
        if all(gates.values())
        else "102_STATIC_SO_NATURAL_ROLE_BINDING_REPECHAGE_FAIL"
    )
    payload = {
        "code_version": CODE_VERSION,
        "experiment_card": {"path": str(card_path), "sha256": d102.sha256_file(card_path)},
        "inputs": {
            "anchor": str(anchor_path),
            "anchor_sha256": d102.sha256_file(anchor_path),
            "branch": str(branch_path),
            "branch_sha256": d102.sha256_file(branch_path),
            "archive": str(archive_path),
            "archive_sha256": d102.sha256_file(archive_path),
            "device": str(device),
            "anchor_bpc": metadata["validation_bpc"],
        },
        "registration": {
            "max_cases": args.max_cases,
            "max_cases_per_lemma": MAX_CASES_PER_LEMMA,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
        },
        "data_audit": data_audit,
        "runtime_audit": runtime_audit,
        "address_audit": address_audit,
        "frozen_hashes": {"before": before, "after": after, "unchanged": frozen},
        "arms": summaries,
        "paired_gains": {
            "static_minus_baseline": baseline_gain,
            "static_minus_role_swapped": role_gain,
        },
        "gates": gates,
        "verdict": verdict,
        "claims": {
            "natural_role_reversal_representation_test": True,
            "packed_xnor_executed": False,
            "bpc_or_generation_tested": False,
            "external_model": None,
            "v_squared_table": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    d102.atomic_json_dump(payload, results_path)
    print(f"[111D-VERDICT] {verdict}")
    print(json.dumps({name: row["paired_preference"] for name, row in summaries.items()}, indent=2))
    print(json.dumps(payload["paired_gains"], indent=2))
    print(f"[111D-SAVE] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", default=str(DEFAULT_ANCHOR))
    parser.add_argument("--branch", default=str(DEFAULT_BRANCH))
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-cases", type=int, default=MAX_CASES)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
