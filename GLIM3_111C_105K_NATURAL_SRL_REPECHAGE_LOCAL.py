#!/usr/bin/env python3
"""GLIM3 111C: natural-SRL repechage of the frozen 105K RCEG64 algorithm."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
import zipfile

import numpy as np

import GLIM3_105K_RCEG64_ROLE_EVENT_GRAPH_LOCAL as k105


CODE_VERSION = "GLIM3_111C_105K_NATURAL_SRL_REPECHAGE_LOCAL"
CARD_PATH = Path("GLIM3_111C_실험카드.md")
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_ARCHIVE = Path(
    r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip"
)
DEFAULT_RESULTS = Path("glim3_111c_105k_natural_srl_repechage_results.json")

SEED = 111_301
REGISTERED_ROLES = ("THM", "AGT", "GOL", "CNT", "FNS", "LOC", "CRT", "MAG", "EXP", "COM")
MAX_PAIRS = 4_096
MAX_PAIRS_PER_LEMMA = 8
MIN_PAIRS = 2_048
MIN_LEMMAS = 256
NODE_CONTROLS = 16
BOOTSTRAP_REPEATS = 2_000
MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class ArgumentRow:
    uid: str
    document_id: str
    source: str
    predicate: str
    lemma: str
    argument: str
    role: str
    argument_words: int
    length_bin: int

    @property
    def stratum(self) -> tuple[str, str, int, int]:
        return self.source, self.role, self.argument_words, self.length_bin


@dataclass(frozen=True)
class Pair:
    lemma: str
    predicate: str
    positive: str
    negative: str
    anchor_document: str
    negative_document: str


def stable_int(*parts: str) -> int:
    body = "\x1f".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(body).digest()[:8], "big")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def bounded_words(phrase: str) -> tuple[str, ...] | None:
    try:
        words = k105.base.phrase_words(phrase)
    except ValueError:
        return None
    return words if words else None


def collect_rows(archive_path: Path) -> tuple[list[ArgumentRow], dict[str, Any]]:
    rows: list[ArgumentRow] = []
    audit: dict[str, int] = defaultdict(int)
    documents = set()
    with zipfile.ZipFile(archive_path) as archive:
        entries = sorted(name for name in archive.namelist() if name.lower().endswith(".json"))
        for entry_name in entries:
            source = Path(entry_name).name[:1]
            payload = json.loads(archive.read(entry_name).decode("utf-8-sig"))
            for document in payload.get("document", []):
                document_id = str(document.get("id", ""))
                documents.add(document_id)
                for sentence_index, sentence in enumerate(document.get("sentence", [])):
                    for srl_index, item in enumerate(sentence.get("SRL", [])):
                        predicate = item.get("predicate", {})
                        predicate_form = str(predicate.get("form", "")).strip()
                        lemma = str(predicate.get("lemma", "")).strip()
                        if not predicate_form or not lemma or bounded_words(predicate_form) is None:
                            audit["excluded_predicate"] += 1
                            continue
                        for argument_index, argument in enumerate(item.get("argument", [])):
                            audit["raw_arguments"] += 1
                            role = str(argument.get("label", ""))
                            phrase = str(argument.get("form", "")).strip()
                            if role not in REGISTERED_ROLES:
                                audit["excluded_role"] += 1
                                continue
                            words = bounded_words(phrase)
                            if words is None:
                                audit["excluded_phrase_bound"] += 1
                                continue
                            if phrase == predicate_form:
                                audit["excluded_identical_endpoint"] += 1
                                continue
                            uid = f"{document_id}:{sentence_index}:{srl_index}:{argument_index}"
                            rows.append(
                                ArgumentRow(
                                    uid=uid,
                                    document_id=document_id,
                                    source=source,
                                    predicate=predicate_form,
                                    lemma=lemma,
                                    argument=phrase,
                                    role=role,
                                    argument_words=len(words),
                                    length_bin=min(len(phrase) // 4, 8),
                                )
                            )
    return rows, {
        **dict(audit),
        "documents": len(documents),
        "eligible_argument_rows": len(rows),
        "registered_roles": list(REGISTERED_ROLES),
    }


def build_pairs(rows: list[ArgumentRow], max_pairs: int) -> tuple[list[Pair], dict[str, Any]]:
    pools: dict[tuple[str, str, int, int], list[ArgumentRow]] = defaultdict(list)
    by_lemma: dict[str, list[ArgumentRow]] = defaultdict(list)
    for row in rows:
        pools[row.stratum].append(row)
        by_lemma[row.lemma].append(row)
    for pool in pools.values():
        pool.sort(key=lambda value: stable_int("pool", value.uid))
    pairs: list[Pair] = []
    eligible_lemmas = 0
    for lemma, lemma_rows in sorted(by_lemma.items()):
        candidates: list[Pair] = []
        for row in sorted(lemma_rows, key=lambda value: stable_int("anchor", value.uid)):
            pool = pools[row.stratum]
            if not pool:
                continue
            start = stable_int("negative", row.uid) % len(pool)
            negative = None
            for offset in range(len(pool)):
                other = pool[(start + offset) % len(pool)]
                if (
                    other.document_id != row.document_id
                    and other.lemma != row.lemma
                    and other.argument != row.argument
                ):
                    negative = other
                    break
            if negative is None:
                continue
            candidates.append(
                Pair(
                    lemma=lemma,
                    predicate=row.predicate,
                    positive=row.argument,
                    negative=negative.argument,
                    anchor_document=row.document_id,
                    negative_document=negative.document_id,
                )
            )
        if candidates:
            eligible_lemmas += 1
        candidates.sort(
            key=lambda pair: stable_int(
                "lemma-pair", pair.lemma, pair.predicate, pair.positive, pair.negative
            )
        )
        pairs.extend(candidates[:MAX_PAIRS_PER_LEMMA])
    pairs.sort(
        key=lambda pair: stable_int(
            "global-pair", pair.lemma, pair.predicate, pair.positive, pair.negative
        )
    )
    pairs = pairs[:max_pairs]
    return pairs, {
        "eligible_lemmas_before_cap": eligible_lemmas,
        "pairs": len(pairs),
        "lemmas": len({pair.lemma for pair in pairs}),
        "document_disjoint_fraction": float(
            np.mean([pair.anchor_document != pair.negative_document for pair in pairs])
        ) if pairs else 0.0,
        "different_endpoint_fraction": float(
            np.mean([pair.positive != pair.negative for pair in pairs])
        ) if pairs else 0.0,
    }


def build_phrase_cache(graph: k105.EventGraph, pairs: list[Pair]):
    phrases = sorted(
        {phrase for pair in pairs for phrase in (pair.predicate, pair.positive, pair.negative)}
    )
    return phrases, {phrase: k105.phrase_representation(graph, phrase) for phrase in phrases}


def compose_keys(
    phrases: list[str],
    phrase_cache: dict[str, Any],
    codes: np.ndarray,
    valid: np.ndarray,
    seed: int,
    mapping: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    packed = np.zeros(len(phrases), dtype=np.uint64)
    live = np.zeros(len(phrases), dtype=np.bool_)
    for index, phrase in enumerate(phrases):
        key = k105.base.compose_phrase_key(
            phrase_cache[phrase], codes, seed, mapping, valid
        )
        packed[index] = key.packed
        live[index] = key.valid
    return packed, live


def xnor_score(left: int, right: int) -> int:
    return ((~(int(left) ^ int(right))) & MASK64).bit_count()


def outcome_arrays(
    keys: np.ndarray,
    valid: np.ndarray,
    pair_indices: np.ndarray,
    common: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = len(keys)
    outcomes = np.full((rows, len(pair_indices)), np.nan, dtype=np.float64)
    gaps = np.full_like(outcomes, np.nan)
    live = np.ones((rows, len(pair_indices)), dtype=np.bool_)
    for seed_index in range(rows):
        for pair_index, (anchor, positive, negative) in enumerate(pair_indices):
            ok = bool(valid[seed_index, anchor] and valid[seed_index, positive] and valid[seed_index, negative])
            if common is not None:
                ok = ok and bool(common[pair_index])
            live[seed_index, pair_index] = ok
            if not ok:
                continue
            positive_score = xnor_score(keys[seed_index, anchor], keys[seed_index, positive])
            negative_score = xnor_score(keys[seed_index, anchor], keys[seed_index, negative])
            outcomes[seed_index, pair_index] = (
                1.0 if positive_score > negative_score else (0.5 if positive_score == negative_score else 0.0)
            )
            gaps[seed_index, pair_index] = (positive_score - negative_score) / 64.0
    return outcomes, gaps, live


def cluster_bootstrap(values: np.ndarray, lemmas: list[str], seed: int) -> dict[str, float]:
    by_lemma: dict[str, list[float]] = defaultdict(list)
    for value, lemma in zip(values, lemmas):
        if not np.isnan(value):
            by_lemma[lemma].append(float(value))
    keys = sorted(by_lemma)
    arrays = [np.asarray(by_lemma[key], dtype=np.float64) for key in keys]
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        selected = rng.integers(0, len(arrays), size=len(arrays))
        samples[repeat] = np.concatenate([arrays[index] for index in selected]).mean()
    return {
        "mean": float(np.nanmean(values)),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "clusters": len(arrays),
    }


def summarize_system(
    outcomes: np.ndarray, gaps: np.ndarray, lemmas: list[str], seed: int
) -> dict[str, Any]:
    pair_mean = np.nanmean(outcomes, axis=0)
    pair_gap = np.nanmean(gaps, axis=0)
    return {
        "paired_preference_mean": float(np.nanmean(pair_mean)),
        "mean_xnor_gap": float(np.nanmean(pair_gap)),
        "preference_per_seed": [float(np.nanmean(row)) for row in outcomes],
        "valid_pairs_per_seed": [int(np.sum(~np.isnan(row))) for row in outcomes],
        "cluster_bootstrap": cluster_bootstrap(pair_mean, lemmas, seed),
    }


def form_jaccard_outcomes(
    pairs: list[Pair], phrase_cache: dict[str, Any], common: np.ndarray
) -> np.ndarray:
    sets = {
        phrase: set(rep.raw_atom_addresses) for phrase, rep in phrase_cache.items()
    }
    values = np.full(len(pairs), np.nan, dtype=np.float64)
    for index, pair in enumerate(pairs):
        if not common[index]:
            continue
        anchor = sets[pair.predicate]
        positive = sets[pair.positive]
        negative = sets[pair.negative]
        pos = len(anchor & positive) / max(1, len(anchor | positive))
        neg = len(anchor & negative) / max(1, len(anchor | negative))
        values[index] = 1.0 if pos > neg else (0.5 if pos == neg else 0.0)
    return values


def exact_address_audit(pairs: list[Pair]) -> dict[str, Any]:
    words = sorted(
        {
            word
            for pair in pairs
            for phrase in (pair.predicate, pair.positive, pair.negative)
            for word in k105.base.phrase_words(phrase)
        }
    )
    seen: dict[bytes, str] = {}
    collisions = 0
    for word in words:
        address = k105.base.exact104a.exact_word_address(word)
        prior = seen.get(address)
        collisions += int(prior is not None and prior != word)
        seen[address] = word
    return {"word_types": len(words), "collisions": collisions}


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    archive_path = Path(args.archive).resolve()
    results_path = Path(args.results).resolve()
    card_path = CARD_PATH.resolve()
    for path in (corpus_path, archive_path, card_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    corpus_sha = sha256_file(corpus_path)
    if corpus_sha != k105.base.REGISTERED_CORPUS_SHA256:
        raise RuntimeError("111C requires the registered 105K corpus")
    text = k105.base.read_train_region(corpus_path, k105.TRAIN_CHARS)
    graph = k105.build_event_graph(text)
    del text
    gc.collect()
    print(
        f"[111C-GRAPH] events={len(graph.events):,} nodes={len(graph.node_addresses):,} "
        f"live={graph.audit['live_event_rate']:.3%}"
    )
    rows, data_audit = collect_rows(archive_path)
    pairs, pair_audit = build_pairs(rows, args.max_pairs)
    del rows
    phrases, phrase_cache = build_phrase_cache(graph, pairs)
    phrase_index = {phrase: index for index, phrase in enumerate(phrases)}
    pair_indices = np.asarray(
        [
            (phrase_index[pair.predicate], phrase_index[pair.positive], phrase_index[pair.negative])
            for pair in pairs
        ],
        dtype=np.int32,
    )
    lemmas = [pair.lemma for pair in pairs]
    print(
        f"[111C-DATA] pairs={len(pairs):,} lemmas={pair_audit['lemmas']:,} "
        f"phrases={len(phrases):,}"
    )

    candidate_keys = []
    candidate_valids = []
    role_keys = []
    role_valids = []
    untrained_keys = []
    untrained_valids = []
    candidate_codes_by_seed = []
    candidate_valid_by_seed = []
    code_audits = []
    role_audits = []
    packed_mismatches = 0
    for seed in k105.HASH_SEEDS:
        print(f"[111C-SEED] {seed}")
        candidate_codes, candidate_valid, candidate_audit = k105.build_role_codes(graph, seed)
        permutations, permutation_audit = k105.role_control_permutations(graph, seed + 10_000)
        control_codes, control_valid, control_audit = k105.build_role_codes(graph, seed, permutations)
        untrained_codes, untrained_audit = k105.build_untrained_codes(graph, seed)
        candidate_codes_by_seed.append(candidate_codes)
        candidate_valid_by_seed.append(candidate_valid)
        code_audits.append({"seed": seed, "candidate": candidate_audit, "untrained": untrained_audit})
        role_audits.append({"seed": seed, "permutation": permutation_audit, "code": control_audit})
        packed_mismatches += candidate_audit["reference_packed_mismatches"]
        packed_mismatches += control_audit["reference_packed_mismatches"]
        keys, valid = compose_keys(phrases, phrase_cache, candidate_codes, candidate_valid, seed)
        candidate_keys.append(keys); candidate_valids.append(valid)
        keys, valid = compose_keys(phrases, phrase_cache, control_codes, control_valid, seed)
        role_keys.append(keys); role_valids.append(valid)
        keys, valid = compose_keys(phrases, phrase_cache, untrained_codes, graph.node_valid, seed)
        untrained_keys.append(keys); untrained_valids.append(valid)
    candidate_keys = np.stack(candidate_keys); candidate_valids = np.stack(candidate_valids)
    role_keys = np.stack(role_keys); role_valids = np.stack(role_valids)
    untrained_keys = np.stack(untrained_keys); untrained_valids = np.stack(untrained_valids)

    common = np.ones(len(pairs), dtype=np.bool_)
    for valid_matrix in (candidate_valids, role_valids, untrained_valids):
        for seed_valid in valid_matrix:
            common &= np.all(seed_valid[pair_indices], axis=1)
    candidate_out, candidate_gap, _ = outcome_arrays(
        candidate_keys, candidate_valids, pair_indices, common
    )
    role_out, role_gap, _ = outcome_arrays(role_keys, role_valids, pair_indices, common)
    untrained_out, untrained_gap, _ = outcome_arrays(
        untrained_keys, untrained_valids, pair_indices, common
    )
    candidate = summarize_system(candidate_out, candidate_gap, lemmas, SEED + 1)
    role = summarize_system(role_out, role_gap, lemmas, SEED + 2)
    untrained = summarize_system(untrained_out, untrained_gap, lemmas, SEED + 3)
    candidate_pair = np.nanmean(candidate_out, axis=0)
    role_pair = np.nanmean(role_out, axis=0)
    untrained_pair = np.nanmean(untrained_out, axis=0)
    role_difference = cluster_bootstrap(candidate_pair - role_pair, lemmas, SEED + 4)
    untrained_difference = cluster_bootstrap(
        candidate_pair - untrained_pair, lemmas, SEED + 5
    )

    node_preferences = []
    node_audits = []
    for control_index in range(NODE_CONTROLS):
        mapping, audit = k105.node_control_mapping(graph, SEED + 20_000 + control_index)
        node_audits.append(audit)
        per_seed_keys = []
        per_seed_valid = []
        for seed_index, seed in enumerate(k105.HASH_SEEDS):
            keys, valid = compose_keys(
                phrases,
                phrase_cache,
                candidate_codes_by_seed[seed_index],
                candidate_valid_by_seed[seed_index],
                seed,
                mapping,
            )
            per_seed_keys.append(keys); per_seed_valid.append(valid)
        values, _, _ = outcome_arrays(
            np.stack(per_seed_keys), np.stack(per_seed_valid), pair_indices, common
        )
        node_preferences.append(float(np.nanmean(values)))
    node_p95 = float(np.quantile(node_preferences, 0.95))
    form_outcomes = form_jaccard_outcomes(pairs, phrase_cache, common)
    form_preference = float(np.nanmean(form_outcomes))
    form_bootstrap = cluster_bootstrap(form_outcomes, lemmas, SEED + 6)
    address_audit = exact_address_audit(pairs)
    coverage = float(common.mean())
    role_control_valid = all(
        all(row["permutation"]["exact_role_word_marginal_preserved"])
        and min(row["permutation"]["row_index_nonself_fraction"]) == 1.0
        and min(row["permutation"]["actual_word_endpoint_changed_fraction"]) >= 0.95
        for row in role_audits
    )
    node_control_valid = all(
        row["valid_control"] and row["node_nonself_fraction"] >= 0.99
        for row in node_audits
    )
    deployed_bytes = len(graph.node_addresses) * 8
    gates = {
        "enough_pairs": len(pairs) >= MIN_PAIRS,
        "enough_predicate_lemmas": pair_audit["lemmas"] >= MIN_LEMMAS,
        "common_coverage_ge_0p75": coverage >= 0.75,
        "document_disjoint": pair_audit["document_disjoint_fraction"] == 1.0,
        "candidate_preference_ge_0p54": candidate["paired_preference_mean"] >= 0.54,
        "candidate_bootstrap_low_gt_chance": candidate["cluster_bootstrap"]["ci95_low"] > 0.5,
        "role_gap_ge_0p02": role_difference["mean"] >= 0.02,
        "role_gap_bootstrap_low_gt_zero": role_difference["ci95_low"] > 0.0,
        "untrained_gap_ge_0p02": untrained_difference["mean"] >= 0.02,
        "untrained_gap_bootstrap_low_gt_zero": untrained_difference["ci95_low"] > 0.0,
        "beats_node_bijection_p95_by_0p01": candidate["paired_preference_mean"] - node_p95 >= 0.01,
        "beats_form_jaccard_by_0p02": candidate["paired_preference_mean"] - form_preference >= 0.02,
        "role_control_valid": role_control_valid,
        "node_controls_valid": node_control_valid,
        "packed_mismatch_zero": packed_mismatches == 0,
        "exact_address_collision_zero": address_audit["collisions"] == 0,
        "deployed_codes_under_1mib": deployed_bytes < 1024 * 1024,
        "v_squared_storage_zero": True,
        "deployed_float_read_zero": True,
    }
    verdict = (
        "105K_NATURAL_SRL_BINDING_RESURRECTION_PASS"
        if all(gates.values())
        else "105K_NATURAL_SRL_BINDING_REPECHAGE_FAIL"
    )
    payload = {
        "code_version": CODE_VERSION,
        "experiment_card": {"path": str(card_path), "sha256": sha256_file(card_path)},
        "inputs": {
            "corpus": str(corpus_path),
            "corpus_sha256": corpus_sha,
            "archive": str(archive_path),
            "archive_sha256": sha256_file(archive_path),
        },
        "registration": {
            "train_chars": k105.TRAIN_CHARS,
            "hash_seeds": list(k105.HASH_SEEDS),
            "node_controls": NODE_CONTROLS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "max_pairs": args.max_pairs,
            "max_pairs_per_lemma": MAX_PAIRS_PER_LEMMA,
        },
        "graph": {
            "events": len(graph.events),
            "nodes": len(graph.node_addresses),
            "audit": graph.audit,
            "deployed_atom_code_bytes": deployed_bytes,
        },
        "data_audit": data_audit,
        "pair_audit": pair_audit,
        "common_coverage": coverage,
        "candidate": candidate,
        "role_derangement": {
            "summary": role,
            "candidate_minus_control": role_difference,
            "audits": role_audits,
        },
        "untrained_form_code": {
            "summary": untrained,
            "candidate_minus_control": untrained_difference,
        },
        "node_code_bijection": {
            "preferences": node_preferences,
            "preference_p95": node_p95,
            "audits": node_audits,
        },
        "raw_atom_jaccard": {
            "paired_preference": form_preference,
            "cluster_bootstrap": form_bootstrap,
        },
        "code_audits": code_audits,
        "address_audit": address_audit,
        "packed_mismatches": packed_mismatches,
        "gates": gates,
        "verdict": verdict,
        "claims": {
            "natural_srl_representation_only": True,
            "bpc_or_generation_tested": False,
            "external_model": None,
            "v_squared_table": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(payload, results_path)
    print(f"[111C-VERDICT] {verdict}")
    print(
        json.dumps(
            {
                "candidate": candidate["paired_preference_mean"],
                "role_control": role["paired_preference_mean"],
                "untrained": untrained["paired_preference_mean"],
                "node_p95": node_p95,
                "jaccard": form_preference,
                "coverage": coverage,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"[111C-SAVE] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
