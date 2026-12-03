#!/usr/bin/env python3
"""GLIM3 113A-C: three preregistered neuro-inspired exact-relation experiments."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import gc
import json
from pathlib import Path
import time
from typing import Any, Iterable
import zipfile

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as exact104a
import GLIM3_112A_UNSUPERVISED_BINARY_SENSE_CELLS_LOCAL as a112


CODE_VERSION = "GLIM3_113_NEURO_RELATION_TRILOGY_LOCAL"
CARD_A = Path("GLIM3_113A_실험카드.md")
CARD_B = Path("GLIM3_113B_실험카드.md")
CARD_C = Path("GLIM3_113C_실험카드.md")
DEFAULT_RESULT_A = Path("glim3_113a_two_hit_relation_results.json")
DEFAULT_RESULT_B = Path("glim3_113b_directional_relation_results.json")
DEFAULT_RESULT_C = Path("glim3_113c_homeostatic_relation_results.json")

SEED = 113_101
CONTEXT_RADIUS = 6
TOP_K = 32
CONTROL_REPEATS = 32
MAX_PAIRS = 1_024
MIN_PAIRS = 512
MIN_GROUPS = 128


@dataclass(frozen=True)
class RelationEvent:
    uid: str
    document_id: str
    fold: int
    form: str
    left_words: tuple[str, ...]
    right_words: tuple[str, ...]


@dataclass(frozen=True)
class EncodedEvent:
    uid: str
    document_id: str
    fold: int
    form: str
    left_ids: tuple[int, ...]
    right_ids: tuple[int, ...]

    @property
    def undirected(self) -> set[int]:
        return set(self.left_ids) | set(self.right_ids)

    @property
    def directed(self) -> set[tuple[int, int]]:
        return {(-1, value) for value in self.left_ids} | {
            (1, value) for value in self.right_ids
        }


@dataclass
class EdgeStat:
    events: int = 0
    documents: set[str] = field(default_factory=set)

    @property
    def document_support(self) -> int:
        return len(self.documents)


@dataclass(frozen=True)
class AddressInterner:
    words: tuple[str, ...]
    addresses: tuple[bytes, ...]
    word_to_id: dict[str, int]

    @classmethod
    def build(cls, words: Iterable[str]) -> "AddressInterner":
        ordered = tuple(sorted(set(words)))
        addresses = []
        address_to_word: dict[bytes, str] = {}
        for word in ordered:
            address = exact104a.exact_word_address(word)
            prior = address_to_word.get(address)
            if prior is not None and prior != word:
                raise AssertionError(f"exact address collision: {prior!r} vs {word!r}")
            address_to_word[address] = word
            addresses.append(address)
        return cls(
            words=ordered,
            addresses=tuple(addresses),
            word_to_id={word: index for index, word in enumerate(ordered)},
        )

    def audit(self) -> dict[str, Any]:
        return {
            "unique_words": len(self.words),
            "collisions": 0,
            "bits_per_syllable": exact104a.glim.TOTAL_BITS,
            "address_bytes": sum(len(address) for address in self.addresses),
        }


def is_hangul_word(word: str) -> bool:
    return bool(word) and len(word) <= 16 and all(
        "\uac00" <= character <= "\ud7a3" for character in word
    )


def collect_relation_events(
    archive: Path,
    eligible_by_uid: dict[str, a112.Occurrence],
) -> tuple[list[RelationEvent], dict[str, Any]]:
    events: list[RelationEvent] = []
    found: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    with zipfile.ZipFile(archive) as handle:
        entries = sorted(
            name for name in handle.namelist() if name.lower().endswith(".json")
        )
        for entry_name in entries:
            payload = json.loads(handle.read(entry_name).decode("utf-8-sig"))
            for document in payload.get("document", []):
                document_id = str(document.get("id", ""))
                for sentence_index, sentence in enumerate(document.get("sentence", [])):
                    raw_items = list(sentence.get("WSD", []))
                    positioned = []
                    for original_index, item in enumerate(raw_items):
                        begin = int(item.get("begin", -1))
                        end = int(item.get("end", -1))
                        positioned.append((begin, end, original_index, item))
                    positioned.sort(key=lambda row: (row[0], row[1], row[2]))
                    position_by_original = {
                        original_index: position
                        for position, (_, _, original_index, _) in enumerate(positioned)
                    }
                    for original_index, item in enumerate(raw_items):
                        begin = int(item.get("begin", -1))
                        end = int(item.get("end", -1))
                        uid = (
                            f"{document_id}:{sentence_index}:{original_index}:{begin}:{end}"
                        )
                        base = eligible_by_uid.get(uid)
                        if base is None:
                            continue
                        found.add(uid)
                        position = position_by_original[original_index]
                        left = []
                        right = []
                        for neighbor_position in range(
                            max(0, position - CONTEXT_RADIUS), position
                        ):
                            word = str(positioned[neighbor_position][3].get("form", ""))
                            if is_hangul_word(word):
                                left.append(word)
                            else:
                                counts["excluded_nonhangul_neighbor"] += 1
                        for neighbor_position in range(
                            position + 1,
                            min(len(positioned), position + CONTEXT_RADIUS + 1),
                        ):
                            word = str(positioned[neighbor_position][3].get("form", ""))
                            if is_hangul_word(word):
                                right.append(word)
                            else:
                                counts["excluded_nonhangul_neighbor"] += 1
                        events.append(
                            RelationEvent(
                                uid=uid,
                                document_id=base.document_id,
                                fold=base.fold,
                                form=base.form,
                                left_words=tuple(left),
                                right_words=tuple(right),
                            )
                        )
    missing = sorted(set(eligible_by_uid) - found)
    if missing:
        raise RuntimeError(f"missing relation contexts: {len(missing)}")
    return events, {
        **dict(counts),
        "events": len(events),
        "nonempty_events": sum(
            bool(event.left_words or event.right_words) for event in events
        ),
        "mean_context_words": float(
            np.mean(
                [len(event.left_words) + len(event.right_words) for event in events]
            )
        ),
        "context_radius": CONTEXT_RADIUS,
        "sense_values_read_for_context": False,
    }


def encode_events(
    events: list[RelationEvent], interner: AddressInterner
) -> list[EncodedEvent]:
    return [
        EncodedEvent(
            uid=event.uid,
            document_id=event.document_id,
            fold=event.fold,
            form=event.form,
            left_ids=tuple(interner.word_to_id[word] for word in event.left_words),
            right_ids=tuple(interner.word_to_id[word] for word in event.right_words),
        )
        for event in events
    ]


def edge_stable_key(edge: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(edge, tuple):
        return edge[1], edge[0]
    return edge, 0


def accumulate_stats(
    events: Iterable[EncodedEvent],
    directed: bool,
) -> dict[int | tuple[int, int], EdgeStat]:
    stats: dict[int | tuple[int, int], EdgeStat] = {}
    for event in events:
        atoms: set[int | tuple[int, int]]
        atoms = event.directed if directed else event.undirected
        for atom in atoms:
            row = stats.get(atom)
            if row is None:
                row = EdgeStat()
                stats[atom] = row
            row.events += 1
            row.documents.add(event.document_id)
    return stats


def two_hit_bank(
    stats: dict[int | tuple[int, int], EdgeStat],
    capacity: int = TOP_K,
) -> list[int | tuple[int, int]]:
    eligible = [
        (edge, row) for edge, row in stats.items() if row.document_support >= 2
    ]
    eligible.sort(
        key=lambda item: (
            -item[1].document_support,
            -item[1].events,
            edge_stable_key(item[0]),
        )
    )
    return [edge for edge, _ in eligible[:capacity]]


def frequency_bank(
    stats: dict[int | tuple[int, int], EdgeStat],
    capacity: int,
) -> list[int | tuple[int, int]]:
    ranked = list(stats.items())
    ranked.sort(
        key=lambda item: (
            -item[1].events,
            -item[1].document_support,
            edge_stable_key(item[0]),
        )
    )
    return [edge for edge, _ in ranked[:capacity]]


def raw_support_bank(
    stats: dict[tuple[int, int], EdgeStat],
    capacity: int = TOP_K,
) -> list[tuple[int, int]]:
    return [
        edge for edge in two_hit_bank(stats, capacity)
        if isinstance(edge, tuple)
    ]


def homeostatic_bank(
    stats: dict[tuple[int, int], EdgeStat],
    global_support: dict[int, int],
    capacity: int = TOP_K,
) -> list[tuple[int, int]]:
    eligible = [
        (edge, row)
        for edge, row in stats.items()
        if row.document_support >= 2
    ]
    eligible.sort(
        key=lambda item: (
            -Fraction(
                item[1].document_support * item[1].document_support,
                max(1, global_support[item[0][1]]),
            ),
            -item[1].document_support,
            -item[1].events,
            edge_stable_key(item[0]),
        )
    )
    return [edge for edge, _ in eligible[:capacity]]


def build_local_stats(
    events: list[EncodedEvent],
    pairs: list[a112.Pair],
) -> tuple[
    dict[tuple[int, str], dict[int, EdgeStat]],
    dict[tuple[int, str], dict[tuple[int, int], EdgeStat]],
    dict[tuple[int, str], list[EncodedEvent]],
]:
    by_form: dict[str, list[EncodedEvent]] = defaultdict(list)
    for event in events:
        by_form[event.form].append(event)
    keys = sorted({(pair.fold, pair.group[0]) for pair in pairs})
    undirected_stats = {}
    directed_stats = {}
    training_events = {}
    for fold, form in keys:
        selected = [event for event in by_form[form] if event.fold != fold]
        training_events[(fold, form)] = selected
        undirected_stats[(fold, form)] = accumulate_stats(selected, directed=False)
        directed_stats[(fold, form)] = accumulate_stats(selected, directed=True)
    return undirected_stats, directed_stats, training_events


def build_global_support(
    events: list[EncodedEvent], pairs: list[a112.Pair]
) -> dict[int, dict[int, int]]:
    used_folds = sorted({pair.fold for pair in pairs})
    output: dict[int, dict[int, int]] = {}
    for fold in used_folds:
        documents: dict[int, set[str]] = defaultdict(set)
        for event in events:
            if event.fold == fold:
                continue
            for neighbor in event.undirected:
                documents[neighbor].add(event.document_id)
        output[fold] = {
            neighbor: len(document_ids)
            for neighbor, document_ids in documents.items()
        }
    return output


def evaluation_uids(
    pairs: list[a112.Pair],
) -> dict[tuple[int, str], set[str]]:
    output: dict[tuple[int, str], set[str]] = defaultdict(set)
    for pair in pairs:
        output[(pair.fold, pair.group[0])].update(
            (pair.anchor, pair.positive, pair.negative)
        )
    return output


def build_masks(
    banks: dict[tuple[int, str], list[int | tuple[int, int]]],
    events_by_uid: dict[str, EncodedEvent],
    pairs: list[a112.Pair],
    mode: str,
) -> dict[tuple[int, str, str], int]:
    masks: dict[tuple[int, str, str], int] = {}
    for key, uids in evaluation_uids(pairs).items():
        bank = banks[key]
        for uid in sorted(uids):
            event = events_by_uid[uid]
            if mode == "undirected":
                active: set[Any] = event.undirected
            elif mode == "directed":
                active = event.directed
            elif mode == "reversed":
                active = {(-direction, neighbor) for direction, neighbor in event.directed}
            else:
                raise ValueError(mode)
            mask = 0
            for index, edge in enumerate(bank):
                if edge in active:
                    mask |= 1 << index
            masks[(key[0], key[1], uid)] = mask
    return masks


def dice_parts(left: int, right: int) -> tuple[int, int]:
    denominator = left.bit_count() + right.bit_count()
    if denominator == 0:
        return 0, 1
    return 2 * (left & right).bit_count(), denominator


def compare_fraction(
    left: tuple[int, int], right: tuple[int, int]
) -> int:
    difference = left[0] * right[1] - right[0] * left[1]
    return 1 if difference > 0 else (-1 if difference < 0 else 0)


def score_masks(
    masks: dict[tuple[int, str, str], int],
    pairs: list[a112.Pair],
    uid_mapping: dict[tuple[int, tuple[str, str, str], str], str] | None = None,
) -> tuple[dict[str, float], dict[tuple[str, str, str], list[float]]]:
    outcomes = []
    gaps = []
    by_group: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    used_keys = set()
    nonempty = 0
    for pair in pairs:
        form = pair.group[0]
        resolved = []
        for uid in (pair.anchor, pair.positive, pair.negative):
            source_uid = (
                uid
                if uid_mapping is None
                else uid_mapping[(pair.fold, pair.group, uid)]
            )
            key = (pair.fold, form, source_uid)
            resolved.append(masks[key])
            used_keys.add(key)
        anchor, positive, negative = resolved
        positive_parts = dice_parts(anchor, positive)
        negative_parts = dice_parts(anchor, negative)
        comparison = compare_fraction(positive_parts, negative_parts)
        outcome = 1.0 if comparison > 0 else (0.5 if comparison == 0 else 0.0)
        positive_score = positive_parts[0] / positive_parts[1]
        negative_score = negative_parts[0] / negative_parts[1]
        outcomes.append(outcome)
        gaps.append(positive_score - negative_score)
        by_group[pair.group].append(outcome)
    for key in used_keys:
        nonempty += int(masks[key] != 0)
    return {
        "paired_preference": float(np.mean(outcomes)),
        "mean_score_gap": float(np.mean(gaps)),
        "tie_fraction": float(np.mean(np.asarray(outcomes) == 0.5)),
        "nonempty_test_relation_coverage": float(nonempty / len(used_keys)),
        "unique_test_masks": len(used_keys),
    }, by_group


def score_raw_context(
    events_by_uid: dict[str, EncodedEvent],
    pairs: list[a112.Pair],
) -> dict[str, float]:
    outcomes = []
    gaps = []
    for pair in pairs:
        anchor = events_by_uid[pair.anchor].undirected
        positive = events_by_uid[pair.positive].undirected
        negative = events_by_uid[pair.negative].undirected

        def parts(left: set[int], right: set[int]) -> tuple[int, int]:
            denominator = len(left) + len(right)
            return (0, 1) if denominator == 0 else (
                2 * len(left & right),
                denominator,
            )

        positive_parts = parts(anchor, positive)
        negative_parts = parts(anchor, negative)
        comparison = compare_fraction(positive_parts, negative_parts)
        outcomes.append(
            1.0 if comparison > 0 else (0.5 if comparison == 0 else 0.0)
        )
        gaps.append(
            positive_parts[0] / positive_parts[1]
            - negative_parts[0] / negative_parts[1]
        )
    return {
        "paired_preference": float(np.mean(outcomes)),
        "mean_score_gap": float(np.mean(gaps)),
        "tie_fraction": float(np.mean(np.asarray(outcomes) == 0.5)),
    }


def derangement_mapping(
    pairs: list[a112.Pair], seed: int
) -> tuple[dict[tuple[int, tuple[str, str, str], str], str], dict[str, Any]]:
    groups: dict[tuple[int, tuple[str, str, str]], set[str]] = defaultdict(set)
    for pair in pairs:
        groups[(pair.fold, pair.group)].update(
            (pair.anchor, pair.positive, pair.negative)
        )
    rng = np.random.default_rng(seed)
    mapping = {}
    moved = 0
    total = 0
    for (fold, group), uid_set in groups.items():
        uids = sorted(uid_set)
        order = np.asarray(uids, dtype=object)[rng.permutation(len(uids))].tolist()
        shifted = order[1:] + order[:1]
        for target, source in zip(order, shifted):
            mapping[(fold, group, target)] = source
            moved += int(target != source)
            total += 1
    return mapping, {
        "uid_moved_fraction": float(moved / max(1, total)),
        "surface_pos_source_and_fold_preserved": True,
    }


def derangement_p95(
    masks: dict[tuple[int, str, str], int],
    pairs: list[a112.Pair],
    salt: int,
) -> tuple[float, list[float], dict[str, Any]]:
    scores = []
    first_audit = None
    for repeat in range(CONTROL_REPEATS):
        mapping, audit = derangement_mapping(pairs, salt + repeat)
        if first_audit is None:
            first_audit = audit
        metric, _ = score_masks(masks, pairs, mapping)
        scores.append(metric["paired_preference"])
    return float(np.quantile(scores, 0.95)), scores, first_audit or {}


def bitmask_parity(
    banks: dict[tuple[int, str], list[Any]],
    masks: dict[tuple[int, str, str], int],
    pairs: list[a112.Pair],
) -> int:
    mismatch = 0
    for pair in pairs[:128]:
        key = (pair.fold, pair.group[0])
        width = len(banks[key])
        values = [
            masks[(pair.fold, pair.group[0], uid)]
            for uid in (pair.anchor, pair.positive, pair.negative)
        ]
        for value in values:
            reference = sum(bool(value & (1 << bit)) for bit in range(width))
            mismatch += int(reference != value.bit_count())
        reference_intersection = sum(
            bool(values[0] & (1 << bit)) and bool(values[1] & (1 << bit))
            for bit in range(width)
        )
        mismatch += int(reference_intersection != (values[0] & values[1]).bit_count())
    return mismatch


def bank_audit(
    banks: dict[tuple[int, str], list[Any]],
    interner: AddressInterner,
    directed: bool,
) -> dict[str, Any]:
    edge_count = sum(len(bank) for bank in banks.values())
    endpoint_bytes = 0
    for bank in banks.values():
        for edge in bank:
            neighbor = edge[1] if isinstance(edge, tuple) else edge
            endpoint_bytes += len(interner.addresses[neighbor])
    return {
        "banks": len(banks),
        "edges": edge_count,
        "mean_edges_per_bank": float(edge_count / max(1, len(banks))),
        "empty_banks": sum(len(bank) == 0 for bank in banks.values()),
        "max_edges_per_bank": max((len(bank) for bank in banks.values()), default=0),
        "stored_neighbor_address_bytes_crossfit": endpoint_bytes,
        "direction_bits_crossfit": edge_count if directed else 0,
        "storage_growth": "O(V*K)",
        "v_squared_table": False,
    }


def banks_same_sizes(
    left: dict[tuple[int, str], list[Any]],
    right: dict[tuple[int, str], list[Any]],
) -> bool:
    return left.keys() == right.keys() and all(
        len(left[key]) == len(right[key]) for key in left
    )


def derange_global_support(
    global_support: dict[int, dict[int, int]],
    seed: int,
) -> tuple[dict[int, dict[int, int]], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    output = {}
    changed = 0
    total = 0
    for fold, support in sorted(global_support.items()):
        neighbors = sorted(support)
        if len(neighbors) < 2:
            output[fold] = dict(support)
            continue
        order = np.asarray(neighbors, dtype=np.int64)[
            rng.permutation(len(neighbors))
        ]
        shifted = np.roll(order, 1)
        mapped = dict(support)
        for target, source in zip(order.tolist(), shifted.tolist()):
            mapped[target] = support[source]
            changed += int(support[target] != support[source])
            total += 1
        output[fold] = mapped
    return output, {
        "neighbor_value_changed_fraction": float(changed / max(1, total)),
        "histogram_preserved": all(
            sorted(output[fold].values()) == sorted(global_support[fold].values())
            for fold in global_support
        ),
    }


def common_payload(
    checkpoint: Path,
    checkpoint_sha: str,
    checkpoint_bpc: float,
    archive: Path,
    archive_sha: str,
    pair_audit: dict[str, Any],
    data_audit: dict[str, Any],
    relation_audit: dict[str, Any],
    address_audit: dict[str, Any],
) -> dict[str, Any]:
    return {
        "code_version": CODE_VERSION,
        "inputs": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_bpc_reference_only": checkpoint_bpc,
            "checkpoint_forward_executed": False,
            "archive": str(archive),
            "archive_sha256": archive_sha,
        },
        "registration": {
            "context_radius": CONTEXT_RADIUS,
            "top_k": TOP_K,
            "control_repeats": CONTROL_REPEATS,
            "max_pairs": MAX_PAIRS,
        },
        "data_audit": data_audit,
        "pair_audit": pair_audit,
        "relation_audit": relation_audit,
        "address_audit": address_audit,
        "label_isolation": {
            "sense_used_for_pair_construction_and_scoring_only": True,
            "sense_present_in_relation_training_event": False,
        },
        "claim_boundary": {
            "bpc_or_generation_tested": False,
            "causal_reasoning_tested": False,
            "external_model": None,
            "actual_python_integer_bitmask_popcount": True,
        },
    }


def self_test() -> dict[str, Any]:
    if dice_parts(0b1011, 0b0011) != (4, 5):
        raise AssertionError("dice popcount")
    if compare_fraction((2, 3), (1, 2)) != 1:
        raise AssertionError("fraction comparison")
    stats = {
        1: EdgeStat(events=5, documents={"a", "b"}),
        2: EdgeStat(events=9, documents={"a"}),
    }
    if two_hit_bank(stats) != [1]:
        raise AssertionError("two-hit consolidation")
    return {
        "dice_popcount": True,
        "exact_fraction_compare": True,
        "two_hit_requires_independent_documents": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    verification = self_test()
    checkpoint = Path(args.checkpoint).resolve()
    archive = Path(args.archive).resolve()
    result_a = Path(args.result_a).resolve()
    result_b = Path(args.result_b).resolve()
    result_c = Path(args.result_c).resolve()
    cards = [CARD_A.resolve(), CARD_B.resolve(), CARD_C.resolve()]
    for path in (checkpoint, archive, *cards):
        if not path.is_file():
            raise FileNotFoundError(path)
    checkpoint_sha = a112.sha256_file(checkpoint)
    archive_sha = a112.sha256_file(archive)
    device = torch.device(args.device)
    model, metadata, char_to_id, _ = gen.load_checkpoint(checkpoint, device)
    del model
    gc.collect()
    base_occurrences, data_audit = a112.collect_occurrences(archive, char_to_id)
    base_occurrences = [
        row for row in base_occurrences if is_hangul_word(row.form)
    ]
    pairs, pair_audit = a112.build_crossfit_pairs(
        base_occurrences, MAX_PAIRS
    )
    if len(pairs) < MIN_PAIRS:
        raise RuntimeError(f"insufficient relation pairs: {len(pairs)}")
    selected_forms = {pair.group[0] for pair in pairs}
    eligible = {
        row.uid: row for row in base_occurrences if row.form in selected_forms
    }
    del base_occurrences
    gc.collect()
    print(
        f"[113-DATA] pairs={len(pairs):,} groups={pair_audit['scored_groups']:,} "
        f"forms={len(selected_forms):,} eligible-events={len(eligible):,}"
    )
    relation_events, relation_audit = collect_relation_events(archive, eligible)
    all_words = set(selected_forms)
    for event in relation_events:
        all_words.update(event.left_words)
        all_words.update(event.right_words)
    interner = AddressInterner.build(all_words)
    encoded_events = encode_events(relation_events, interner)
    events_by_uid = {event.uid: event for event in encoded_events}
    undirected_stats, directed_stats, _ = build_local_stats(
        encoded_events, pairs
    )
    global_support = build_global_support(encoded_events, pairs)
    common = common_payload(
        checkpoint,
        checkpoint_sha,
        metadata["validation_bpc"],
        archive,
        archive_sha,
        pair_audit,
        data_audit,
        relation_audit,
        interner.audit(),
    )

    # 113A: independent-document consolidation.
    banks_a = {
        key: [int(edge) for edge in two_hit_bank(stats)]
        for key, stats in undirected_stats.items()
    }
    banks_a_frequency = {
        key: [
            int(edge)
            for edge in frequency_bank(stats, len(banks_a[key]))
        ]
        for key, stats in undirected_stats.items()
    }
    masks_a = build_masks(banks_a, events_by_uid, pairs, "undirected")
    masks_a_frequency = build_masks(
        banks_a_frequency, events_by_uid, pairs, "undirected"
    )
    metric_a, groups_a = score_masks(masks_a, pairs)
    metric_a["cluster_bootstrap"] = a112.cluster_bootstrap(groups_a, SEED + 1)
    metric_a_frequency, groups_a_frequency = score_masks(
        masks_a_frequency, pairs
    )
    metric_a_frequency["cluster_bootstrap"] = a112.cluster_bootstrap(
        groups_a_frequency, SEED + 2
    )
    raw_context = score_raw_context(events_by_uid, pairs)
    a_control_p95, a_control_scores, a_control_audit = derangement_p95(
        masks_a, pairs, SEED + 10_000
    )
    audit_a = bank_audit(banks_a, interner, directed=False)
    audit_a_frequency = bank_audit(
        banks_a_frequency, interner, directed=False
    )
    parity_a = bitmask_parity(banks_a, masks_a, pairs)
    gates_a = {
        "enough_pairs": len(pairs) >= MIN_PAIRS,
        "enough_groups": pair_audit["scored_groups"] >= MIN_GROUPS,
        "same_surface_pos_source": pair_audit["same_surface_pos_source_fraction"] == 1.0,
        "same_fold": pair_audit["same_fold_fraction"] == 1.0,
        "three_document_disjoint": pair_audit["three_document_disjoint_fraction"] == 1.0,
        "preference_at_least_0p56": metric_a["paired_preference"] >= 0.56,
        "bootstrap_low_above_chance": metric_a["cluster_bootstrap"]["ci95_low"] > 0.5,
        "beats_frequency_by_0p01": (
            metric_a["paired_preference"]
            - metric_a_frequency["paired_preference"]
            >= 0.01
        ),
        "beats_derangement_p95_by_0p02": (
            metric_a["paired_preference"] - a_control_p95 >= 0.02
        ),
        "coverage_at_least_0p50": (
            metric_a["nonempty_test_relation_coverage"] >= 0.50
        ),
        "bank_sizes_matched": banks_same_sizes(
            banks_a, banks_a_frequency
        ),
        "bitmask_popcount_exact": parity_a == 0,
        "exact_address_collision_free": interner.audit()["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    verdict_a = (
        "TWO_HIT_EXACT_RELATION_CONSOLIDATION_PASS"
        if all(gates_a.values())
        else "TWO_HIT_EXACT_RELATION_CONSOLIDATION_FAIL"
    )
    payload_a = {
        **common,
        "experiment_card": {
            "path": str(cards[0]),
            "sha256": a112.sha256_file(cards[0]),
            "written_before_all_113_scores": True,
        },
        "verification": verification,
        "arms": {
            "two_hit_document_support": {
                **metric_a,
                "bank_audit": audit_a,
            },
            "frequency_only_matched_size": {
                **metric_a_frequency,
                "bank_audit": audit_a_frequency,
            },
            "raw_context_unbounded_diagnostic": raw_context,
        },
        "control": {
            "derangement_p95": a_control_p95,
            "scores": a_control_scores,
            "first_audit": a_control_audit,
        },
        "comparison": {
            "primary_minus_frequency": (
                metric_a["paired_preference"]
                - metric_a_frequency["paired_preference"]
            ),
            "primary_minus_derangement_p95": (
                metric_a["paired_preference"] - a_control_p95
            ),
        },
        "gates": gates_a,
        "verdict": verdict_a,
    }
    a112.atomic_json_dump(payload_a, result_a)
    print(f"[113A] {verdict_a} preference={metric_a['paired_preference']:.6f}")

    # 113B: preserve left/right relation direction.
    banks_b = {
        key: [
            edge for edge in raw_support_bank(stats)
        ]
        for key, stats in directed_stats.items()
    }
    # One undirected slot for every directed slot; duplicates preserve storage.
    banks_b_undirected = {
        key: [neighbor for _, neighbor in bank]
        for key, bank in banks_b.items()
    }
    masks_b = build_masks(banks_b, events_by_uid, pairs, "directed")
    masks_b_undirected = build_masks(
        banks_b_undirected, events_by_uid, pairs, "undirected"
    )
    masks_b_reversed = build_masks(
        banks_b, events_by_uid, pairs, "reversed"
    )
    metric_b, groups_b = score_masks(masks_b, pairs)
    metric_b["cluster_bootstrap"] = a112.cluster_bootstrap(groups_b, SEED + 101)
    metric_b_undirected, groups_b_undirected = score_masks(
        masks_b_undirected, pairs
    )
    metric_b_undirected["cluster_bootstrap"] = a112.cluster_bootstrap(
        groups_b_undirected, SEED + 102
    )
    metric_b_reversed, groups_b_reversed = score_masks(
        masks_b_reversed, pairs
    )
    metric_b_reversed["cluster_bootstrap"] = a112.cluster_bootstrap(
        groups_b_reversed, SEED + 103
    )
    b_control_p95, b_control_scores, b_control_audit = derangement_p95(
        masks_b, pairs, SEED + 20_000
    )
    audit_b = bank_audit(banks_b, interner, directed=True)
    audit_b_undirected = bank_audit(
        banks_b_undirected, interner, directed=False
    )
    parity_b = bitmask_parity(banks_b, masks_b, pairs)
    gates_b = {
        "preference_at_least_0p57": metric_b["paired_preference"] >= 0.57,
        "bootstrap_low_above_chance": metric_b["cluster_bootstrap"]["ci95_low"] > 0.5,
        "beats_undirected_by_0p01": (
            metric_b["paired_preference"]
            - metric_b_undirected["paired_preference"]
            >= 0.01
        ),
        "beats_reversed_by_0p02": (
            metric_b["paired_preference"]
            - metric_b_reversed["paired_preference"]
            >= 0.02
        ),
        "beats_derangement_p95_by_0p02": (
            metric_b["paired_preference"] - b_control_p95 >= 0.02
        ),
        "coverage_at_least_0p50": (
            metric_b["nonempty_test_relation_coverage"] >= 0.50
        ),
        "bank_sizes_matched": banks_same_sizes(
            banks_b, banks_b_undirected
        ),
        "bitmask_popcount_exact": parity_b == 0,
        "exact_address_collision_free": interner.audit()["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    verdict_b = (
        "DIRECTIONAL_EXACT_RELATION_STDP_PASS"
        if all(gates_b.values())
        else "DIRECTIONAL_EXACT_RELATION_STDP_FAIL"
    )
    payload_b = {
        **common,
        "experiment_card": {
            "path": str(cards[1]),
            "sha256": a112.sha256_file(cards[1]),
            "written_before_all_113_scores": True,
        },
        "verification": verification,
        "arms": {
            "directed_two_hit": {**metric_b, "bank_audit": audit_b},
            "undirected_matched_slots": {
                **metric_b_undirected,
                "bank_audit": audit_b_undirected,
            },
            "test_direction_reversed": metric_b_reversed,
        },
        "control": {
            "derangement_p95": b_control_p95,
            "scores": b_control_scores,
            "first_audit": b_control_audit,
        },
        "comparison": {
            "primary_minus_undirected": (
                metric_b["paired_preference"]
                - metric_b_undirected["paired_preference"]
            ),
            "primary_minus_reversed": (
                metric_b["paired_preference"]
                - metric_b_reversed["paired_preference"]
            ),
            "primary_minus_derangement_p95": (
                metric_b["paired_preference"] - b_control_p95
            ),
        },
        "gates": gates_b,
        "verdict": verdict_b,
    }
    a112.atomic_json_dump(payload_b, result_b)
    print(f"[113B] {verdict_b} preference={metric_b['paired_preference']:.6f}")

    # 113C: homeostatic specificity scaling L^2/G.
    banks_c_raw = banks_b
    banks_c = {
        key: homeostatic_bank(
            stats, global_support[key[0]], len(banks_c_raw[key])
        )
        for key, stats in directed_stats.items()
    }
    masks_c = build_masks(banks_c, events_by_uid, pairs, "directed")
    masks_c_raw = masks_b
    metric_c, groups_c = score_masks(masks_c, pairs)
    metric_c["cluster_bootstrap"] = a112.cluster_bootstrap(groups_c, SEED + 201)
    metric_c_raw = metric_b
    c_control_scores = []
    c_control_audits = []
    c_parity = bitmask_parity(banks_c, masks_c, pairs)
    c_control_parity = 0
    for repeat in range(CONTROL_REPEATS):
        shuffled_support, control_audit = derange_global_support(
            global_support, SEED + 30_000 + repeat
        )
        control_banks = {
            key: homeostatic_bank(
                stats, shuffled_support[key[0]], len(banks_c_raw[key])
            )
            for key, stats in directed_stats.items()
        }
        control_masks = build_masks(
            control_banks, events_by_uid, pairs, "directed"
        )
        control_metric, _ = score_masks(control_masks, pairs)
        c_control_scores.append(control_metric["paired_preference"])
        c_control_audits.append(control_audit)
        c_control_parity += bitmask_parity(
            control_banks, control_masks, pairs
        )
        if not banks_same_sizes(banks_c, control_banks):
            raise AssertionError("113C control bank size mismatch")
    c_control_p95 = float(np.quantile(c_control_scores, 0.95))
    changed_fractions = [
        audit["neighbor_value_changed_fraction"]
        for audit in c_control_audits
    ]
    audit_c = bank_audit(banks_c, interner, directed=True)
    gates_c = {
        "preference_at_least_0p58": metric_c["paired_preference"] >= 0.58,
        "bootstrap_low_above_chance": metric_c["cluster_bootstrap"]["ci95_low"] > 0.5,
        "beats_raw_directed_by_0p01": (
            metric_c["paired_preference"]
            - metric_c_raw["paired_preference"]
            >= 0.01
        ),
        "beats_global_derangement_p95_by_0p01": (
            metric_c["paired_preference"] - c_control_p95 >= 0.01
        ),
        "median_global_value_change_at_least_0p80": (
            float(np.median(changed_fractions)) >= 0.80
        ),
        "coverage_at_least_0p50": (
            metric_c["nonempty_test_relation_coverage"] >= 0.50
        ),
        "bank_sizes_matched": banks_same_sizes(
            banks_c, banks_c_raw
        ),
        "bitmask_popcount_exact": c_parity + c_control_parity == 0,
        "exact_address_collision_free": interner.audit()["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    verdict_c = (
        "HOMEOSTATIC_EXACT_RELATION_PRUNING_PASS"
        if all(gates_c.values())
        else "HOMEOSTATIC_EXACT_RELATION_PRUNING_FAIL"
    )
    payload_c = {
        **common,
        "experiment_card": {
            "path": str(cards[2]),
            "sha256": a112.sha256_file(cards[2]),
            "written_before_all_113_scores": True,
        },
        "verification": verification,
        "arms": {
            "homeostatic_l2_over_g": {
                **metric_c,
                "bank_audit": audit_c,
            },
            "raw_directed_support": {
                **metric_c_raw,
                "bank_audit": audit_b,
            },
        },
        "control": {
            "global_activity_derangement_p95": c_control_p95,
            "scores": c_control_scores,
            "median_neighbor_value_changed_fraction": float(
                np.median(changed_fractions)
            ),
            "histogram_preserved_all": all(
                audit["histogram_preserved"] for audit in c_control_audits
            ),
        },
        "comparison": {
            "primary_minus_raw_directed": (
                metric_c["paired_preference"]
                - metric_c_raw["paired_preference"]
            ),
            "primary_minus_global_derangement_p95": (
                metric_c["paired_preference"] - c_control_p95
            ),
        },
        "gates": gates_c,
        "verdict": verdict_c,
    }
    a112.atomic_json_dump(payload_c, result_c)
    print(f"[113C] {verdict_c} preference={metric_c['paired_preference']:.6f}")
    summary = {
        "113A": {
            "verdict": verdict_a,
            "preference": metric_a["paired_preference"],
            "result": str(result_a),
        },
        "113B": {
            "verdict": verdict_b,
            "preference": metric_b["paired_preference"],
            "result": str(result_b),
        },
        "113C": {
            "verdict": verdict_c,
            "preference": metric_c["paired_preference"],
            "result": str(result_c),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "neuroscience_experiment_budget_exhausted": True,
    }
    print("[113-SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(a112.DEFAULT_CHECKPOINT))
    parser.add_argument("--archive", default=str(a112.DEFAULT_ARCHIVE))
    parser.add_argument("--result-a", default=str(DEFAULT_RESULT_A))
    parser.add_argument("--result-b", default=str(DEFAULT_RESULT_B))
    parser.add_argument("--result-c", default=str(DEFAULT_RESULT_C))
    parser.add_argument("--device", default="cpu")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

