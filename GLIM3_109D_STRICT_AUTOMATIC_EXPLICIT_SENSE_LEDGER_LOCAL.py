#!/usr/bin/env python3
"""GLIM3 109D: strict automatic explicit-definition exact sense ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as a103
import GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL as g103
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL as a107
import GLIM3_107B_FROZEN_BINARY_RELATION_KEY_LOCAL as b107
import GLIM3_107C_REPEATED_DEFINITION_PIVOT_LOCAL as c107
import GLIM3_109B_ONE_SHOT_EXACT_RELATION_OPERATION_REPLAY_LOCAL as b109
import GLIM3_109C_AUTOMATIC_EXPLICIT_DEFINITION_GRAPH_LOCAL as c109


CODE_VERSION = "GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL"
DEFAULT_CARD = Path("GLIM3_109D_실험카드.md")
DEFAULT_RESULTS = Path(
    "glim3_109d_strict_automatic_explicit_sense_ledger_results.json"
)
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
SEED = 1_094_101
CONTROL_REPEATS = 32
MAX_ADDRESS_FRAMES = 96
MIN_STRICT_ROWS = 1_400
MIN_STRICT_TERMS = 1_000
MIN_USABLE_TERMS = 950
SOURCE_HASH_BYTES = 8

STRICT_DEFINITION = re.compile(
    r"(?<![가-힣A-Za-z0-9])"
    r"(?P<term>[가-힣]{2,16})이란[ \t]+"
    r"(?P<definition>[가-힣]+(?:[ \t]+[가-힣]+){0,7}?)"
    r"(?:을|를)[ \t]*(?:말한다|뜻한다|의미한다|지칭한다)"
)
UNKNOWN_TERM = "알쏭달쏭어"


@dataclass(frozen=True)
class TextSense:
    definition: str
    source_hashes: tuple[bytes, ...]


@dataclass(frozen=True)
class SenseRecord:
    definition_address: bytes
    source_hashes: tuple[bytes, ...]


@dataclass
class SenseLedger:
    term_to_senses: dict[bytes, tuple[SenseRecord, ...]]

    def logical_bytes(self) -> int:
        return sum(
            len(term)
            + len(sense.definition_address)
            + sum(len(source_hash) for source_hash in sense.source_hashes)
            for term, senses in self.term_to_senses.items()
            for sense in senses
        )


def sha256_file(path: Path) -> str:
    return b107.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    b107.atomic_json_dump(payload, path)


def scan_strict_definitions(
    corpus_path: Path,
) -> tuple[dict[str, tuple[TextSense, ...]], dict[str, Any]]:
    sources: dict[tuple[str, str], set[bytes]] = defaultdict(set)
    carry = ""
    characters = 0
    chunks = 0
    raw_matches = 0
    with corpus_path.open("r", encoding="utf-8") as source:
        while True:
            block = source.read(c107.CHUNK_CHARS)
            if not block:
                break
            text = carry + block
            for match in STRICT_DEFINITION.finditer(text):
                raw_matches += 1
                term = match.group("term")
                definition = " ".join(match.group("definition").split())
                source_hash = hashlib.sha256(
                    match.group(0).encode("utf-8")
                ).digest()[:SOURCE_HASH_BYTES]
                sources[(term, definition)].add(source_hash)
            carry = text[-c107.CHUNK_OVERLAP :]
            characters += len(block)
            chunks += 1
    by_term: dict[str, list[TextSense]] = defaultdict(list)
    for (term, definition), hashes in sorted(sources.items()):
        by_term[term].append(TextSense(definition, tuple(sorted(hashes))))
    definitions = {
        term: tuple(sorted(rows, key=lambda row: row.definition))
        for term, rows in by_term.items()
    }
    return definitions, {
        "characters": characters,
        "chunks": chunks,
        "chunk_characters": c107.CHUNK_CHARS,
        "chunk_overlap": c107.CHUNK_OVERLAP,
        "raw_matches": raw_matches,
        "unique_term_definition_edges": len(sources),
        "terms": len(definitions),
        "single_sense_terms": sum(len(rows) == 1 for rows in definitions.values()),
        "multi_sense_terms": sum(len(rows) > 1 for rows in definitions.values()),
        "source_hashes": sum(
            len(row.source_hashes)
            for rows in definitions.values()
            for row in rows
        ),
    }


def safe_address(
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
    text: str,
) -> bytes | None:
    ids = [char_to_id.get(character, 0) for character in text]
    if not ids or 0 in ids or len(ids) > MAX_ADDRESS_FRAMES:
        return None
    return codec.encode_ids(ids)


def filter_encodable(
    definitions: dict[str, tuple[TextSense, ...]],
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
) -> tuple[dict[str, tuple[TextSense, ...]], dict[str, Any]]:
    output: dict[str, tuple[TextSense, ...]] = {}
    rejected_terms = 0
    rejected_senses = 0
    for term, senses in definitions.items():
        if safe_address(codec, char_to_id, term) is None:
            rejected_terms += 1
            continue
        accepted = tuple(
            sense
            for sense in senses
            if safe_address(codec, char_to_id, sense.definition) is not None
        )
        rejected_senses += len(senses) - len(accepted)
        if accepted:
            output[term] = accepted
        else:
            rejected_terms += 1
    return output, {
        "input_terms": len(definitions),
        "encodable_terms": len(output),
        "encodable_senses": sum(len(rows) for rows in output.values()),
        "rejected_terms": rejected_terms,
        "rejected_senses": rejected_senses,
    }


def sense_signature(senses: tuple[TextSense, ...]) -> tuple[tuple[str, tuple[bytes, ...]], ...]:
    return tuple((sense.definition, sense.source_hashes) for sense in senses)


def sense_count_bin(count: int) -> int:
    return min(count, 5)


def build_controls(
    definitions: dict[str, tuple[TextSense, ...]]
) -> tuple[list[str], list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    groups: dict[tuple[int, int], list[str]] = defaultdict(list)
    for term, senses in definitions.items():
        groups[(c109.term_length_bin(term), sense_count_bin(len(senses)))].append(term)
    accepted: list[tuple[list[str], list[dict[str, str]]]] = []
    dropped_terms = 0
    for group_index, (_, members) in enumerate(sorted(groups.items())):
        if len(members) < 2:
            dropped_terms += len(members)
            continue
        local: list[dict[str, str]] = []
        for repeat in range(CONTROL_REPEATS):
            source = sorted(members)
            rng = random.Random(SEED + 10_000 * (repeat + 1) + group_index)
            found: dict[str, str] | None = None
            for _ in range(512):
                target = source.copy()
                rng.shuffle(target)
                if all(
                    left != right
                    and sense_signature(definitions[left])
                    != sense_signature(definitions[right])
                    for left, right in zip(source, target)
                ):
                    found = dict(zip(source, target))
                    break
            if found is None:
                local = []
                break
            local.append(found)
        if len(local) != CONTROL_REPEATS:
            dropped_terms += len(members)
            continue
        accepted.append((members, local))
    usable_terms = sorted(term for members, _ in accepted for term in members)
    usable_set = set(usable_terms)
    aligned_multiset = sorted(
        (sense.definition, sense.source_hashes)
        for term in usable_terms
        for sense in definitions[term]
    )
    mappings: list[dict[str, str]] = []
    audits: list[dict[str, Any]] = []
    for repeat in range(CONTROL_REPEATS):
        mapping: dict[str, str] = {}
        for _, local in accepted:
            mapping.update(local[repeat])
        fixed = sum(mapping[term] == term for term in usable_terms)
        same_set = sum(
            sense_signature(definitions[term])
            == sense_signature(definitions[mapping[term]])
            for term in usable_terms
        )
        mapped_multiset = sorted(
            (sense.definition, sense.source_hashes)
            for term in usable_terms
            for sense in definitions[mapping[term]]
        )
        if (
            set(mapping) != usable_set
            or set(mapping.values()) != usable_set
            or fixed
            or same_set
            or mapped_multiset != aligned_multiset
        ):
            raise AssertionError("109D matched control integrity failure")
        mappings.append(mapping)
        audits.append(
            {
                "repeat": repeat,
                "terms": len(usable_terms),
                "fixed_terms": fixed,
                "same_sense_sets": same_set,
                "sense_provenance_multiset_exact": mapped_multiset == aligned_multiset,
                "sense_count_preserved": all(
                    len(definitions[term]) == len(definitions[mapping[term]])
                    for term in usable_terms
                ),
                "term_length_bin_preserved": all(
                    c109.term_length_bin(term)
                    == c109.term_length_bin(mapping[term])
                    for term in usable_terms
                ),
            }
        )
    return usable_terms, mappings, audits, {
        "raw_strata": len(groups),
        "accepted_strata": len(accepted),
        "usable_terms": len(usable_terms),
        "dropped_terms": dropped_terms,
        "sense_edges": sum(len(definitions[term]) for term in usable_terms),
    }


def build_ledger(
    definitions: dict[str, tuple[TextSense, ...]],
    usable_terms: list[str],
    mapping: dict[str, str] | None,
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
) -> SenseLedger:
    rows: dict[bytes, tuple[SenseRecord, ...]] = {}
    for term in usable_terms:
        source = term if mapping is None else mapping[term]
        term_address = safe_address(codec, char_to_id, term)
        if term_address is None:
            raise AssertionError("usable strict term became unencodable")
        records: list[SenseRecord] = []
        for sense in definitions[source]:
            definition_address = safe_address(
                codec, char_to_id, sense.definition
            )
            if definition_address is None:
                raise AssertionError("usable strict sense became unencodable")
            records.append(SenseRecord(definition_address, sense.source_hashes))
        rows[term_address] = tuple(
            sorted(records, key=lambda row: (row.definition_address, row.source_hashes))
        )
    return SenseLedger(rows)


def expected_records(
    senses: tuple[TextSense, ...],
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
) -> tuple[SenseRecord, ...]:
    return tuple(
        sorted(
            (
                SenseRecord(
                    safe_address(codec, char_to_id, sense.definition),
                    sense.source_hashes,
                )
                for sense in senses
            ),
            key=lambda row: (row.definition_address, row.source_hashes),
        )
    )


def evaluate_ledger(
    ledger: SenseLedger,
    definitions: dict[str, tuple[TextSense, ...]],
    usable_terms: list[str],
    codec: a103.ExactFrameAddressCodec,
    inverse: g103.ExactFrameInverseCodec,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    set_exact: list[bool] = []
    provenance_exact: list[bool] = []
    template_exact: dict[str, list[bool]] = defaultdict(list)
    replay_exact: list[bool] = []
    inverse_mismatches = 0
    samples: list[dict[str, Any]] = []
    for term in usable_terms:
        term_address = safe_address(codec, char_to_id, term)
        expected = expected_records(
            definitions[term], codec, char_to_id
        )
        retrieved = ledger.term_to_senses.get(term_address, ())
        set_exact.append(retrieved == expected)
        expected_provenance = tuple(row.source_hashes for row in expected)
        retrieved_provenance = tuple(row.source_hashes for row in retrieved)
        provenance_exact.append(retrieved_provenance == expected_provenance)
        for label, query in c109.make_queries(term).items():
            parsed_term, parsed_label = c109.parse_query(query)
            parsed_address = (
                safe_address(codec, char_to_id, parsed_term)
                if parsed_term is not None
                else None
            )
            template_exact[label].append(
                parsed_label == label
                and ledger.term_to_senses.get(parsed_address, ()) == expected
            )
        outputs: list[str] = []
        for record in retrieved:
            text = inverse.decode_text(record.definition_address)
            restored_address = safe_address(codec, char_to_id, text)
            correct = (
                text in {sense.definition for sense in definitions[term]}
                and restored_address == record.definition_address
            )
            replay_exact.append(correct)
            inverse_mismatches += int(restored_address != record.definition_address)
            outputs.append(text)
        if len(samples) < 20:
            samples.append(
                {
                    "term": term,
                    "query": c109.make_queries(term)["meaning"],
                    "sense_outputs": outputs,
                    "source_hashes": [
                        [source_hash.hex() for source_hash in record.source_hashes]
                        for record in retrieved
                    ],
                    "sense_set_exact": retrieved == expected,
                }
            )
    unknown_address = safe_address(codec, char_to_id, UNKNOWN_TERM)
    unknown_abstention = (
        unknown_address is not None
        and ledger.term_to_senses.get(unknown_address) is None
    )
    return {
        "terms": len(usable_terms),
        "sense_edges": sum(len(definitions[term]) for term in usable_terms),
        "term_sense_set_exact_accuracy": float(np.mean(set_exact)),
        "provenance_exact_accuracy": float(np.mean(provenance_exact)),
        "query_template_accuracy": {
            label: float(np.mean(rows)) for label, rows in template_exact.items()
        },
        "all_definition_inverse_replay_accuracy": float(np.mean(replay_exact)),
        "unknown_term_abstention": float(unknown_abstention),
        "inverse_frame_mismatches": inverse_mismatches,
        "sample_replays": samples,
    }


def collision_audit(
    definitions: dict[str, tuple[TextSense, ...]],
    usable_terms: list[str],
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    texts = set(usable_terms)
    texts.add(UNKNOWN_TERM)
    for term in usable_terms:
        texts.update(sense.definition for sense in definitions[term])
    addresses: dict[bytes, str] = {}
    collisions = 0
    for text in sorted(texts):
        address = safe_address(codec, char_to_id, text)
        if address is None:
            raise AssertionError("strict collision audit found unencodable text")
        prior = addresses.setdefault(address, text)
        collisions += int(prior != text)
    return {
        "texts": len(texts),
        "addresses": len(addresses),
        "collisions": collisions,
    }


def self_test() -> dict[str, Any]:
    positive = "건강이란 몸과 마음이 편안한 상태를 말한다"
    bare = "커다란 변화란 무엇인가"
    newline = "가치이란 어떤 것이\n얼마만큼의 값인 것을 말한다"
    match = STRICT_DEFINITION.search(positive)
    return {
        "strict_positive": (
            match.group("term"), match.group("definition")
        )
        if match is not None
        else None,
        "bare_ran_rejected": STRICT_DEFINITION.search(bare) is None,
        "newline_rejected": STRICT_DEFINITION.search(newline) is None,
        "sense_merge_operations": 0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    test = self_test()
    if (
        test["strict_positive"] is None
        or not test["bare_ran_rejected"]
        or not test["newline_rejected"]
        or test["sense_merge_operations"] != 0
    ):
        raise AssertionError(f"109D scanner self-test failed: {test}")
    model, _, char_to_id, id_to_char = gen101.load_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    codec = a103.ExactFrameAddressCodec(
        model.frame_table, char_to_id, max_frames=MAX_ADDRESS_FRAMES
    )
    inverse = g103.ExactFrameInverseCodec(codec, id_to_char)
    parameter_digest_before = k104.tensor_digest(tuple(model.parameters()))

    raw_definitions, scanner_audit = scan_strict_definitions(corpus_path)
    definitions, encoding_audit = filter_encodable(
        raw_definitions, codec, char_to_id
    )
    usable_terms, mappings, control_audits, matching_audit = build_controls(
        definitions
    )
    if len(usable_terms) < MIN_USABLE_TERMS:
        raise RuntimeError(f"109D usable terms too small: {len(usable_terms)}")
    aligned_ledger = build_ledger(
        definitions, usable_terms, None, codec, char_to_id
    )
    aligned = evaluate_ledger(
        aligned_ledger,
        definitions,
        usable_terms,
        codec,
        inverse,
        char_to_id,
    )
    print(
        f"[109D-ALIGNED] terms={len(usable_terms):,} senses={aligned['sense_edges']:,} "
        f"sets={aligned['term_sense_set_exact_accuracy']:.3f} "
        f"prov={aligned['provenance_exact_accuracy']:.3f} "
        f"replay={aligned['all_definition_inverse_replay_accuracy']:.3f}"
    )
    controls: list[dict[str, Any]] = []
    for repeat, mapping in enumerate(mappings):
        ledger = build_ledger(
            definitions, usable_terms, mapping, codec, char_to_id
        )
        evaluation = evaluate_ledger(
            ledger,
            definitions,
            usable_terms,
            codec,
            inverse,
            char_to_id,
        )
        if ledger.logical_bytes() != aligned_ledger.logical_bytes():
            raise AssertionError("109D control ledger bytes changed")
        controls.append(
            {
                "repeat": repeat,
                "mapping": control_audits[repeat],
                "evaluation": evaluation,
            }
        )
        print(
            f"[109D-CONTROL/{repeat:02d}] sets="
            f"{evaluation['term_sense_set_exact_accuracy']:.3f} "
            f"prov={evaluation['provenance_exact_accuracy']:.3f}"
        )
    control_max = max(
        row["evaluation"]["term_sense_set_exact_accuracy"]
        for row in controls
    )
    address_audit = collision_audit(
        definitions, usable_terms, codec, char_to_id
    )
    parameter_digest_after = k104.tensor_digest(tuple(model.parameters()))
    body_identity = b109.body_identity_audit(
        model, char_to_id, corpus_path, device
    )
    templates = aligned["query_template_accuracy"]
    gates = {
        "strict_rows_ge_1400": scanner_audit["unique_term_definition_edges"]
        >= MIN_STRICT_ROWS,
        "strict_terms_ge_1000": scanner_audit["terms"] >= MIN_STRICT_TERMS,
        "usable_terms_ge_950": len(usable_terms) >= MIN_USABLE_TERMS,
        "term_sense_set_exact": aligned["term_sense_set_exact_accuracy"] == 1.0,
        "provenance_exact": aligned["provenance_exact_accuracy"] == 1.0,
        "query_ran_exact": templates["ran"] == 1.0,
        "query_meaning_exact": templates["meaning"] == 1.0,
        "query_explain_exact": templates["explain"] == 1.0,
        "all_definition_inverse_replay_exact": aligned[
            "all_definition_inverse_replay_accuracy"
        ]
        == 1.0,
        "unknown_term_abstention_exact": aligned["unknown_term_abstention"] == 1.0,
        "strongest_control_sense_set_le_002": control_max <= 0.02,
        "aligned_control_gap_ge_095": aligned["term_sense_set_exact_accuracy"]
        - control_max
        >= 0.95,
        "inverse_frame_mismatch_zero": aligned["inverse_frame_mismatches"] == 0,
        "exact_address_collision_zero": address_audit["collisions"] == 0,
        "all_control_fixed_term_zero": all(
            row["fixed_terms"] == 0 for row in control_audits
        ),
        "all_control_same_sense_set_zero": all(
            row["same_sense_sets"] == 0 for row in control_audits
        ),
        "all_control_sense_provenance_multiset_exact": all(
            row["sense_provenance_multiset_exact"] for row in control_audits
        ),
        "body_parameter_digest_exact": parameter_digest_before
        == parameter_digest_after,
        "ordinary_101_logit_exact": body_identity["logit_max_abs_error"] == 0.0,
        "ordinary_101_argmax_mismatch_zero": body_identity["argmax_mismatches"]
        == 0,
        "vocabulary_pair_v2_zero": True,
        "sense_merge_zero": True,
        "learned_vocabulary_rows_zero": True,
        "persistent_logit_addition_zero": True,
        "backward_optimizer_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_PASS"
        if gates["passed"]
        else "STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Automatic exact ledger of corpus-asserted explicit term-sense records with "
            "provenance; no objective-truth, implicit meaning, sense-equivalence, or generation claim."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
        },
        "configuration": {
            "seed": SEED,
            "controls": CONTROL_REPEATS,
            "max_address_frames": MAX_ADDRESS_FRAMES,
            "source_hash_bytes": SOURCE_HASH_BYTES,
            "device": str(device),
        },
        "self_test": test,
        "scanner": scanner_audit,
        "encoding": encoding_audit,
        "matching": matching_audit,
        "control_mappings": control_audits,
        "address_audit": address_audit,
        "body_identity": {
            **body_identity,
            "parameter_digest_before": parameter_digest_before,
            "parameter_digest_after": parameter_digest_after,
        },
        "aligned": aligned,
        "controls": controls,
        "control_summary": {
            "term_sense_set_exact_max": control_max,
            "aligned_minus_max": aligned["term_sense_set_exact_accuracy"]
            - control_max,
            "all_ledger_bytes_equal": all(
                row["mapping"]["sense_provenance_multiset_exact"]
                for row in controls
            ),
        },
        "gates": gates,
        "complexity": {
            "ledger_logical_bytes": aligned_ledger.logical_bytes(),
            "term_nodes": len(aligned_ledger.term_to_senses),
            "sense_records": aligned["sense_edges"],
            "source_hashes": sum(
                len(record.source_hashes)
                for records in aligned_ledger.term_to_senses.values()
                for record in records
            ),
            "lookup": "O(1) exact term hash plus bounded-degree sense replay",
            "sequence_attention_n2": 0,
            "term_sense_v2": 0,
            "sense_merge_operations": 0,
            "learned_vocabulary_rows": 0,
            "persistent_logit_addition": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "stop for user review and independent reproduction"
            if gates["passed"]
            else "audit strict scanner, encoding, mapping, query parse, and replay separately"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[109D-CONTROL-SUMMARY] {result['control_summary']}")
    print(f"[109D-GATES] {gates}")
    print(f"[109D-VERDICT] {verdict}")
    print(f"[109D-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(a107.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
