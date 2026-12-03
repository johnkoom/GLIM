#!/usr/bin/env python3
"""GLIM3 103G: exact inverse-frame ceiling for natural S/O events."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as addr
import GLIM3_103B_DIRECTED_RELATION_MEMORY_LOCAL as rel


CODE_VERSION = "GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_RESULTS = Path("glim3_103g_exact_frame_role_reconstruction_results.json")
MAX_AUDIT_EVENTS = 16_384
SEED = 103_7101

MIN_EVENTS = 4_096
MIN_ELIGIBLE_DECODE_COVERAGE = 0.95
EXACT_SEQUENCE_GATE = 1.0
MAX_SWAP_CONTROL_ACCURACY = 0.05
MAX_ROLL_CONTROL_ACCURACY = 0.05


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


class ExactFrameInverseCodec:
    """Inverse of the 103A length byte plus packed 58-bit frame sequence."""

    def __init__(self, codec: addr.ExactFrameAddressCodec, id_to_char: dict[int, str]):
        self.id_to_char = id_to_char
        self.bytes_to_id = {
            codec.frame_bytes[token_id].tobytes(): token_id
            for token_id in range(1, len(codec.frame_bytes))
        }
        if len(self.bytes_to_id) != len(codec.frame_bytes) - 1:
            raise AssertionError("valid GLIM frames are not injective")

    def decode_ids(self, key: bytes) -> tuple[int, ...]:
        if not key:
            raise ValueError("empty exact address")
        length = int(key[0])
        payload = key[1:]
        if length < 1 or len(payload) != length * 8:
            raise ValueError("malformed exact GLIM-frame address")
        decoded = []
        for offset in range(0, len(payload), 8):
            token_id = self.bytes_to_id.get(payload[offset : offset + 8])
            if token_id is None:
                raise KeyError("address contains a frame outside the checkpoint vocabulary")
            decoded.append(token_id)
        return tuple(decoded)

    def decode_text(self, key: bytes) -> str:
        return "".join(self.id_to_char[token_id] for token_id in self.decode_ids(key))


def synthetic_self_test(
    codec: addr.ExactFrameAddressCodec,
    inverse: ExactFrameInverseCodec,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    phrases = ("철수", "영희", "인공지능", "서울")
    decoded = {}
    for phrase in phrases:
        key = codec.encode_ids(char_to_id[character] for character in phrase)
        if key is None:
            raise AssertionError(f"synthetic address rejected: {phrase}")
        restored = inverse.decode_text(key)
        if restored != phrase:
            raise AssertionError(f"inverse mismatch: {phrase}->{restored}")
        decoded[phrase] = restored
    return {
        "phrases": decoded,
        "exact": True,
        "external_model": None,
        "trainable_parameters": 0,
        "backward_calls": 0,
    }


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    model, _, char_to_id, id_to_char = gen.load_checkpoint(checkpoint_path, device)
    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    inverse = ExactFrameInverseCodec(codec, id_to_char)
    self_test = synthetic_self_test(codec, inverse, char_to_id)
    print(f"[103G-SELF-TEST] {self_test}")
    if args.self_test:
        return {"self_test": self_test}

    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(addr.VAL_END)
    val_text = text[addr.VAL_START : addr.VAL_END]
    val_ids = exp.ids_from_text(val_text, char_to_id)
    mention_scanner = addr.MentionScanner(codec, char_to_id)
    relation_scanner = rel.DirectedRelationScanner(mention_scanner, char_to_id)
    mentions = list(mention_scanner.mentions(val_text, val_ids))
    all_events = list(relation_scanner.events(val_text, val_ids))
    events = all_events[: args.max_events]
    sentence_ends = int(relation_scanner.close_lut[val_ids].sum())

    decoded_subject: list[str | None] = []
    decoded_object: list[str | None] = []
    failures = 0
    for event in events:
        try:
            subject = inverse.decode_text(event.subject_key)
            object_ = inverse.decode_text(event.object_key)
        except (ValueError, KeyError):
            subject = None
            object_ = None
            failures += 1
        decoded_subject.append(subject)
        decoded_object.append(object_)

    subject_exact = np.asarray(
        [value == event.subject_text for value, event in zip(decoded_subject, events)]
    )
    object_exact = np.asarray(
        [value == event.object_text for value, event in zip(decoded_object, events)]
    )
    both_exact = subject_exact & object_exact
    swap_correct = np.asarray(
        [
            subject == event.object_text and object_ == event.subject_text
            for subject, object_, event in zip(decoded_subject, decoded_object, events)
        ]
    )
    rolled_subject = np.roll(np.asarray(decoded_subject, dtype=object), 1)
    rolled_object = np.roll(np.asarray(decoded_object, dtype=object), 1)
    rolled_correct = np.asarray(
        [
            subject == event.subject_text and object_ == event.object_text
            for subject, object_, event in zip(rolled_subject, rolled_object, events)
        ]
    )
    eligible_coverage = 1.0 - failures / max(len(events), 1)
    exact_sequence_accuracy = float(both_exact.mean()) if len(events) else 0.0
    swap_accuracy = float(swap_correct.mean()) if len(events) else 1.0
    roll_accuracy = float(rolled_correct.mean()) if len(events) else 1.0
    gates = {
        "enough_natural_events": len(events) >= MIN_EVENTS,
        "eligible_decode_coverage": eligible_coverage
        >= MIN_ELIGIBLE_DECODE_COVERAGE,
        "exact_frame_sequence": exact_sequence_accuracy >= EXACT_SEQUENCE_GATE,
        "swap_control_rejected": swap_accuracy <= MAX_SWAP_CONTROL_ACCURACY,
        "roll_control_rejected": roll_accuracy <= MAX_ROLL_CONTROL_ACCURACY,
    }
    passed = all(gates.values())
    verdict = (
        "EXACT_FRAME_ROLE_RECONSTRUCTION_PASS"
        if passed
        else "EXACT_FRAME_ROLE_RECONSTRUCTION_FAIL"
    )
    natural_sentence_coverage = len(all_events) / max(sentence_ends, 1)
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Verify that natural exact S/O addresses can be inverted to the original "
            "GLIM frame sequence before learning a query selector."
        ),
        "experiment_card": {
            "question": "Is the exact-address write/read/reconstruction path lossless?",
            "invariant": "101 frame table, vocabulary, 45M-50M holdout, scanners",
            "branch": "Deterministic inverse of the 103A exact GLIM-frame address",
            "control": "S/O swap and one-event address roll",
            "metrics": "eligible coverage, exact sequence accuracy, natural event density",
            "gate": (
                "at least 4096 events, >=95% eligible decode, 100% exact sequence, "
                "swap/roll controls <=5%"
            ),
            "claim_boundary": (
                "A pass proves lossless storage and output reconstruction only, not "
                "query understanding or semantic learning."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus": str(corpus_path),
            "validation_region": [addr.VAL_START, addr.VAL_END],
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "max_audit_events": args.max_events,
            "trainable_parameters": 0,
            "backward_calls": 0,
            "packed_xnor_executed": 0,
        },
        "self_test": self_test,
        "natural_scan": {
            "mentions": len(mentions),
            "directed_relation_events_total": len(all_events),
            "sentence_ends": sentence_ends,
            "events_per_sentence_end": natural_sentence_coverage,
            "audited_events": len(events),
        },
        "reconstruction": {
            "decode_failures": failures,
            "eligible_decode_coverage": eligible_coverage,
            "subject_exact_accuracy": float(subject_exact.mean()),
            "object_exact_accuracy": float(object_exact.mean()),
            "both_roles_exact_accuracy": exact_sequence_accuracy,
            "swapped_role_exact_accuracy": swap_accuracy,
            "rolled_event_exact_accuracy": roll_accuracy,
        },
        "gates": gates,
        "verdict": verdict,
        "query_selector_authorized": passed,
        "colab_authorized": False,
    }
    exp.atomic_json_dump(result, results_path)
    print(
        f"[103G-NATURAL] mentions={len(mentions):,} events={len(all_events):,} "
        f"ends={sentence_ends:,} event/end={natural_sentence_coverage:.3%}"
    )
    print(
        f"[103G-RECON] coverage={eligible_coverage:.3%} exact={exact_sequence_accuracy:.3%} "
        f"swap={swap_accuracy:.3%} roll={roll_accuracy:.3%}"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--max-events", type=int, default=MAX_AUDIT_EVENTS)
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    run(args)


if __name__ == "__main__":
    main()
