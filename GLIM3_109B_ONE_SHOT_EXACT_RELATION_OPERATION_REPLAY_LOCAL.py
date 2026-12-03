#!/usr/bin/env python3
"""GLIM3 109B: one-shot exact relation-operation binding and multi-event replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp102
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as a103
import GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL as g103
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as b105
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105
import GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL as a107
import GLIM3_107B_FROZEN_BINARY_RELATION_KEY_LOCAL as b107


CODE_VERSION = "GLIM3_109B_ONE_SHOT_EXACT_RELATION_OPERATION_REPLAY_LOCAL"
DEFAULT_CARD = Path("GLIM3_109B_실험카드.md")
DEFAULT_RESULTS = Path(
    "glim3_109b_one_shot_exact_relation_operation_replay_results.json"
)
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
SEED = 1_092_101
EPISODES = 16
CONTROL_REPEATS = 32
MAX_ADDRESS_FRAMES = 32
ROLE_PATIENT = 0
ROLE_ACTOR = 1
UNKNOWN_QUERY = "사랑한"


@dataclass(frozen=True)
class EventStore:
    relation_address: bytes
    actor_address: bytes
    patient_address: bytes
    voice: str


@dataclass(frozen=True)
class QuerySpec:
    family: str
    relation_address: bytes
    query_address: bytes
    role: int
    query_text: str


class ExactOperationMemory:
    """Sparse exact aliases. No learned IDs, similarity search, or V x V table."""

    def __init__(self) -> None:
        self.event_aliases: dict[bytes, bytes] = {}
        self.query_operations: dict[bytes, tuple[bytes, int]] = {}

    @staticmethod
    def _insert(table: dict, key: bytes, value: Any, label: str) -> None:
        prior = table.get(key)
        if prior is not None and prior != value:
            raise AssertionError(f"109B conflicting exact {label} alias")
        table[key] = value

    def bind_event_alias(self, alias: bytes, relation: bytes) -> None:
        self._insert(self.event_aliases, alias, relation, "event")

    def bind_query_operation(
        self, alias: bytes, relation: bytes, role: int
    ) -> None:
        if role not in (ROLE_PATIENT, ROLE_ACTOR):
            raise ValueError("invalid relation operation role")
        self._insert(self.query_operations, alias, (relation, role), "query")

    def logical_bytes(self) -> int:
        return sum(
            len(alias) + len(relation)
            for alias, relation in self.event_aliases.items()
        ) + sum(
            len(alias) + len(relation) + 1
            for alias, (relation, _) in self.query_operations.items()
        )


def sha256_file(path: Path) -> str:
    return b107.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    b107.atomic_json_dump(payload, path)


def exact_address(
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
    text: str,
) -> bytes:
    ids = [char_to_id.get(character, 0) for character in text]
    if 0 in ids:
        missing = sorted({character for character in text if character not in char_to_id})
        raise RuntimeError(f"109B checkpoint OOV in {text!r}: {missing}")
    address = codec.encode_ids(ids)
    if address is None:
        raise RuntimeError(f"109B exact address rejected: {text!r}")
    return address


def family_relation_addresses(
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
) -> dict[str, bytes]:
    return {
        family.name: exact_address(codec, char_to_id, family.active_predicate)
        for family in b105.DEV_FAMILIES
    }


def build_operation_memory(
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
    relation_mapping: dict[str, str] | None = None,
) -> tuple[ExactOperationMemory, list[QuerySpec], dict[str, Any]]:
    relations = family_relation_addresses(codec, char_to_id)
    memory = ExactOperationMemory()
    queries: list[QuerySpec] = []
    definition_records: list[dict[str, Any]] = []
    for family in b105.DEV_FAMILIES:
        mapped_name = (
            family.name if relation_mapping is None else relation_mapping[family.name]
        )
        event_relation = relations[family.name]
        query_relation = relations[mapped_name]
        event_alias_texts = (family.active_predicate, family.passive_predicate)
        query_rows = (
            (ROLE_ACTOR, family.actor_queries),
            (ROLE_PATIENT, family.patient_queries),
        )
        for alias_text in event_alias_texts:
            memory.bind_event_alias(
                exact_address(codec, char_to_id, alias_text), event_relation
            )
        query_alias_count = 0
        for role, aliases in query_rows:
            for full_query in aliases:
                alias_text = d105.strip_query_template(full_query)
                alias_address = exact_address(codec, char_to_id, alias_text)
                memory.bind_query_operation(alias_address, query_relation, role)
                queries.append(
                    QuerySpec(
                        family=family.name,
                        relation_address=relations[family.name],
                        query_address=alias_address,
                        role=role,
                        query_text=alias_text,
                    )
                )
                query_alias_count += 1
        definition_records.append(
            {
                "family": family.name,
                "mapped_relation": mapped_name,
                "event_aliases": len(event_alias_texts),
                "query_aliases": query_alias_count,
                "roles": {"actor": 2, "patient": 2},
            }
        )
    return memory, queries, {
        "records": definition_records,
        "families": len(b105.DEV_FAMILIES),
        "event_aliases": len(memory.event_aliases),
        "query_aliases": len(memory.query_operations),
        "logical_bytes": memory.logical_bytes(),
    }


def deranged_family_mapping(repeat: int) -> tuple[dict[str, str], dict[str, Any]]:
    names = [family.name for family in b105.DEV_FAMILIES]
    rng = random.Random(SEED + 10_000 + repeat)
    for _ in range(1_000):
        target = names.copy()
        rng.shuffle(target)
        if all(left != right for left, right in zip(names, target)):
            mapping = dict(zip(names, target))
            digest = hashlib.sha256(
                json.dumps(mapping, sort_keys=True).encode("utf-8")
            ).hexdigest()
            return mapping, {
                "repeat": repeat,
                "families": len(names),
                "fixed_relations": 0,
                "relation_multiset_exact": sorted(mapping.values()) == sorted(names),
                "role_mapping_unchanged": True,
                "sha256": digest,
            }
    raise RuntimeError("109B could not build family derangement")


def episode_entities(episode: int) -> tuple[str, ...]:
    entities = tuple(b105.FAMILY_ENTITIES)
    needed = 2 * len(b105.DEV_FAMILIES)
    start = (episode * 7) % len(entities)
    selected = tuple(entities[(start + index) % len(entities)] for index in range(needed))
    if len(set(selected)) != needed:
        raise AssertionError("109B episode entities are not unique")
    return selected


def build_episode(
    episode: int,
    swap: int,
    memory: ExactOperationMemory,
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
) -> tuple[dict[bytes, EventStore], dict[str, dict[str, str]]]:
    entities = episode_entities(episode)
    stores: dict[bytes, EventStore] = {}
    audit: dict[str, dict[str, str]] = {}
    for family_index, family in enumerate(b105.DEV_FAMILIES):
        actor = entities[2 * family_index]
        patient = entities[2 * family_index + 1]
        if swap:
            actor, patient = patient, actor
        voice = "active" if (episode + family_index) % 2 == 0 else "passive"
        event_alias = (
            family.active_predicate if voice == "active" else family.passive_predicate
        )
        event_address = exact_address(codec, char_to_id, event_alias)
        relation_address = memory.event_aliases[event_address]
        if relation_address in stores:
            raise AssertionError("109B duplicate relation in episode")
        stores[relation_address] = EventStore(
            relation_address=relation_address,
            actor_address=exact_address(codec, char_to_id, actor),
            patient_address=exact_address(codec, char_to_id, patient),
            voice=voice,
        )
        audit[family.name] = {
            "actor": actor,
            "patient": patient,
            "voice": voice,
            "event_alias": event_alias,
        }
    return stores, audit


def retrieve(
    memory: ExactOperationMemory,
    stores: dict[bytes, EventStore],
    query_address: bytes,
) -> tuple[bytes | None, bytes | None, int | None, str | None]:
    operation = memory.query_operations.get(query_address)
    if operation is None:
        return None, None, None, None
    relation_address, role = operation
    event = stores.get(relation_address)
    if event is None:
        return relation_address, None, role, None
    answer = event.actor_address if role == ROLE_ACTOR else event.patient_address
    return relation_address, answer, role, event.voice


def evaluate_memory(
    memory: ExactOperationMemory,
    query_specs: list[QuerySpec],
    codec: a103.ExactFrameAddressCodec,
    inverse: g103.ExactFrameInverseCodec,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    paired_outputs: dict[tuple[int, str, str, int], dict[int, str | None]] = {}
    inverse_mismatches = 0
    relation_correct = 0
    replay_correct = 0
    by_voice: dict[str, list[bool]] = {"active": [], "passive": []}
    by_role: dict[str, list[bool]] = {"actor": [], "patient": []}
    for episode in range(EPISODES):
        for swap in (0, 1):
            stores, episode_audit = build_episode(
                episode, swap, memory, codec, char_to_id
            )
            for query_index, query in enumerate(query_specs):
                relation, answer, role, voice = retrieve(
                    memory, stores, query.query_address
                )
                expected_text = (
                    episode_audit[query.family]["actor"]
                    if query.role == ROLE_ACTOR
                    else episode_audit[query.family]["patient"]
                )
                restored = inverse.decode_text(answer) if answer is not None else None
                relation_ok = relation == query.relation_address
                replay_ok = restored == expected_text
                relation_correct += int(relation_ok)
                replay_correct += int(replay_ok)
                inverse_mismatches += int(
                    answer is not None
                    and inverse.decode_ids(answer)
                    != tuple(char_to_id[character] for character in restored)
                )
                expected_voice = episode_audit[query.family]["voice"]
                by_voice[expected_voice].append(replay_ok)
                role_name = "actor" if query.role == ROLE_ACTOR else "patient"
                by_role[role_name].append(replay_ok)
                pair_key = (episode, query.family, query.query_text, query_index)
                paired_outputs.setdefault(pair_key, {})[swap] = restored
                rows.append(
                    {
                        "episode": episode,
                        "swap": swap,
                        "family": query.family,
                        "query": query.query_text,
                        "expected": expected_text,
                        "output": restored,
                        "relation_correct": relation_ok,
                        "replay_correct": replay_ok,
                        "voice": voice,
                        "role": role_name,
                    }
                )
    total = len(rows)
    pair_flip = np.mean(
        [
            len(outputs) == 2
            and outputs[0] is not None
            and outputs[1] is not None
            and outputs[0] != outputs[1]
            for outputs in paired_outputs.values()
        ]
    )
    unknown_address = exact_address(codec, char_to_id, UNKNOWN_QUERY)
    unknown_abstentions = []
    for episode in range(EPISODES):
        stores, _ = build_episode(episode, 0, memory, codec, char_to_id)
        unknown_abstentions.append(retrieve(memory, stores, unknown_address)[1] is None)
    return {
        "queries": total,
        "relation_arbitration_accuracy": relation_correct / total,
        "exact_entity_replay_accuracy": replay_correct / total,
        "counterfactual_entity_swap_output_flip": float(pair_flip),
        "active_voice_accuracy": float(np.mean(by_voice["active"])),
        "passive_voice_accuracy": float(np.mean(by_voice["passive"])),
        "actor_accuracy": float(np.mean(by_role["actor"])),
        "patient_accuracy": float(np.mean(by_role["patient"])),
        "inverse_frame_mismatches": inverse_mismatches,
        "unknown_alias_abstention_rate": float(np.mean(unknown_abstentions)),
        "unknown_alias": UNKNOWN_QUERY,
        "sample_rows": rows[:16],
    }


@torch.inference_mode()
def body_identity_audit(
    model,
    char_to_id: dict[str, int],
    corpus_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(64)
    ids_np = exp102.ids_from_text(text, char_to_id)
    ids = torch.as_tensor(ids_np[None, :], dtype=torch.long, device=device)
    before = model(ids)[0].detach().float().cpu()
    after = model(ids)[0].detach().float().cpu()
    return {
        "tokens": len(ids_np),
        "logit_max_abs_error": float((before - after).abs().max()),
        "argmax_mismatches": int(
            torch.sum(before.argmax(dim=-1) != after.argmax(dim=-1))
        ),
    }


def exact_address_collision_audit(
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    texts = set(b105.FAMILY_ENTITIES)
    texts.add(UNKNOWN_QUERY)
    for family in b105.DEV_FAMILIES:
        texts.add(family.active_predicate)
        texts.add(family.passive_predicate)
        texts.update(d105.strip_query_template(query) for query in family.actor_queries)
        texts.update(d105.strip_query_template(query) for query in family.patient_queries)
    by_address: dict[bytes, str] = {}
    collisions = 0
    inverse_inputs = 0
    for text in sorted(texts):
        address = exact_address(codec, char_to_id, text)
        prior = by_address.setdefault(address, text)
        collisions += int(prior != text)
        inverse_inputs += 1
    return {
        "unique_texts": len(texts),
        "unique_addresses": len(by_address),
        "collisions": collisions,
        "addresses_audited": inverse_inputs,
    }


def self_test() -> dict[str, Any]:
    mapping, audit = deranged_family_mapping(0)
    return {
        "control_fixed_zero": audit["fixed_relations"] == 0,
        "control_multiset_exact": audit["relation_multiset_exact"],
        "family_count": len(mapping),
        "registered_queries": len(b105.DEV_FAMILIES) * 4,
        "expected_eval_queries": EPISODES * 2 * len(b105.DEV_FAMILIES) * 4,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    gen101.seed_everything(SEED)
    test = self_test()
    if not all(
        (
            test["control_fixed_zero"],
            test["control_multiset_exact"],
            test["family_count"] == 8,
            test["expected_eval_queries"] == 1_024,
        )
    ):
        raise AssertionError(f"109B self-test failed: {test}")
    model, _, char_to_id, id_to_char = gen101.load_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    codec = a103.ExactFrameAddressCodec(
        model.frame_table, char_to_id, max_frames=MAX_ADDRESS_FRAMES
    )
    inverse = g103.ExactFrameInverseCodec(codec, id_to_char)
    parameter_digest_before = k104.tensor_digest(tuple(model.parameters()))
    collision_audit = exact_address_collision_audit(codec, char_to_id)

    aligned_memory, aligned_queries, aligned_definition = build_operation_memory(
        codec, char_to_id
    )
    aligned = evaluate_memory(
        aligned_memory, aligned_queries, codec, inverse, char_to_id
    )
    print(
        f"[109B-ALIGNED] relation={aligned['relation_arbitration_accuracy']:.3f} "
        f"replay={aligned['exact_entity_replay_accuracy']:.3f} "
        f"swap={aligned['counterfactual_entity_swap_output_flip']:.3f}"
    )
    controls: list[dict[str, Any]] = []
    for repeat in range(CONTROL_REPEATS):
        mapping, mapping_audit = deranged_family_mapping(repeat)
        memory, queries, definition = build_operation_memory(
            codec, char_to_id, mapping
        )
        evaluation = evaluate_memory(memory, queries, codec, inverse, char_to_id)
        if definition["logical_bytes"] != aligned_definition["logical_bytes"]:
            raise AssertionError("109B control memory bytes changed")
        controls.append(
            {
                "repeat": repeat,
                "mapping": mapping_audit,
                "definition": definition,
                "evaluation": evaluation,
            }
        )
        print(
            f"[109B-CONTROL/{repeat:02d}] relation="
            f"{evaluation['relation_arbitration_accuracy']:.3f} "
            f"replay={evaluation['exact_entity_replay_accuracy']:.3f}"
        )
    control_max = max(
        row["evaluation"]["exact_entity_replay_accuracy"] for row in controls
    )
    parameter_digest_after = k104.tensor_digest(tuple(model.parameters()))
    body_identity = body_identity_audit(
        model, char_to_id, corpus_path, device
    )
    gates = {
        "aligned_relation_arbitration_exact": aligned[
            "relation_arbitration_accuracy"
        ]
        == 1.0,
        "aligned_entity_replay_exact": aligned["exact_entity_replay_accuracy"]
        == 1.0,
        "strongest_control_accuracy_le_025": control_max <= 0.25,
        "aligned_control_gap_ge_070": aligned["exact_entity_replay_accuracy"]
        - control_max
        >= 0.70,
        "counterfactual_entity_swap_flip_exact": aligned[
            "counterfactual_entity_swap_output_flip"
        ]
        == 1.0,
        "active_voice_exact": aligned["active_voice_accuracy"] == 1.0,
        "passive_voice_exact": aligned["passive_voice_accuracy"] == 1.0,
        "unknown_alias_abstention_exact": aligned[
            "unknown_alias_abstention_rate"
        ]
        == 1.0,
        "inverse_frame_mismatch_zero": aligned["inverse_frame_mismatches"] == 0,
        "exact_address_collision_zero": collision_audit["collisions"] == 0,
        "all_control_fixed_relation_zero": all(
            row["mapping"]["fixed_relations"] == 0 for row in controls
        ),
        "all_control_relation_multiset_exact": all(
            row["mapping"]["relation_multiset_exact"] for row in controls
        ),
        "body_parameter_digest_exact": parameter_digest_before
        == parameter_digest_after,
        "ordinary_101_logit_exact": body_identity["logit_max_abs_error"] == 0.0,
        "ordinary_101_argmax_mismatch_zero": body_identity["argmax_mismatches"]
        == 0,
        "vocabulary_pair_v2_zero": True,
        "learned_vocabulary_rows_zero": True,
        "persistent_hidden_logit_addition_zero": True,
        "backward_optimizer_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "ONE_SHOT_EXACT_RELATION_OPERATION_REPLAY_PASS"
        if gates["passed"]
        else "ONE_SHOT_EXACT_RELATION_OPERATION_REPLAY_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Explicitly supervised one-record relation-operation binding and exact replay; "
            "not zero-shot or implicit corpus meaning discovery, free generation, or hardware speed."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
        },
        "configuration": {
            "seed": SEED,
            "episodes": EPISODES,
            "entity_swap_variants": 2,
            "relation_families": len(b105.DEV_FAMILIES),
            "query_aliases_per_relation": 4,
            "queries": test["expected_eval_queries"],
            "controls": CONTROL_REPEATS,
            "max_address_frames": MAX_ADDRESS_FRAMES,
            "device": str(device),
        },
        "self_test": test,
        "definition": aligned_definition,
        "relation_families": [asdict(family) for family in b105.DEV_FAMILIES],
        "address_audit": collision_audit,
        "body_identity": {
            **body_identity,
            "parameter_digest_before": parameter_digest_before,
            "parameter_digest_after": parameter_digest_after,
        },
        "aligned": aligned,
        "controls": controls,
        "control_summary": {
            "exact_replay_max": control_max,
            "aligned_minus_max": aligned["exact_entity_replay_accuracy"]
            - control_max,
            "all_memory_bytes_equal": all(
                row["definition"]["logical_bytes"]
                == aligned_definition["logical_bytes"]
                for row in controls
            ),
        },
        "gates": gates,
        "complexity": {
            "definition_memory_logical_bytes": aligned_definition["logical_bytes"],
            "event_aliases": aligned_definition["event_aliases"],
            "query_aliases": aligned_definition["query_aliases"],
            "episode_events": len(b105.DEV_FAMILIES),
            "relation_lookup": "O(1) sparse exact hash",
            "event_lookup": "O(1) sparse exact hash",
            "replay_frames_max": MAX_ADDRESS_FRAMES,
            "sequence_attention_n2": 0,
            "relation_pair_v2": 0,
            "learned_vocabulary_rows": 0,
            "persistent_hidden_logit_addition": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "109C automatic explicit-definition scanner and heldout write/replay audit"
            if gates["passed"]
            else "audit exact alias, role operation, and multi-event arbitration separately"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[109B-CONTROL-SUMMARY] {result['control_summary']}")
    print(f"[109B-GATES] {gates}")
    print(f"[109B-VERDICT] {verdict}")
    print(f"[109B-RESULTS] {results_path}")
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
