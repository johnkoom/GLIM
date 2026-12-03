#!/usr/bin/env python3
"""GLIM3 136: [400M,450M) 새 자연사건에서 134~135 종단을 재현한다."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_114B_RAW4_GLEOM_RELATION_SEALED_LOCAL as b114
import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118
import GLIM3_119_RECURRENCE_CERTIFIED_EVENT_LEDGER_PREFLIGHT as s119
import GLIM3_121A_114D_FROZEN_101_FINITE_CASHIN_LOCAL as a121
import GLIM3_128_GLOBAL_YIELD as g128
import GLIM3_129_NATURAL_BINARY_EVENT_GRAPH as g129
import GLIM3_134_NATURAL_EVENT_INSTANCE_ROLE_READ as g134
import GLIM3_135_NATURAL_ROLE_101_SPLIT_LANE_CASHIN as g135


CODE_VERSION = "GLIM3_136_INDEPENDENT_TIME_NATURAL_E2E_REPLICATION_V1"
REGION_START = 400_000_000
REGION_END = 450_000_000
MIN_T1 = 8_000
MIN_UNIQUE_NOVEL = 8_000

CARD = Path("GLIM3_136_독립시간구간_자연종단재현_실험카드.md")
QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")
OLD_LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")
CHECKPOINT = Path(k104.DEFAULT_CHECKPOINT)
CORPUS = Path(b114.DEFAULT_CORPUS)
NEW_LEDGER = Path("glim3_136_independent_time_event_ledger.jsonl")
RESULTS = Path("glim3_136_independent_time_natural_e2e_results.json")


def atomic_text(text: str, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(payload: Any, path: Path) -> None:
    atomic_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", path)


def extract_independent_events() -> tuple[list[dict[str, Any]], dict[str, int]]:
    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])
    old_rows = g134.load_jsonl(OLD_LEDGER)
    old_hashes = {row["sentence_sha256"] for row in old_rows}
    raw = []
    classification_mismatches = 0
    scanned = 0
    for ordinal, sentence in enumerate(
        s119.iter_sentences(CORPUS, REGION_START, REGION_END)
    ):
        scanned += 1
        tier, distance = g128.classify(sentence, qualified)
        event = g129.extract_t1(sentence, qualified)
        if tier == "T1_confident":
            if event is None or event["distance"] != distance:
                classification_mismatches += 1
            else:
                event["ordinal"] = ordinal
                raw.append(event)
        elif event is not None:
            classification_mismatches += 1

    unique_by_hash: dict[str, dict[str, Any]] = {}
    for event in raw:
        unique_by_hash.setdefault(event["sentence_sha256"], event)
    unique = list(unique_by_hash.values())
    old_overlap_before_exclusion = sum(
        event["sentence_sha256"] in old_hashes for event in unique
    )
    novel = [
        event for event in unique if event["sentence_sha256"] not in old_hashes
    ]
    for event in novel:
        event["subject_address_hex"] = a104.exact_word_address(
            event["subject"]
        ).hex()
        event["object_address_hex"] = a104.exact_word_address(
            event["object"]
        ).hex()
    remaining_overlap = sum(
        event["sentence_sha256"] in old_hashes for event in novel
    )
    audit = {
        "scanned_finite_sentences": scanned,
        "raw_t1_events": len(raw),
        "classification_mismatches": classification_mismatches,
        "unique_t1_events": len(unique),
        "within_region_duplicates": len(raw) - len(unique),
        "old_hash_overlap_removed": old_overlap_before_exclusion,
        "novel_unique_events": len(novel),
        "remaining_old_hash_overlap": remaining_overlap,
    }
    return novel, audit


def run() -> dict[str, Any]:
    started = time.perf_counter()
    novel, extraction = extract_independent_events()
    prepared, address_audit = g134.prepare(novel)
    atomic_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in prepared)
        + "\n",
        NEW_LEDGER,
    )

    if a104.sha256_file(CHECKPOINT) != a121.EXPECTED_101_CHECKPOINT_SHA256:
        raise RuntimeError("101 checkpoint seal mismatch")
    device = k104.configure_device(False)
    k104.seed_all(g135.SEED)
    model, probe, char2idx, idx2char, frame_table, checkpoint_anchor = (
        k104.load_anchor(str(CHECKPOINT), device)
    )
    del probe
    before_digest = a121.model_digest(model)

    all_episodes = [
        prepared[index:index + g135.WIDTH]
        for index in range(0, len(prepared) - g135.WIDTH + 1, g135.WIDTH)
    ]
    labels = " 목적어 주어 "
    eligible = [
        episode for episode in all_episodes
        if g135.text_in_vocab(labels, char2idx)
        and all(
            g135.text_in_vocab(row[role], char2idx)
            for row in episode for role in ("predicate", "subject", "object")
        )
    ]
    selected = eligible[:g135.EPISODES]
    if len(selected) < g135.EPISODES:
        raise RuntimeError(
            f"preflight eligible episodes {len(selected)} < {g135.EPISODES}"
        )
    rows = g135.build_queries(selected)
    base_predictions = g135.base_teacher_forced_predictions(
        rows, model, char2idx, idx2char, device
    )
    base_metrics = g135.arm_metrics(rows, base_predictions)
    aligned_predictions = g135.split_lane_predictions(
        base_predictions, [row["aligned_replay"] for row in rows]
    )
    aligned_metrics = g135.arm_metrics(rows, aligned_predictions)
    controls = []
    for control_index in range(g135.CONTROL_REPEATS):
        predictions = g135.split_lane_predictions(
            base_predictions,
            [row["control_replays"][control_index] for row in rows],
        )
        controls.append({
            "control_index": control_index,
            **g135.arm_metrics(rows, predictions),
        })
    strongest = max(controls, key=lambda control: control["exact_answer"])

    ordinary = a121.ordinary_preservation(
        model, char2idx, idx2char, frame_table, CORPUS, device
    )
    generation = g135.generation_preservation(
        model, char2idx, idx2char, device
    )
    after_digest = a121.model_digest(model)
    gain_base = aligned_metrics["exact_answer"] - base_metrics["exact_answer"]
    gain_control = aligned_metrics["exact_answer"] - strongest["exact_answer"]

    gates = {
        "G1_new_t1_yield": (
            extraction["raw_t1_events"] >= MIN_T1
            and extraction["novel_unique_events"] >= MIN_UNIQUE_NOVEL
        ),
        "G2_independence_and_address_integrity": (
            extraction["classification_mismatches"] == 0
            and extraction["remaining_old_hash_overlap"] == 0
            and address_audit["collisions"] == 0
            and address_audit["inverse_mismatches"] == 0
            and address_audit["source_address_mismatches"] == 0
        ),
        "G3_scale_and_geometry": (
            len(eligible) >= g135.GATES["minimum_eligible_episodes"]
            and len(selected) == g135.EPISODES
            and len(rows) == g135.GATES["expected_queries"]
        ),
        "G4_aligned_and_each_direction": (
            aligned_metrics["exact_answer"] >= g135.GATES["minimum_aligned_exact"]
            and all(
                aligned_metrics["by_direction"][direction]["exact_answer"]
                >= g135.GATES["minimum_each_direction_exact"]
                for direction in ("S_TO_O", "O_TO_S")
            )
        ),
        "G5_gains_over_controls": (
            gain_base >= g135.GATES["minimum_gain_over_base"]
            and gain_control >= g135.GATES["minimum_gain_over_control"]
        ),
        "G6_ordinary_generation_digest_exact": (
            ordinary["bpc_delta"] == 0.0
            and ordinary["logit_max_error"] == 0.0
            and ordinary["argmax_mismatch"] == 0
            and generation["all_exact"]
            and before_digest == after_digest
        ),
    }
    passed = all(gates.values())
    payload = {
        "code_version": CODE_VERSION,
        "verdict": (
            "136_INDEPENDENT_TIME_NATURAL_E2E_REPLICATION_PASS"
            if passed else "136_INDEPENDENT_TIME_NATURAL_E2E_REPLICATION_FAIL"
        ),
        "passed": passed,
        "elapsed_seconds": time.perf_counter() - started,
        "device": str(device),
        "region": [REGION_START, REGION_END],
        "discovery_region": [450_000_000, 500_000_000],
        "provenance": {
            "card_sha256": a104.sha256_file(CARD),
            "qualified_sha256": a104.sha256_file(QUALIFIED),
            "old_ledger_sha256": a104.sha256_file(OLD_LEDGER),
            "checkpoint_sha256": a104.sha256_file(CHECKPOINT),
            "corpus_sha256": a104.sha256_file(CORPUS),
            "new_ledger": str(NEW_LEDGER.resolve()),
            "new_ledger_sha256": a104.sha256_file(NEW_LEDGER),
        },
        "extraction": extraction,
        "address_audit": address_audit,
        "preflight": {
            "eight_event_episodes": len(all_episodes),
            "vocabulary_eligible_episodes": len(eligible),
            "selected_episodes": len(selected),
            "queries": len(rows),
        },
        "arms": {
            "base_101": base_metrics,
            "aligned_split_lane": aligned_metrics,
            "strongest_control": strongest,
            "all_control_exact": [control["exact_answer"] for control in controls],
        },
        "deltas": {
            "aligned_minus_base": gain_base,
            "aligned_minus_strongest_control": gain_control,
        },
        "ordinary_preservation": ordinary,
        "generation_preservation": generation,
        "model_digest_unchanged": before_digest == after_digest,
        "checkpoint_anchor": checkpoint_anchor,
        "gates": gates,
        "gate_thresholds": {
            "minimum_t1": MIN_T1,
            "minimum_novel_unique": MIN_UNIQUE_NOVEL,
            **g135.GATES,
        },
        "claim_boundary": [
            "겹치지 않는 원문 시간구간에서 134 read와 135 cash-in을 재현",
            "새 구간 scanner 사람정밀도는 재측정하지 않음",
            "정확주소 사건기억 자산이며 미본 의미합성이나 101 내부학습 주장이 아님",
        ],
    }
    atomic_json(payload, RESULTS)
    return payload


if __name__ == "__main__":
    result = run()
    print(f"[136] {result['verdict']} device={result['device']}")
    ext = result["extraction"]
    print(
        f"  scanned={ext['scanned_finite_sentences']:,} raw_t1={ext['raw_t1_events']:,} "
        f"novel={ext['novel_unique_events']:,} removed_old={ext['old_hash_overlap_removed']:,}"
    )
    pre = result["preflight"]
    print(
        f"  episodes={pre['eight_event_episodes']:,} eligible={pre['vocabulary_eligible_episodes']:,} "
        f"selected={pre['selected_episodes']} queries={pre['queries']:,}"
    )
    arms = result["arms"]
    print(
        f"  exact base={arms['base_101']['exact_answer']:.3%} "
        f"aligned={arms['aligned_split_lane']['exact_answer']:.3%} "
        f"control={arms['strongest_control']['exact_answer']:.3%}"
    )
    print(
        f"  gains base={result['deltas']['aligned_minus_base']:+.3%} "
        f"control={result['deltas']['aligned_minus_strongest_control']:+.3%}"
    )
    for name, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {name}")
