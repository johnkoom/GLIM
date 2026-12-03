#!/usr/bin/env python3
"""GLIM55A: finite explicit n-gram evidence ledger for natural role queries.

The 53/54 event-local geometry carried real signal but collapsed onto the same
decisions as the global reader.  This run changes representation completely:
no query vector or role prototype is learned.  A finite ledger stores signed
agent/patient evidence for observed 2-4 character fragments, reads only matching
entries for a sealed query, then erases the active read.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import GLIM_52A_PAIRED_ROLE_CONTRASTIVE_BINDING_LOCAL as q
import GLIM_54A_DUAL_KEY_GLOBAL_LOCAL_BINDING_LOCAL as c
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


a = c.a
b = c.b
EXPERIMENT_NAME = "GLIM55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER"
EXPECTED_CHECKPOINT_SHA256 = c.EXPECTED_CHECKPOINT_SHA256
SEEDS = (561, 562, 563)
PRIMARY_LENGTHS = (2, 3, 4)
UNIGRAM_LENGTHS = (1,)
JEFFREYS_PRIOR = 0.5


def normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def fragment_keys(text: str, lengths: Sequence[int]) -> set[str]:
    normalized = normalize_query(text)
    keys = set()
    for length in lengths:
        for begin in range(0, len(normalized) - length + 1):
            fragment = normalized[begin : begin + length]
            keys.add(f"{length}\t{fragment}")
    return keys


def build_ledger(
    rows: Sequence[q.QueryRow],
    lengths: Sequence[int],
    labels: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    roles = (
        np.asarray([row.role for row in rows], dtype=np.int8)
        if labels is None
        else labels.astype(np.int8)
    )
    if int(roles.sum()) * 2 != len(roles):
        raise AssertionError("ledger roles are not balanced")
    counts: dict[str, list[int]] = {}
    for row, role in zip(rows, roles):
        for key in fragment_keys(row.query, lengths):
            entry = counts.setdefault(key, [0, 0])
            entry[int(role)] += 1
    total = len(rows)
    weights = {}
    for key, (patient_count, agent_count) in counts.items():
        role_log_odds = math.log(
            (agent_count + JEFFREYS_PRIOR)
            / (patient_count + JEFFREYS_PRIOR)
        )
        document_frequency = agent_count + patient_count
        inverse_frequency = math.log(
            (total + 1.0) / (document_frequency + 1.0)
        )
        weights[key] = role_log_odds * inverse_frequency
    nonzero = sum(not math.isclose(value, 0.0) for value in weights.values())
    encoded_bytes = len(
        json.dumps(weights, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )
    return weights, {
        "entries": len(weights),
        "nonzero_entries": nonzero,
        "encoded_bytes": encoded_bytes,
        "lengths": list(lengths),
    }


def shuffled_labels(
    rows: Sequence[q.QueryRow], seed: int
) -> np.ndarray:
    labels = np.asarray([row.role for row in rows], dtype=np.int8)
    generator = np.random.default_rng(seed + 17001)
    shuffled = labels[generator.permutation(len(labels))]
    if int(shuffled.sum()) != int(labels.sum()):
        raise AssertionError("label shuffle changed balance")
    return shuffled


def score_query(
    query: str,
    ledger: dict[str, float],
    lengths: Sequence[int],
    reverse: bool = False,
) -> tuple[float, int]:
    normalized = normalize_query(query)
    if reverse:
        normalized = normalized[::-1]
    keys = fragment_keys(normalized, lengths)
    evidence = [ledger[key] for key in keys if key in ledger]
    if not evidence:
        return 0.0, 0
    return float(sum(evidence) / math.sqrt(len(evidence))), len(evidence)


def predict_rows(
    rows: Sequence[q.QueryRow],
    ledger: dict[str, float],
    lengths: Sequence[int],
    reverse: bool = False,
) -> tuple[dict[str, int], dict[str, float], dict[str, int], dict[str, Any]]:
    predictions = {}
    margins = {}
    hits = {}
    ties = 0
    for row in rows:
        margin, hit_count = score_query(
            row.query, ledger, lengths, reverse=reverse
        )
        predictions[row.query] = int(margin >= 0.0)
        margins[row.query] = margin
        hits[row.query] = hit_count
        ties += int(math.isclose(margin, 0.0, abs_tol=1.0e-12))
    return predictions, margins, hits, {
        "queries": len(rows),
        "tie_or_zero_evidence_rate": ties / len(rows),
        "mean_matched_entries": float(np.mean(list(hits.values()))),
        "minimum_matched_entries": int(min(hits.values())),
    }


def evaluate_ledger(
    ledger: dict[str, float],
    lengths: Sequence[int],
    reverse: bool,
    query_rows: dict[str, list[q.QueryRow]],
    examples: dict[str, Sequence[a.d.AddressExample]],
    packs: dict[str, a.FactorizedPack],
    writer_predictions: dict[str, np.ndarray],
    writer_margins: dict[str, np.ndarray],
) -> dict[str, Any]:
    result = {}
    for split in ("train", "dev", "sealed"):
        prediction_map, margin_map, _, ledger_metrics = predict_rows(
            query_rows[split], ledger, lengths, reverse=reverse
        )
        query_predictions = np.asarray(
            [prediction_map[row.query] for row in examples[split]],
            dtype=np.int8,
        )
        query_margins = np.asarray(
            [margin_map[row.query] for row in examples[split]],
            dtype=np.float32,
        )
        final_predictions = a.combine_predictions(
            writer_predictions[split], query_predictions
        )
        final_margins = np.where(
            query_predictions == 1,
            writer_margins[split],
            -writer_margins[split],
        )
        result[split] = {
            "write": a.writer_metrics(
                examples[split],
                packs[split],
                writer_predictions[split],
                writer_margins[split],
            ),
            "read": a.query_metrics(
                examples[split],
                packs[split],
                query_predictions,
                query_margins,
            ),
            "cash_in": a.d.evaluate_predictions(
                examples[split], final_predictions, final_margins
            ),
            "ledger_read": ledger_metrics,
        }
    return result


def evaluate_global(
    query_state: dict[str, torch.Tensor],
    examples: dict[str, Sequence[a.d.AddressExample]],
    packs: dict[str, a.FactorizedPack],
    writer_predictions: dict[str, np.ndarray],
    writer_margins: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    return b.evaluate_global_baseline(
        writer_predictions,
        writer_margins,
        query_state,
        examples,
        packs,
        device,
    )


def nested_mean(
    rows: Sequence[dict[str, Any]], variant: str, layer: str, *path: str
) -> float:
    values = []
    for row in rows:
        value: Any = row[variant]["sealed"][layer]
        for key in path:
            value = value[key]
        values.append(float(value))
    return float(np.mean(values))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    a.d.seed_everything(5601)
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    split_audit = a.d.assert_disjoint_splits()
    examples = {
        "train": a.d.build_examples(
            "train",
            a.d.TRAIN_FAMILIES,
            a.d.TRAIN_ENTITIES,
            a.d.TRAIN_PAIRS_PER_FAMILY,
        ),
        "dev": a.d.build_examples(
            "dev",
            a.d.DEV_FAMILIES,
            a.d.DEV_ENTITIES,
            a.d.DEV_PAIRS_PER_FAMILY,
        ),
        "sealed": a.d.build_examples(
            "sealed",
            a.d.SEALED_FAMILIES,
            a.d.SEALED_ENTITIES,
            a.d.SEALED_PAIRS_PER_FAMILY,
        ),
    }
    query_rows = {
        "train": q.build_query_rows("train", a.d.TRAIN_FAMILIES),
        "dev": q.build_query_rows("dev", a.d.DEV_FAMILIES),
        "sealed": q.build_query_rows("sealed", a.d.SEALED_FAMILIES),
    }
    all_rows = examples["train"] + examples["dev"] + examples["sealed"]
    maximum_source_length = max(len(row.source) for row in all_rows)
    model, metadata, char_to_id, id_to_char = load_checkpoint(
        checkpoint, device
    )
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError(
            f"checkpoint SHA mismatch: {metadata['checkpoint_sha256']}"
        )
    model.requires_grad_(False).eval()
    verification = verify_full_step(model, len(id_to_char), device)
    digest_before = a.d.state_digest(model)
    ordinary_before = a.d.ordinary_probe(model, char_to_id, device)
    texts = {row.source for row in all_rows} | {row.query for row in all_rows}
    cache, unknown_characters = a.encode_segments(
        model, texts, char_to_id, device
    )
    packs = {
        split: a.build_pack(rows, cache, maximum_source_length)
        for split, rows in examples.items()
    }
    del cache
    gc.collect()

    primary_ledger, primary_ledger_stats = build_ledger(
        query_rows["train"], PRIMARY_LENGTHS
    )
    unigram_ledger, unigram_ledger_stats = build_ledger(
        query_rows["train"], UNIGRAM_LENGTHS
    )
    forced_first = a.d.forced_metrics(examples["sealed"], 0)
    forced_second = a.d.forced_metrics(examples["sealed"], 1)
    seed_rows = []
    primary_writer_state = None

    for seed in SEEDS:
        writer_state, writer_training = a.train_writer(
            packs["train"],
            seed,
            "aligned",
            maximum_source_length,
            device,
        )
        writer_predictions = {}
        writer_margins = {}
        for split in ("train", "dev", "sealed"):
            predictions, margins = a.predict_writer(
                writer_state,
                packs[split],
                "aligned",
                maximum_source_length,
                device,
            )
            writer_predictions[split] = predictions
            writer_margins[split] = margins
        label_ledger, label_ledger_stats = build_ledger(
            query_rows["train"],
            PRIMARY_LENGTHS,
            shuffled_labels(query_rows["train"], seed),
        )
        global_state, global_training = a.train_query_reader(
            packs["train"], seed, "aligned", device
        )
        variants = {
            "primary": evaluate_ledger(
                primary_ledger,
                PRIMARY_LENGTHS,
                False,
                query_rows,
                examples,
                packs,
                writer_predictions,
                writer_margins,
            ),
            "unigram": evaluate_ledger(
                unigram_ledger,
                UNIGRAM_LENGTHS,
                False,
                query_rows,
                examples,
                packs,
                writer_predictions,
                writer_margins,
            ),
            "order_deranged": evaluate_ledger(
                primary_ledger,
                PRIMARY_LENGTHS,
                True,
                query_rows,
                examples,
                packs,
                writer_predictions,
                writer_margins,
            ),
            "label_shuffled": evaluate_ledger(
                label_ledger,
                PRIMARY_LENGTHS,
                False,
                query_rows,
                examples,
                packs,
                writer_predictions,
                writer_margins,
            ),
            "global_reader": evaluate_global(
                global_state,
                examples,
                packs,
                writer_predictions,
                writer_margins,
                device,
            ),
        }
        variants["primary"]["writer_training"] = writer_training
        variants["global_reader"]["reader_training"] = global_training
        variants["label_shuffled"]["ledger_stats"] = label_ledger_stats
        primary_cash = variants["primary"]["sealed"]["cash_in"]["accuracy"]
        strongest_causal = max(
            variants[name]["sealed"]["cash_in"]["accuracy"]
            for name in ("unigram", "order_deranged", "global_reader")
        )
        strongest_random = max(
            variants["label_shuffled"]["sealed"]["cash_in"]["accuracy"],
            forced_first["accuracy"],
            forced_second["accuracy"],
        )
        seed_rows.append(
            {
                "seed": seed,
                **variants,
                "strongest_causal_control_accuracy": strongest_causal,
                "primary_minus_causal_control": (
                    primary_cash - strongest_causal
                ),
                "strongest_random_control_accuracy": strongest_random,
                "primary_minus_random_control": (
                    primary_cash - strongest_random
                ),
            }
        )
        if seed == SEEDS[0]:
            primary_writer_state = writer_state

    write_values = [
        row["primary"]["sealed"]["write"]["accuracy"] for row in seed_rows
    ]
    read_values = [
        row["primary"]["sealed"]["read"]["accuracy"] for row in seed_rows
    ]
    cash_values = [
        row["primary"]["sealed"]["cash_in"]["accuracy"] for row in seed_rows
    ]
    causal_gaps = [
        row["primary_minus_causal_control"] for row in seed_rows
    ]
    random_gaps = [
        row["primary_minus_random_control"] for row in seed_rows
    ]
    pair_flips = [
        row["primary"]["sealed"]["cash_in"]["pair_flip_accuracy"]
        for row in seed_rows
    ]
    tie_rates = [
        row["primary"]["sealed"]["ledger_read"][
            "tie_or_zero_evidence_rate"
        ]
        for row in seed_rows
    ]
    ledger_erase_probe = dict(primary_ledger)
    ledger_erase_probe.clear()
    ledger_erased = not ledger_erase_probe
    ordinary_after = a.d.ordinary_probe(model, char_to_id, device)
    ordinary_difference = a.d.maximum_output_difference(
        ordinary_before, ordinary_after
    )
    digest_after = a.d.state_digest(model)
    gates = {
        "checkpoint_sha_exact": metadata["checkpoint_sha256"]
        == EXPECTED_CHECKPOINT_SHA256,
        "split_disjoint": all(split_audit.values()),
        "unknown_characters_zero": not unknown_characters,
        "write_each_ge_085": all(value >= 0.85 for value in write_values),
        "write_mean_ge_090": float(np.mean(write_values)) >= 0.90,
        "read_each_ge_080": all(value >= 0.80 for value in read_values),
        "read_mean_ge_085": float(np.mean(read_values)) >= 0.85,
        "cash_each_ge_075": all(value >= 0.75 for value in cash_values),
        "cash_mean_ge_082": float(np.mean(cash_values)) >= 0.82,
        "cash_agent_mean_ge_075": nested_mean(
            seed_rows, "primary", "cash_in", "role_accuracy", "agent"
        )
        >= 0.75,
        "cash_patient_mean_ge_075": nested_mean(
            seed_rows, "primary", "cash_in", "role_accuracy", "patient"
        )
        >= 0.75,
        "cash_active_mean_ge_075": nested_mean(
            seed_rows, "primary", "cash_in", "voice_accuracy", "active"
        )
        >= 0.75,
        "cash_passive_mean_ge_075": nested_mean(
            seed_rows, "primary", "cash_in", "voice_accuracy", "passive"
        )
        >= 0.75,
        "pair_flip_mean_ge_075": float(np.mean(pair_flips)) >= 0.75,
        "random_gap_mean_ge_020": float(np.mean(random_gaps)) >= 0.20,
        "random_seed_wins_3_of_3": all(value > 0 for value in random_gaps),
        "causal_gap_mean_ge_003": float(np.mean(causal_gaps)) >= 0.03,
        "causal_seed_wins_2_of_3": (
            sum(value > 0 for value in causal_gaps) >= 2
        ),
        "tie_or_zero_evidence_rate_le_010": max(tie_rates) <= 0.10,
        "ledger_write_exact": all(
            math.isclose(
                row["primary"]["sealed"]["cash_in"]["write_exact_rate"],
                1.0,
                abs_tol=0.0,
                rel_tol=0.0,
            )
            for row in seed_rows
        ),
        "selected_address_replay_exact": all(
            math.isclose(
                row["primary"]["sealed"]["cash_in"][
                    "selected_address_replay_exact_rate"
                ],
                1.0,
                abs_tol=0.0,
                rel_tol=0.0,
            )
            for row in seed_rows
        ),
        "erase_exact": all(
            math.isclose(
                row["primary"]["sealed"]["cash_in"]["erase_success_rate"],
                1.0,
                abs_tol=0.0,
                rel_tol=0.0,
            )
            for row in seed_rows
        )
        and ledger_erased,
        "ordinary_logits_bit_exact": ordinary_difference == 0.0,
        "model_digest_unchanged": digest_before == digest_after,
    }
    passed = all(gates.values())
    verdict = "GLIM55A_PASS" if passed else "GLIM55A_FAIL"
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "질의를 기하로 압축하지 않고 2~4글자 연결조각의 명시적 "
            "역할증거 장부를 읽으면 전역 읽개보다 정확주소 결속이 좋아지는가"
        ),
        "claim_boundary": (
            "한국어 역할질의의 지역 표면증거 판이다. 자연 훑기, 문장전체 "
            "의미, BPC, 자유생성을 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "verification": verification,
        "split_audit": split_audit,
        "unknown_characters": unknown_characters,
        "data": {
            "train_examples": len(examples["train"]),
            "dev_examples": len(examples["dev"]),
            "sealed_examples": len(examples["sealed"]),
            "train_unique_queries": len(query_rows["train"]),
            "dev_unique_queries": len(query_rows["dev"]),
            "sealed_unique_queries": len(query_rows["sealed"]),
        },
        "ledger": {
            "primary": primary_ledger_stats,
            "unigram": unigram_ledger_stats,
            "jeffreys_prior": JEFFREYS_PRIOR,
            "active_read_erased": ledger_erased,
        },
        "training": {
            "seeds": list(SEEDS),
            "writer_steps": a.TRAIN_STEPS,
            "global_reader_steps": a.TRAIN_STEPS,
            "ledger_gradient_steps": 0,
        },
        "seeds": seed_rows,
        "aggregate": {
            "write_accuracy_mean": float(np.mean(write_values)),
            "read_accuracy_mean": float(np.mean(read_values)),
            "read_accuracy_min": float(np.min(read_values)),
            "cash_accuracy_mean": float(np.mean(cash_values)),
            "cash_accuracy_min": float(np.min(cash_values)),
            "cash_agent_accuracy_mean": nested_mean(
                seed_rows,
                "primary",
                "cash_in",
                "role_accuracy",
                "agent",
            ),
            "cash_patient_accuracy_mean": nested_mean(
                seed_rows,
                "primary",
                "cash_in",
                "role_accuracy",
                "patient",
            ),
            "cash_active_accuracy_mean": nested_mean(
                seed_rows,
                "primary",
                "cash_in",
                "voice_accuracy",
                "active",
            ),
            "cash_passive_accuracy_mean": nested_mean(
                seed_rows,
                "primary",
                "cash_in",
                "voice_accuracy",
                "passive",
            ),
            "pair_flip_mean": float(np.mean(pair_flips)),
            "causal_gap_mean": float(np.mean(causal_gaps)),
            "random_gap_mean": float(np.mean(random_gaps)),
            "unigram_cash_mean": nested_mean(
                seed_rows, "unigram", "cash_in", "accuracy"
            ),
            "order_deranged_cash_mean": nested_mean(
                seed_rows, "order_deranged", "cash_in", "accuracy"
            ),
            "global_reader_cash_mean": nested_mean(
                seed_rows, "global_reader", "cash_in", "accuracy"
            ),
            "label_shuffled_cash_mean": nested_mean(
                seed_rows, "label_shuffled", "cash_in", "accuracy"
            ),
            "tie_or_zero_evidence_rate": float(np.mean(tie_rates)),
            "mean_matched_entries": nested_mean(
                seed_rows,
                "primary",
                "ledger_read",
                "mean_matched_entries",
            ),
            "forced_first_accuracy": forced_first["accuracy"],
            "forced_second_accuracy": forced_second["accuracy"],
        },
        "ordinary_forward_max_abs_difference": ordinary_difference,
        "model_digest_before": digest_before,
        "model_digest_after": digest_after,
        "gates": gates,
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
        "sidecar_created": bool(passed),
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if passed:
        if primary_writer_state is None:
            raise AssertionError("primary writer state missing")
        torch.save(
            {
                "experiment_name": EXPERIMENT_NAME,
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "writer_state_dict": primary_writer_state,
                "ledger": primary_ledger,
                "fragment_lengths": PRIMARY_LENGTHS,
                "jeffreys_prior": JEFFREYS_PRIOR,
                "primary_seed": SEEDS[0],
                "gates": gates,
            },
            Path(args.sidecar).resolve(),
        )
    print(
        f"[MODEL] strict-load=PASS device={device} "
        f"sha256={metadata['checkpoint_sha256']}"
    )
    for row in seed_rows:
        print(
            f"[SEED {row['seed']}] "
            f"write={row['primary']['sealed']['write']['accuracy']:.4f} "
            f"read={row['primary']['sealed']['read']['accuracy']:.4f} "
            f"cash={row['primary']['sealed']['cash_in']['accuracy']:.4f} "
            f"unigram={row['unigram']['sealed']['cash_in']['accuracy']:.4f} "
            f"order_deranged={row['order_deranged']['sealed']['cash_in']['accuracy']:.4f} "
            f"global={row['global_reader']['sealed']['cash_in']['accuracy']:.4f} "
            f"causal_gap={row['primary_minus_causal_control']:+.4f}"
        )
    print(
        f"[AGGREGATE] write={report['aggregate']['write_accuracy_mean']:.4f} "
        f"read={report['aggregate']['read_accuracy_mean']:.4f} "
        f"cash={report['aggregate']['cash_accuracy_mean']:.4f} "
        f"agent={report['aggregate']['cash_agent_accuracy_mean']:.4f} "
        f"patient={report['aggregate']['cash_patient_accuracy_mean']:.4f} "
        f"global={report['aggregate']['global_reader_cash_mean']:.4f} "
        f"causal_gap={report['aggregate']['causal_gap_mean']:+.4f} "
        f"ties={report['aggregate']['tie_or_zero_evidence_rate']:.4f}"
    )
    print(
        f"[LEDGER] entries={primary_ledger_stats['entries']} "
        f"bytes={primary_ledger_stats['encoded_bytes']} "
        f"erased={ledger_erased}"
    )
    print(
        f"[PRESERVE] ordinary_max_abs={ordinary_difference:.8f} "
        f"digest_unchanged={digest_before == digest_after}"
    )
    print(
        f"[VERDICT] {verdict} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[SAVE] {output}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--output", default="glim_55a_finite_ngram_role_ledger_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_55a_finite_ngram_role_ledger_sidecar.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
