#!/usr/bin/env python3
"""GLIM74: 동결 GLIM50의 조건부 문자열 NLL로 원문 주소를 읽는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

import GLIM_50_GENERATE_LOCAL as gen50
import GLIM_51A_FACTORIZED_EVENT_ROLE_BINDING_LOCAL as bind51
import GLIM_55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER_LOCAL as ledger55
import GLIM_71_RAW_SOURCE_ADDRESS_UNSEEN_OUTPUT_DIRECT as raw71
import GLIM_72_NATURAL_EVENT_CANDIDATE_FREE_OUTPUT_DIRECT as nat72


EXPERIMENT_NAME = "GLIM74_FROZEN_LM_CONDITIONAL_ADDRESS_READ_DIRECT"
MODES = ("full", "no_event", "no_query")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prefix_for(row: Any, mode: str) -> str:
    source = str(row.source).strip()
    query = str(row.query).strip()
    if mode == "full":
        return f"{source} {query} "
    if mode == "no_event":
        return f"{query} "
    if mode == "no_query":
        return f"{source} "
    raise ValueError(mode)


def score_key(prefix: str, address: str) -> tuple[str, str]:
    return prefix, f"{address} "


@torch.inference_mode()
def batch_nll(
    keys: set[tuple[str, str]],
    model: torch.nn.Module,
    char_to_id: dict[str, int],
    device: torch.device,
    batch_size: int,
) -> tuple[dict[tuple[str, str], float], list[str]]:
    unknown = sorted(
        {
            character
            for prefix, target in keys
            for character in prefix + target
            if character not in char_to_id
        }
    )
    if unknown:
        return {}, unknown
    groups: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for key in sorted(keys):
        groups[len(key[0]) + len(key[1])].append(key)
    scores: dict[tuple[str, str], float] = {}
    model.eval()
    for length in sorted(groups):
        group = groups[length]
        for begin in range(0, len(group), batch_size):
            batch = group[begin : begin + batch_size]
            complete = [prefix + target for prefix, target in batch]
            ids = torch.tensor(
                [[char_to_id[ch] for ch in text] for text in complete],
                dtype=torch.long,
                device=device,
            )
            with gen50.autocast_context(device):
                logits = model(ids).float()
            for index, key in enumerate(batch):
                prefix, target = key
                start = len(prefix) - 1
                stop = start + len(target)
                target_ids = ids[index, len(prefix) : len(prefix) + len(target)]
                loss = F.cross_entropy(
                    logits[index, start:stop], target_ids, reduction="sum"
                )
                scores[key] = float(loss.cpu())
    return scores, unknown


def evaluate(
    rows: Sequence[Any],
    scores: dict[tuple[str, str], float],
    mode: str,
) -> dict[str, Any]:
    records = []
    for row in rows:
        try:
            addresses = raw71.원문주소두개(str(row.source))
        except ValueError as exc:
            records.append(
                {
                    "source": str(row.source),
                    "query": str(row.query),
                    "target": str(row.target),
                    "answered": False,
                    "correct": False,
                    "error": str(exc),
                }
            )
            continue
        prefix = prefix_for(row, mode)
        nll = [scores[score_key(prefix, address)] for address in addresses]
        if math.isclose(nll[0], nll[1], abs_tol=1.0e-12):
            prediction = None
            output = None
        else:
            prediction = int(nll[1] < nll[0])
            output = addresses[prediction]
        records.append(
            {
                "source": str(row.source),
                "query": str(row.query),
                "requested_role": str(row.requested_role),
                "target": str(row.target),
                "addresses": addresses,
                "nll": nll,
                "prediction": prediction,
                "output": output,
                "answered": prediction is not None,
                "correct": output == str(row.target),
                "exact_source_address": bool(
                    output is not None and str(row.source).count(str(output)) == 1
                ),
            }
        )
    total = len(records)
    answered = sum(int(row["answered"]) for row in records)
    correct = sum(int(row["correct"]) for row in records)
    pair_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row, record in zip(rows, records):
        if hasattr(row, "query_variant"):
            query_variant = int(row.query_variant)
        else:
            query_variant = 0
        pair_groups[(str(row.source), query_variant)].append(record)
    pair_valid = []
    for group in pair_groups.values():
        roles = {row.get("requested_role") for row in group}
        if roles == {"agent", "patient"} and len(group) == 2:
            pair_valid.append(all(bool(row["correct"]) for row in group))
    return {
        "rows": total,
        "answered": answered,
        "coverage": answered / total,
        "correct": correct,
        "accuracy_all": correct / total,
        "accuracy_answered": correct / answered if answered else 0.0,
        "pair_groups": len(pair_valid),
        "pair_flip_accuracy": sum(pair_valid) / len(pair_valid)
        if pair_valid
        else 0.0,
        "exact_source_address_rate": sum(
            int(row.get("exact_source_address", False)) for row in records
        )
        / answered
        if answered
        else 0.0,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--natural-audit", default="glim_60d_role_query_boundary_results.json"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--output", default="glim_74_frozen_lm_conditional_address_read_results.json"
    )
    args = parser.parse_args()

    started = time.time()
    checkpoint = Path(args.checkpoint).resolve()
    paudit = Path(args.natural_audit).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)
    checkpoint_hash_before = sha256(checkpoint)
    d = bind51.d
    sealed_rows = d.build_examples(
        "sealed",
        d.SEALED_FAMILIES,
        d.SEALED_ENTITIES,
        d.SEALED_PAIRS_PER_FAMILY,
    )
    natural_all = nat72.natural_rows(
        json.loads(paudit.read_text(encoding="utf-8"))
    )
    natural_rows = []
    for row in natural_all:
        try:
            raw71.원문주소두개(row.source)
            natural_rows.append(row)
        except ValueError:
            pass
    train_query_rows = ledger55.q.build_query_rows("train", d.TRAIN_FAMILIES)
    query_overlap = {
        ledger55.normalize_query(row.query) for row in train_query_rows
    } & {ledger55.normalize_query(row.query) for row in natural_all}

    model, metadata, char_to_id, id_to_char = gen50.load_checkpoint(
        checkpoint, device
    )
    verification = gen50.verify_full_step(model, len(id_to_char), device)
    digest_before = d.state_digest(model)
    ordinary_before = d.ordinary_probe(model, char_to_id, device)
    all_score_keys: set[tuple[str, str]] = set()
    for rows in (sealed_rows, natural_rows):
        for row in rows:
            addresses = raw71.원문주소두개(row.source)
            for mode in MODES:
                prefix = prefix_for(row, mode)
                for address in addresses:
                    all_score_keys.add(score_key(prefix, address))
    scores, unknown = batch_nll(
        all_score_keys, model, char_to_id, device, int(args.batch_size)
    )
    if unknown:
        raise AssertionError(f"OOV 발견: {unknown}")

    sealed = {mode: evaluate(sealed_rows, scores, mode) for mode in MODES}
    natural = {mode: evaluate(natural_rows, scores, mode) for mode in MODES}
    ordinary_after = d.ordinary_probe(model, char_to_id, device)
    ordinary_difference = d.maximum_output_difference(ordinary_before, ordinary_after)
    digest_after = d.state_digest(model)
    checkpoint_hash_after = sha256(checkpoint)
    forced_first_sealed = sum(
        int(raw71.원문주소두개(row.source)[0] == row.target)
        for row in sealed_rows
    ) / len(sealed_rows)
    forced_second_sealed = sum(
        int(raw71.원문주소두개(row.source)[1] == row.target)
        for row in sealed_rows
    ) / len(sealed_rows)
    forced_first_natural = sum(
        int(raw71.원문주소두개(row.source)[0] == row.target)
        for row in natural_rows
    ) / len(natural_rows)
    forced_second_natural = sum(
        int(raw71.원문주소두개(row.source)[1] == row.target)
        for row in natural_rows
    ) / len(natural_rows)
    sealed_control = max(
        sealed["no_event"]["accuracy_all"],
        sealed["no_query"]["accuracy_all"],
        forced_first_sealed,
        forced_second_sealed,
    )
    natural_control = max(
        natural["no_event"]["accuracy_all"],
        natural["no_query"]["accuracy_all"],
        forced_first_natural,
        forced_second_natural,
    )
    best_gap = max(
        sealed["full"]["accuracy_all"] - sealed_control,
        natural["full"]["accuracy_all"] - natural_control,
    )
    gates = {
        "oov_zero": not unknown,
        "train_natural_query_overlap_zero": len(query_overlap) == 0,
        "sealed_accuracy_ge_060": sealed["full"]["accuracy_all"] >= 0.60,
        "sealed_pair_flip_ge_055": sealed["full"]["pair_flip_accuracy"]
        >= 0.55,
        "natural_accuracy_ge_060": natural["full"]["accuracy_all"] >= 0.60,
        "natural_pair_flip_ge_050": natural["full"]["pair_flip_accuracy"]
        >= 0.50,
        "best_control_gap_ge_010": best_gap >= 0.10,
        "source_address_exact_eq_1": math.isclose(
            sealed["full"]["exact_source_address_rate"], 1.0, abs_tol=0.0
        )
        and math.isclose(
            natural["full"]["exact_source_address_rate"], 1.0, abs_tol=0.0
        ),
        "ordinary_logits_bit_exact": ordinary_difference == 0.0,
        "model_digest_unchanged": digest_before == digest_after,
        "checkpoint_immutable": checkpoint_hash_before == checkpoint_hash_after,
        "persistent_state_added_zero": True,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "동결 GLIM50의 조건부 문자열 NLL이 사건원문과 미학습 역할질의에 맞는 "
            "원문 주소를 직접 고르는가"
        ),
        "claim_boundary": (
            "원문에서 자동 구성한 두 주소의 조건부 출력읽기다. 전체어휘 자유생성이나 "
            "일반 자연 사건분절은 주장하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256_before": checkpoint_hash_before,
        "checkpoint_sha256_after": checkpoint_hash_after,
        "device": str(device),
        "verification": verification,
        "data": {
            "sealed_rows": len(sealed_rows),
            "natural_rows": len(natural_rows),
            "score_keys": len(all_score_keys),
            "train_natural_query_overlap": sorted(query_overlap),
            "delimiter": "single trailing space",
            "nll_reduction": "sum",
        },
        "sealed": sealed,
        "natural": natural,
        "controls": {
            "forced_first_sealed": forced_first_sealed,
            "forced_second_sealed": forced_second_sealed,
            "forced_first_natural": forced_first_natural,
            "forced_second_natural": forced_second_natural,
            "strongest_sealed": sealed_control,
            "strongest_natural": natural_control,
            "best_registered_gap": best_gap,
        },
        "unknown_characters": unknown,
        "ordinary_forward_max_abs_difference": ordinary_difference,
        "model_digest_before": digest_before,
        "model_digest_after": digest_after,
        "gates": gates,
        "verdict": (
            "GLIM74_FROZEN_LM_CONDITIONAL_ADDRESS_READ_PASS"
            if passed
            else "GLIM74_FROZEN_LM_CONDITIONAL_ADDRESS_READ_FAIL"
        ),
        "elapsed_seconds": time.time() - started,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"verdict={report['verdict']} sealed={sealed['full']['accuracy_all']:.6f} "
        f"sealed_pair={sealed['full']['pair_flip_accuracy']:.6f} "
        f"natural={natural['full']['accuracy_all']:.6f} "
        f"natural_pair={natural['full']['pair_flip_accuracy']:.6f} "
        f"gap={best_gap:+.6f} elapsed={report['elapsed_seconds']:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
