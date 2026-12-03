#!/usr/bin/env python3
"""GLIM3_94: genuine 50M-to-100M unique-data continuation control.

Question:
  With architecture, checkpoint, optimizer state, steps, batch size, and seed
  fixed, does exposure to the unused second 50M corpus segment improve GLIM3_31
  semantic connection and held-out language quality more than continuing on
  unused windows from the original 50M prefix?

Arms:
  old_50m   : 500 steps on unused starts from chars [0, 45M).
  expanded  : 500 steps on never-trained starts from chars [50M, 90M).

Both arms start at the GLIM3_31 step-5000 checkpoint. Primary evaluation is
the common unseen [90M, 100M) segment. Retention is measured on the original
[45M, 50M) validation segment. This is an incremental data-scale test, not a
new architecture experiment and not duplicated-data scaling.
"""

import argparse
import gc
import os
import time

import numpy as np
import torch

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_30_COLAB as g30
import GLIM3_91_COLAB as g91
import GLIM3_92B_COLAB as g92b


CODE_VERSION = "GLIM3_94"
RESULTS_PATH = os.environ.get(
    "GLIM3_94_RESULTS",
    "/content/drive/MyDrive/glim3_94_data_scale_results.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_94_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_94_{arm}_step5500.pt",
)

SOURCE_TOTAL_STEPS = 5_000
TRAIN_STEPS = 500
OLD_TRAIN_END = 45_000_000
OLD_VAL_START = 45_000_000
OLD_VAL_END = 50_000_000
EXPANDED_TRAIN_START = 50_000_000
EXPANDED_TRAIN_END = 90_000_000
NEW_VAL_START = 90_000_000
NEW_VAL_END = 100_000_000
EVAL_WINDOWS = 512
LEARNING_RATE = g91.LEARNING_RATE
SEED = g21.SEED

NEW_BPC_GAIN_GATE = 0.010
NEW_SEMANTIC_GAIN_GATE = 0.005
OLD_RETENTION_COST_GATE = 0.020
PREFIX_DROP_GATE = g91.PREFIX_DROP_GATE
ORDER_DROP_GATE = g91.ORDER_DROP_GATE


def _data_view(data, val_start, val_end):
    val_ids = data.text_ids[val_start:val_end]
    val_starts = np.arange(max(len(val_ids) - g21.SEQ_LEN, 0), dtype=np.int64)
    return g21.DataBundle(
        char2idx=data.char2idx,
        idx2char=data.idx2char,
        text_ids=data.text_ids,
        train_starts=data.train_starts,
        val_ids=val_ids,
        val_starts=val_starts,
        frame_table=data.frame_table,
        common_val_start=val_start,
        common_val_end=val_end,
    )


def _old_unused_starts():
    pool = np.arange(
        0,
        OLD_TRAIN_END - g21.SEQ_LEN,
        g21.TRAIN_STRIDE,
        dtype=np.int64,
    )
    used_30_count = 2_000 * g21.BATCH_SIZE
    used_31_count = 3_000 * g21.BATCH_SIZE
    needed = TRAIN_STEPS * g21.BATCH_SIZE
    if used_30_count + used_31_count + needed > len(pool):
        raise AssertionError("old 50M pool is too small for disjoint continuation")

    rng_30 = np.random.default_rng(SEED + 30002)
    used_30 = rng_30.choice(
        len(pool), size=used_30_count, replace=False, shuffle=True
    )
    available = np.ones(len(pool), dtype=np.bool_)
    available[used_30] = False
    remaining = np.flatnonzero(available)

    rng_31 = np.random.default_rng(SEED + 31002)
    positions_31 = rng_31.choice(
        len(remaining), size=used_31_count, replace=False, shuffle=True
    )
    used_31 = remaining[positions_31]
    available[used_31] = False
    remaining = np.flatnonzero(available)

    rng_94 = np.random.default_rng(SEED + 94002)
    selected_positions = rng_94.choice(
        len(remaining), size=needed, replace=False, shuffle=True
    )
    selected = pool[remaining[selected_positions]]
    used = np.concatenate((used_30, used_31))
    overlap = int(np.intersect1d(used, remaining[selected_positions]).size)
    if overlap:
        raise AssertionError(f"old arm reused {overlap} registered training starts")
    return selected


def _expanded_starts():
    pool = np.arange(
        EXPANDED_TRAIN_START,
        EXPANDED_TRAIN_END - g21.SEQ_LEN,
        g21.TRAIN_STRIDE,
        dtype=np.int64,
    )
    needed = TRAIN_STEPS * g21.BATCH_SIZE
    rng = np.random.default_rng(SEED + 94002)
    positions = rng.choice(len(pool), size=needed, replace=False, shuffle=True)
    selected = pool[positions]
    if selected.min() < EXPANDED_TRAIN_START:
        raise AssertionError("expanded arm escaped its registered segment")
    if selected.max() + g21.SEQ_LEN + 1 > EXPANDED_TRAIN_END:
        raise AssertionError("expanded arm overlaps the new validation segment")
    return selected


def _make_optimizers(model, probe, data, payload):
    core_optimizer, probe_optimizer, scaler, audit = g91._make_optimizers(
        model, probe, data, payload
    )
    for optimizer in (core_optimizer, probe_optimizer):
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE
    return core_optimizer, probe_optimizer, scaler, audit


def _evaluate_split(model, probe, data, semantic_pairs, seed):
    validation = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        EVAL_WINDOWS,
        seed,
    )
    return {
        "validation": validation,
        "prefix_dependency": g22.prefix_dependency(model, data),
        "order_dependency": g24.order_dependency(model, data),
        "semantic_continuation": g91.semantic_continuation_metric(
            model, semantic_pairs
        ),
    }


def _measure(model, probe, old_data, new_data, old_pairs, new_pairs, arm):
    model.eval()
    probe.eval()
    old_split = _evaluate_split(
        model, probe, old_data, old_pairs, SEED + 94004
    )
    new_split = _evaluate_split(
        model, probe, new_data, new_pairs, SEED + 94005
    )
    runs, generation = g21.packed_generation_set21(
        model, new_data, f"94-{arm}-5500"
    )
    decode_grid = g92b._decode_grid(model, probe, new_data, f"94-{arm}")
    return {
        "old_45_50m": old_split,
        "new_90_100m": new_split,
        "generation": generation,
        "runs": runs,
        "decode_grid": decode_grid,
    }


def _save_checkpoint(
    arm,
    model,
    probe,
    core_optimizer,
    probe_optimizer,
    scaler,
    data,
    final,
    history,
):
    path = CHECKPOINT_TEMPLATE.format(arm=arm)
    torch.save(
        {
            "code_version": CODE_VERSION,
            "architecture": "short_horizon_xnor",
            "arm": arm,
            "step": SOURCE_TOTAL_STEPS + TRAIN_STEPS,
            "model_state": model.state_dict(),
            "probe_state": probe.state_dict(),
            "core_optimizer_state": core_optimizer.state_dict(),
            "probe_optimizer_state": probe_optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "char2idx": data.char2idx,
            "final": final,
            "history": history,
        },
        path,
    )
    return path


def _train_arm(
    arm,
    starts,
    data,
    payload,
    old_data,
    new_data,
    old_pairs,
    new_pairs,
):
    torch.manual_seed(SEED + 94010)
    model, probe = g30._build_model(data, payload)
    g21.verify_binary_invariants(model, len(data.char2idx))
    core_optimizer, probe_optimizer, scaler, optimizer_audit = _make_optimizers(
        model, probe, data, payload
    )
    history = []
    started = time.perf_counter()
    model.train()
    probe.train()

    for step, offset in enumerate(range(0, len(starts), g21.BATCH_SIZE), start=1):
        if step > TRAIN_STEPS:
            break
        batch_starts = starts[offset : offset + g21.BATCH_SIZE]
        x, y = g21.pack_batch(batch_starts, data.text_ids)
        core_optimizer.zero_grad(set_to_none=True)
        probe_optimizer.zero_grad(set_to_none=True)
        with g21.autocast_ctx():
            logits, states = model(x, return_states=True)
            core_loss = g21.training_cross_entropy(logits, y)
            probe_states = states[:, g21.PROBE_STRIDE - 1 :: g21.PROBE_STRIDE]
            probe_targets = y[:, g21.PROBE_STRIDE - 1 :: g21.PROBE_STRIDE]
            probe_logits = probe(probe_states)
            probe_loss = g21.training_cross_entropy(probe_logits, probe_targets)
            total_loss = core_loss + probe_loss
        if not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"{arm} non-finite loss at step {step}")

        if g21.USE_SCALER:
            scaler.scale(total_loss).backward()
            scaler.unscale_(core_optimizer)
            scaler.unscale_(probe_optimizer)
            core_grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), g21.MAX_GRAD_NORM
            )
            probe_grad = torch.nn.utils.clip_grad_norm_(
                probe.parameters(), g21.MAX_GRAD_NORM
            )
            scaler.step(core_optimizer)
            scaler.step(probe_optimizer)
            scaler.update()
        else:
            total_loss.backward()
            core_grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), g21.MAX_GRAD_NORM
            )
            probe_grad = torch.nn.utils.clip_grad_norm_(
                probe.parameters(), g21.MAX_GRAD_NORM
            )
            core_optimizer.step()
            probe_optimizer.step()
        if not torch.isfinite(core_grad).item() or not torch.isfinite(
            probe_grad
        ).item():
            raise FloatingPointError(f"{arm} non-finite gradient at step {step}")
        g21.clamp_binary_latents(model)

        if step == 1 or step % 10 == 0:
            history.append(
                {
                    "step": step,
                    "core_loss": float(core_loss.item()),
                    "probe_loss": float(probe_loss.item()),
                    "core_grad": float(core_grad),
                    "probe_grad": float(probe_grad),
                }
            )
        if step == 1 or step % 100 == 0:
            elapsed = time.perf_counter() - started
            rate = step / max(elapsed, 1e-6)
            eta = (TRAIN_STEPS - step) / max(rate, 1e-6) / 60
            print(
                f"[94-TRAIN/{arm}] {step}/{TRAIN_STEPS} "
                f"core={core_loss.item():.4f} probe={probe_loss.item():.4f} "
                f"grad={float(core_grad):.3f} ETA={eta:.1f}m"
            )

    final = _measure(
        model, probe, old_data, new_data, old_pairs, new_pairs, arm
    )
    checkpoint = _save_checkpoint(
        arm,
        model,
        probe,
        core_optimizer,
        probe_optimizer,
        scaler,
        data,
        final,
        history,
    )
    result = {
        "arm": arm,
        "history": history,
        "final": final,
        "checkpoint": checkpoint,
        "optimizer_audit": optimizer_audit,
        "elapsed_seconds": float(time.perf_counter() - started),
        "backward_calls": TRAIN_STEPS,
    }
    del model, probe, core_optimizer, probe_optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _classify(old_arm, expanded_arm):
    old_new = old_arm["final"]["new_90_100m"]
    expanded_new = expanded_arm["final"]["new_90_100m"]
    old_old = old_arm["final"]["old_45_50m"]
    expanded_old = expanded_arm["final"]["old_45_50m"]
    deltas = {
        "new_val_bpc_expanded_minus_old": (
            float(expanded_new["validation"]["glim_bpc"])
            - float(old_new["validation"]["glim_bpc"])
        ),
        "new_semantic_margin_expanded_minus_old": (
            float(expanded_new["semantic_continuation"]["margin_bpc"])
            - float(old_new["semantic_continuation"]["margin_bpc"])
        ),
        "old_val_bpc_expanded_minus_old": (
            float(expanded_old["validation"]["glim_bpc"])
            - float(old_old["validation"]["glim_bpc"])
        ),
        "new_prefix_expanded_minus_old": (
            float(expanded_new["prefix_dependency"]["prefix_dependency_bpc"])
            - float(old_new["prefix_dependency"]["prefix_dependency_bpc"])
        ),
        "new_order_expanded_minus_old": (
            float(expanded_new["order_dependency"]["order_dependency_bpc"])
            - float(old_new["order_dependency"]["order_dependency_bpc"])
        ),
    }
    generation = expanded_arm["final"]["generation"]
    gates = {
        "new_val_bpc_gain": (
            deltas["new_val_bpc_expanded_minus_old"] <= -NEW_BPC_GAIN_GATE
        ),
        "new_semantic_gain": (
            deltas["new_semantic_margin_expanded_minus_old"]
            >= NEW_SEMANTIC_GAIN_GATE
        ),
        "old_val_retained": (
            deltas["old_val_bpc_expanded_minus_old"]
            <= OLD_RETENTION_COST_GATE
        ),
        "new_prefix_retained": (
            deltas["new_prefix_expanded_minus_old"] >= -PREFIX_DROP_GATE
        ),
        "new_order_retained": (
            deltas["new_order_expanded_minus_old"] >= -ORDER_DROP_GATE
        ),
        "repeat4": generation["repeat4"] <= g91.REPEAT4_GATE,
        "cycle": generation["cycle"] <= g91.CYCLE_GATE,
        "cross6": generation["cross6"] <= g91.CROSS6_GATE,
        "unique": generation["unique"] >= g91.UNIQUE_GATE,
    }
    if all(gates.values()):
        verdict = "GENUINE_2X_DATA_SCALE_PASS"
        next_step = (
            "data diversity is a verified lever; apply the same 100M protocol "
            "to the next semantic-formula survivor"
        )
    elif gates["new_val_bpc_gain"] and not gates["new_semantic_gain"]:
        verdict = "DATA_SCALE_QUALITY_ONLY"
        next_step = (
            "100M improves held-out compression but does not solve semantic "
            "connection; keep algorithm discovery as the mainline"
        )
    elif gates["new_semantic_gain"] and not gates["new_val_bpc_gain"]:
        verdict = "DATA_SCALE_SEMANTIC_TRADEOFF"
        next_step = (
            "semantic margin rises without quality scaling; inspect the data "
            "mixture before claiming a general scale law"
        )
    else:
        verdict = "GENUINE_2X_DATA_SCALE_FAIL"
        next_step = (
            "data doubling alone is not the missing semantic operator; return "
            "to GLIM-native formula discovery"
        )
    return verdict, next_step, gates, deltas


def run(data):
    if len(data.text_ids) < NEW_VAL_END:
        raise RuntimeError(
            f"corpus too short for genuine 100M scale: {len(data.text_ids):,}"
        )
    payload, source_result, source_final = g91._load_source(data)
    del source_result
    old_data = _data_view(data, OLD_VAL_START, OLD_VAL_END)
    new_data = _data_view(data, NEW_VAL_START, NEW_VAL_END)
    old_pairs = g91._build_semantic_pairs(old_data)
    new_pairs = g91._build_semantic_pairs(new_data)
    starts = {
        "old_50m": _old_unused_starts(),
        "expanded_100m": _expanded_starts(),
    }
    if np.intersect1d(starts["old_50m"], starts["expanded_100m"]).size:
        raise AssertionError("paired data-scale arms overlap")
    print(
        f"[SOURCE-94] old BPC={source_final['validation']['glim_bpc']:.4f} "
        f"old-range=[0,{OLD_VAL_END:,}) expanded-range=[0,{NEW_VAL_END:,})"
    )
    print(
        f"[94-DATA] old starts={len(starts['old_50m']):,} "
        f"expanded starts={len(starts['expanded_100m']):,} "
        f"common-new-val={NEW_VAL_END - NEW_VAL_START:,} chars"
    )

    arms = {}
    for arm in ("old_50m", "expanded_100m"):
        print(f"\n[94-ARM] {arm}")
        arms[arm] = _train_arm(
            arm,
            starts[arm],
            data,
            payload,
            old_data,
            new_data,
            old_pairs,
            new_pairs,
        )
        g91._atomic_json_dump(
            {
                "code_version": CODE_VERSION,
                "status": "ARM_COMPLETE",
                "completed_arms": arms,
            },
            RESULTS_PATH,
        )

    verdict, next_step, gates, deltas = _classify(
        arms["old_50m"], arms["expanded_100m"]
    )
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does genuine unseen corpus expansion from 50M to 100M improve "
            "GLIM3_31 beyond matched old-data continuation?"
        ),
        "source": {
            "checkpoint": g91.SOURCE_CHECKPOINT_PATH,
            "step": SOURCE_TOTAL_STEPS,
            "old_result": source_final,
        },
        "data_protocol": {
            "old_arm_train_chars": [0, OLD_TRAIN_END],
            "expanded_arm_new_train_chars": [
                EXPANDED_TRAIN_START,
                EXPANDED_TRAIN_END,
            ],
            "old_retention_chars": [OLD_VAL_START, OLD_VAL_END],
            "common_new_validation_chars": [NEW_VAL_START, NEW_VAL_END],
            "duplicated_data": False,
            "same_checkpoint_optimizer_steps_batch_seed": True,
        },
        "arms": arms,
        "deltas": deltas,
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "new_algorithm": False,
            "data_scale_law_established": False,
            "paired_incremental_data_scale_test": True,
            "packed_output_executed": True,
            "packed_xnor_training_executed": 0,
            "decode_grid_is_diagnostic_only": True,
        },
    }
    g91._atomic_json_dump(result, RESULTS_PATH)

    old_new = arms["old_50m"]["final"]["new_90_100m"]
    expanded_new = arms["expanded_100m"]["final"]["new_90_100m"]
    print("\n" + "=" * 118)
    print("GLIM3 94 - GENUINE 50M TO 100M DATA SCALE VERDICT")
    print("=" * 118)
    print(
        f"new-val BPC old={old_new['validation']['glim_bpc']:.4f} "
        f"expanded={expanded_new['validation']['glim_bpc']:.4f} "
        f"delta={deltas['new_val_bpc_expanded_minus_old']:+.4f}"
    )
    print(
        f"new semantic old={old_new['semantic_continuation']['margin_bpc']:+.4f} "
        f"expanded={expanded_new['semantic_continuation']['margin_bpc']:+.4f} "
        f"delta={deltas['new_semantic_margin_expanded_minus_old']:+.4f}"
    )
    print(
        f"old-val retention delta={deltas['old_val_bpc_expanded_minus_old']:+.4f} "
        f"prefix delta={deltas['new_prefix_expanded_minus_old']:+.4f} "
        f"order delta={deltas['new_order_expanded_minus_old']:+.4f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _self_test():
    old = _old_unused_starts()
    expanded = _expanded_starts()
    if len(old) != TRAIN_STEPS * g21.BATCH_SIZE:
        raise AssertionError("old arm sample count mismatch")
    if len(expanded) != TRAIN_STEPS * g21.BATCH_SIZE:
        raise AssertionError("expanded arm sample count mismatch")
    if old.min() < 0 or old.max() + g21.SEQ_LEN + 1 > OLD_TRAIN_END:
        raise AssertionError("old arm segment boundary failed")
    if (
        expanded.min() < EXPANDED_TRAIN_START
        or expanded.max() + g21.SEQ_LEN + 1 > EXPANDED_TRAIN_END
    ):
        raise AssertionError("expanded arm segment boundary failed")
    if np.intersect1d(old, expanded).size:
        raise AssertionError("arm samples overlap")
    print(
        f"[SELF-TEST] old={len(old):,} expanded={len(expanded):,} "
        "disjoint=PASS boundaries=PASS duplicated-data=NO"
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    arguments, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    return arguments


def main():
    arguments = _parse_args()
    if arguments.self_test:
        _self_test()
        return
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] paired incremental 50M vs genuine unseen-second-50M data scale")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(
        f"[PLAN] {TRAIN_STEPS} steps/arm LR={LEARNING_RATE:.1e} "
        f"new-val=[{NEW_VAL_START:,},{NEW_VAL_END:,})"
    )
    original_data_chars = g21.DATA_CHARS
    try:
        g21.DATA_CHARS = NEW_VAL_END
        data = g21.load_data()
    finally:
        g21.DATA_CHARS = original_data_chars
    run(data)


if __name__ == "__main__":
    main()
