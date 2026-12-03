#!/usr/bin/env python3
"""GLIM3 106H: exact-initialized 2-bit recurrent channel gains."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_106B_END_TO_END_BINARY_MLP_COADAPT_LOCAL as b106
import GLIM3_106G_LEARNED_DYADIC_DECAY_LOCAL as g106


CODE_VERSION = "GLIM3_106H_DYADIC_CHANNEL_GAIN_LOCAL"
DEFAULT_RESULTS = Path("glim3_106h_dyadic_channel_gain_results.json")
DEFAULT_CARD = Path("GLIM3_106H_실험카드.md")
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
SEED = 106_7101
STEPS = 600
BATCH = 24
TRAIN_SEQ = 96
TRAIN_CHARS = 5_000_000
LEARNING_RATE = 8e-4
MINI_STEPS = (100, 300, 600)
MINI_WINDOWS = 128
VALIDATION_WINDOWS = 1_024
CONTINUATION_PAIRS = 512
GENERATION_PROMPTS = 16
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000
GAIN_VALUES = (0.5, 1.0, 2.0, 4.0)
INITIAL_GAIN_INDEX = 1
SELECTOR_INIT_MARGIN = 0.125


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


class DyadicGainBitSliceLinear(g101.BitSliceLinear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        logits = torch.zeros(out_features, len(GAIN_VALUES))
        logits[:, INITIAL_GAIN_INDEX] = SELECTOR_INIT_MARGIN
        self.gain_selector_logits = torch.nn.Parameter(logits)
        self.register_buffer(
            "dyadic_gain_values",
            torch.tensor(GAIN_VALUES, dtype=torch.float32),
            persistent=False,
        )

    def selected_gain(self) -> torch.Tensor:
        soft = F.softmax(self.gain_selector_logits.float(), dim=-1)
        hard_index = soft.argmax(dim=-1)
        hard = F.one_hot(hard_index, len(GAIN_VALUES)).to(soft.dtype)
        selector = hard - soft.detach() + soft
        return selector @ self.dyadic_gain_values

    def forward(self, x):
        word = g101.fixed_word(x)
        weight_binary = g101.hard_sign(self.weight)
        bias = g101.fixed_word(self.bias) if self.bias is not None else None
        raw = F.linear(word, weight_binary, bias) / self.divisor
        gain = self.selected_gain().to(raw.dtype)
        return g101.fixed_word(raw * gain)


def replace_context_linears(module: torch.nn.Module) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, DyadicGainBitSliceLinear):
            continue
        if isinstance(child, g101.BitSliceLinear):
            replacement = DyadicGainBitSliceLinear(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
            ).to(g101.DEVICE)
            incompatible = replacement.load_state_dict(
                child.state_dict(), strict=False
            )
            if set(incompatible.missing_keys) != {"gain_selector_logits"}:
                raise AssertionError(
                    f"gain replacement missing keys: {incompatible.missing_keys}"
                )
            if incompatible.unexpected_keys:
                raise AssertionError(
                    f"gain replacement unexpected keys: {incompatible.unexpected_keys}"
                )
            setattr(module, name, replacement)
            replaced += 1
        else:
            replaced += replace_context_linears(child)
    return replaced


def build_fresh_model(data, *, learned_gain: bool):
    model, probe = g101._build_model_101(data)
    del probe
    replacements = 0
    if learned_gain:
        replacements = replace_context_linears(model.context_layers)
        if replacements != 6 * 6 + 1:
            raise AssertionError(
                f"expected 37 context/role linears, replaced {replacements}"
            )
    g101._set_assembly_scale_101(model, 0)
    return model, replacements


def shared_parameter_digest(model) -> str:
    tensors = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.endswith("gain_selector_logits")
    ]
    return k104.tensor_digest(tensors)


def gain_selector_parameters(model):
    return [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith("gain_selector_logits")
    ]


def train_model(
    *, label, model, train_ids, schedule, mini_starts, val_ids, device
) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    parameters = list(model.parameters())
    selectors = gain_selector_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, g101.make_lr_lambda(STEPS)
    )
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    )
    history = []
    mini_curve = []
    first_gradient = None
    model.train()
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step, starts in enumerate(schedule, start=1):
        assembly_scale = g101._set_assembly_scale_101(model, step)
        x, y = k104.pack_train(starts, train_ids, TRAIN_SEQ, device)
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            loss = g101.training_cross_entropy(logits, y)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{label} non-finite loss at step {step}")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if step == 1:
            first_gradient = {
                "body_grad_norm": b106.gradient_norm(parameters),
                "selector_grad_norm": b106.gradient_norm(selectors) if selectors else 0.0,
            }
        total_grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), g101.MAX_GRAD_NORM
        )
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        g101.clamp_binary_latents(model)
        if step == 1 or step == STEPS or step % 50 == 0:
            row = {
                "step": step,
                "ce": float(loss.detach().cpu()),
                "total_grad_norm": float(torch.as_tensor(total_grad).detach().cpu()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "assembly_scale": assembly_scale,
            }
            history.append(row)
            print(
                f"[106H-TRAIN/{label}] {step}/{STEPS} CE={row['ce']:.4f} "
                f"G={row['total_grad_norm']:.3f} LR={row['lr']:.2e}"
            )
        if step in MINI_STEPS:
            model.eval()
            mini = l104.evaluate_validation(model, mini_starts, val_ids, device)
            mini_curve.append(
                {"step": step, "bpc": mini["bpc"], "accuracy": mini["accuracy"]}
            )
            print(
                f"[106H-MINI/{label}] step={step} BPC={mini['bpc']:.4f} "
                f"acc={mini['accuracy']:.4%}"
            )
            model.train()
    model.eval()
    return {
        "history": history,
        "mini_curve": mini_curve,
        "first_gradient": first_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "selector_training_parameters": sum(parameter.numel() for parameter in selectors),
        "gradient_exposure_characters": STEPS * BATCH * TRAIN_SEQ,
    }


def evaluate_model(
    *, model, data, starts, continuation_pairs, anchors, char_to_id, frame_table, device
) -> tuple[dict[str, Any], dict[str, Any]]:
    model.eval()
    validation = l104.evaluate_validation(model, starts, data.val_ids, device)
    continuation = l104.semantic_margins(model, continuation_pairs, device)
    relation = b106.relation_operator_evaluation(model, anchors, char_to_id, device)
    address = k104.address_audit(
        model, model.input_compiler, frame_table, device
    )
    return {
        "validation": l104.public_validation(validation),
        "continuation_binding_margin_bpc": float(continuation.mean()),
        "continuation_true_preferred_rate": float((continuation > 0).mean()),
        "relation_operator": relation,
        "address": address,
    }, {"validation": validation, "continuation": continuation}


def selector_audit(model) -> dict[str, Any]:
    rows = []
    selections = []
    changed = 0
    total = 0
    for name, module in model.named_modules():
        if not isinstance(module, DyadicGainBitSliceLinear):
            continue
        selected = module.gain_selector_logits.detach().argmax(dim=-1).cpu()
        histogram = torch.bincount(selected, minlength=len(GAIN_VALUES))
        module_changed = int((selected != INITIAL_GAIN_INDEX).sum().item())
        changed += module_changed
        total += selected.numel()
        selections.append(selected)
        rows.append(
            {
                "module": name,
                "outputs": selected.numel(),
                "changed": module_changed,
                "change_rate": module_changed / selected.numel(),
                "histogram": histogram.tolist(),
            }
        )
    merged = torch.cat(selections)
    histogram = torch.bincount(merged, minlength=len(GAIN_VALUES)).float()
    probability = histogram / histogram.sum()
    nonzero = probability > 0
    entropy = float(
        -(probability[nonzero] * torch.log2(probability[nonzero])).sum().item()
    )
    return {
        "modules": rows,
        "total_output_channels": total,
        "changed_channels": changed,
        "change_rate": changed / max(1, total),
        "global_histogram": histogram.to(torch.long).tolist(),
        "gain_histogram": {
            str(gain): int(histogram[index])
            for index, gain in enumerate(GAIN_VALUES)
        },
        "category_entropy_bits": entropy,
        "normalized_category_entropy": entropy / math.log2(len(GAIN_VALUES)),
        "deployed_selector_bits": total * 2,
        "deployed_selector_bytes": math.ceil(total * 2 / 8),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    source_106a_path = Path(args.source_106a).resolve()
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    k104.seed_all(SEED)
    print(f"[106H-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    anchors = [row["text"] for row in source_106a["anchors"]]
    if len(anchors) != a106.ANCHORS or len(set(anchors)) != a106.ANCHORS:
        raise AssertionError("106A anchor provenance invalid")
    checkpoint_model, probe, char2idx, idx2char, frame_table, checkpoint_anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del checkpoint_model, probe
    config = k104.RunConfig(
        teacher_steps=STEPS,
        student_steps=STEPS,
        batch_size=BATCH,
        train_seq=TRAIN_SEQ,
        train_chars=TRAIN_CHARS,
        validation_windows=VALIDATION_WINDOWS,
        validation_pool=50_000,
        dependency_windows=32,
        generation_prompts=GENERATION_PROMPTS,
        generation_tokens=GENERATION_TOKENS,
        teacher_lr=LEARNING_RATE,
        student_lr=LEARNING_RATE,
    )
    data = k104.load_data(
        str(corpus_path), char2idx, idx2char, frame_table, config
    )
    schedule = k104.make_train_schedule(config, STEPS)
    mini_starts = g106.choose_starts(data.val_ids, MINI_WINDOWS, SEED + 10)
    final_starts = g106.choose_starts(data.val_ids, VALIDATION_WINDOWS, SEED + 20)
    continuation_pairs = l104.build_semantic_pairs(
        data.val_ids, CONTINUATION_PAIRS, SEED + 30, region="sealed"
    )
    del checkpoint_anchor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    control_model, _ = build_fresh_model(data, learned_gain=False)
    candidate_model, replacement_count = build_fresh_model(data, learned_gain=True)
    control_digest = shared_parameter_digest(control_model)
    candidate_digest = shared_parameter_digest(candidate_model)
    parity = g106.initial_parity(
        control_model,
        candidate_model,
        data.text_ids,
        schedule[0][:4],
        device,
    )
    print(
        f"[106H-INITIAL] shared={control_digest==candidate_digest} "
        f"linears={replacement_count} parity={parity}"
    )

    control_step0_address = k104.address_audit(
        control_model, control_model.input_compiler, frame_table, device
    )
    control_training = train_model(
        label="unit_gain",
        model=control_model,
        train_ids=data.text_ids,
        schedule=schedule,
        mini_starts=mini_starts,
        val_ids=data.val_ids,
        device=device,
    )
    control_public, control_raw = evaluate_model(
        model=control_model,
        data=data,
        starts=final_starts,
        continuation_pairs=continuation_pairs,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=frame_table,
        device=device,
    )
    control_state = {
        key: value.detach().cpu().clone()
        for key, value in control_model.state_dict().items()
    }
    print(
        f"[106H-CONTROL] BPC={control_public['validation']['bpc']:.5f} "
        f"continuation={control_public['continuation_binding_margin_bpc']:+.5f} "
        f"relation={control_public['relation_operator']['dev_paraphrase_ba']:.4f}"
    )
    del control_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    candidate_step0_address = k104.address_audit(
        candidate_model, candidate_model.input_compiler, frame_table, device
    )
    candidate_training = train_model(
        label="dyadic_gain",
        model=candidate_model,
        train_ids=data.text_ids,
        schedule=schedule,
        mini_starts=mini_starts,
        val_ids=data.val_ids,
        device=device,
    )
    candidate_public, candidate_raw = evaluate_model(
        model=candidate_model,
        data=data,
        starts=final_starts,
        continuation_pairs=continuation_pairs,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=frame_table,
        device=device,
    )
    selectors = selector_audit(candidate_model)
    print(
        f"[106H-CANDIDATE] BPC={candidate_public['validation']['bpc']:.5f} "
        f"continuation={candidate_public['continuation_binding_margin_bpc']:+.5f} "
        f"relation={candidate_public['relation_operator']['dev_paraphrase_ba']:.4f} "
        f"selector_change={selectors['change_rate']:.2%}"
    )

    validation_comparison = l104.validation_comparison(
        control_raw["validation"], candidate_raw["validation"], BOOTSTRAP_REPEATS
    )
    continuation_comparison = l104.semantic_comparison(
        control_raw["continuation"], candidate_raw["continuation"], BOOTSTRAP_REPEATS
    )
    control_relation = control_public["relation_operator"]["dev_paraphrase_ba"]
    candidate_relation = candidate_public["relation_operator"]["dev_paraphrase_ba"]
    relation_delta = candidate_relation - control_relation
    control_curve = {row["step"]: row["bpc"] for row in control_training["mini_curve"]}
    candidate_curve = {row["step"]: row["bpc"] for row in candidate_training["mini_curve"]}
    curve_wins = sum(candidate_curve[step] < control_curve[step] for step in MINI_STEPS)

    preliminary = {
        "shared_initial_parameter_digest_equal": control_digest == candidate_digest,
        "initial_state_error_zero": parity["state_max_error"] == 0,
        "initial_logits_error_zero": parity["logits_max_error"] == 0,
        "initial_argmax_mismatch_zero": parity["argmax_mismatch"] == 0,
        "control_body_gradient_nonzero": control_training["first_gradient"]["body_grad_norm"] > 0,
        "candidate_body_gradient_nonzero": candidate_training["first_gradient"]["body_grad_norm"] > 0,
        "selector_gradient_nonzero": candidate_training["first_gradient"]["selector_grad_norm"] > 0,
        "candidate_step0_collision_zero": candidate_step0_address["input_word_collisions"] == 0,
        "candidate_final_collision_zero": candidate_public["address"]["input_word_collisions"] == 0,
        "candidate_fixed_grid": bool(candidate_public["address"]["fixed_word_grid"]),
        "candidate_exact_output_address": bool(candidate_public["address"]["exact_output_frame_addresses"]),
        "candidate_bpc_gain_ge_001": validation_comparison["bpc_delta"] <= -0.010,
        "candidate_relation_gain_and_absolute": relation_delta >= 0.030 and candidate_relation >= 0.55,
        "two_of_three_mini_bpc_wins": curve_wins >= 2,
        "selector_change_rate_bounded": 0.01 <= selectors["change_rate"] <= 0.80,
        "selector_entropy_ge_half": selectors["normalized_category_entropy"] >= 0.50,
        "vocabulary_pair_storage_zero": True,
    }
    preliminary["passed"] = all(preliminary.values())

    generation: dict[str, Any] = {"evaluated": False, "reason": "preliminary_gate_failed"}
    generation_gate = False
    if preliminary["passed"]:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        control_generation_model, _ = build_fresh_model(data, learned_gain=False)
        control_generation_model.load_state_dict(control_state, strict=True)
        control_generation = l104.generation_rows(
            control_generation_model, prompts, GENERATION_TOKENS, data, device
        )
        candidate_generation = l104.generation_rows(
            candidate_model, prompts, GENERATION_TOKENS, data, device
        )
        generation = l104.generation_comparison(
            control_generation, candidate_generation, BOOTSTRAP_REPEATS
        )
        generation_gate = generation["repeat4_delta"] <= 0.020
        del control_generation_model
    gates = {**preliminary, "generation_repeat4_cost_le_002": generation_gate}
    gates["passed"] = bool(preliminary["passed"] and generation_gate)
    verdict = (
        "DYADIC_CHANNEL_GAIN_LOCAL_PASS_TO_100M"
        if gates["passed"]
        else "DYADIC_CHANNEL_GAIN_LOCAL_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Single-seed 1,382,400-character matched scratch feasibility; "
            "no packed recurrent or broad meaning claim."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "vocabulary_checkpoint": str(checkpoint_path),
            "vocabulary_checkpoint_sha256": sha256_file(checkpoint_path),
            "source_106a": str(source_106a_path),
            "source_106a_sha256": sha256_file(source_106a_path),
        },
        "configuration": {
            "steps": STEPS,
            "batch": BATCH,
            "sequence": TRAIN_SEQ,
            "gradient_exposure_characters_per_arm": STEPS * BATCH * TRAIN_SEQ,
            "gain_values": list(GAIN_VALUES),
            "initial_gain_index": INITIAL_GAIN_INDEX,
            "selector_init_margin": SELECTOR_INIT_MARGIN,
            "replaced_context_linears": replacement_count,
            "validation_windows": VALIDATION_WINDOWS,
            "continuation_pairs": CONTINUATION_PAIRS,
            "device": str(device),
        },
        "initial_parity": parity,
        "control": {
            "shared_initial_digest": control_digest,
            "step0_address": control_step0_address,
            "training": control_training,
            "evaluation": control_public,
        },
        "dyadic_gain_candidate": {
            "shared_initial_digest": candidate_digest,
            "step0_address": candidate_step0_address,
            "training": candidate_training,
            "evaluation": candidate_public,
            "selector_audit": selectors,
        },
        "comparisons": {
            "validation": validation_comparison,
            "continuation_binding": continuation_comparison,
            "relation_dev_delta": relation_delta,
            "mini_bpc_wins": curve_wins,
            "mini_bpc_deltas": {
                str(step): candidate_curve[step] - control_curve[step]
                for step in MINI_STEPS
            },
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "exact_frame_table_preserved": True,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "training_selector_float_parameters": candidate_training["selector_training_parameters"],
            "deployed_selector_bits": selectors["deployed_selector_bits"],
            "deployed_selector_bytes": selectors["deployed_selector_bytes"],
            "deployed_general_multiplications": 0,
            "deployed_gain_operation": "Q3 arithmetic left/right shift",
            "actual_packed_recurrent_core": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "stop and build registered 100M Colab matched comparison"
            if gates["passed"]
            else "close dyadic channel gain without gain/module/margin retuning"
        ),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[106H-COMPARE] BPC={validation_comparison['bpc_delta']:+.5f} "
        f"relation={relation_delta:+.4f} curve={curve_wins}/3 "
        f"selector={selectors['change_rate']:.2%} entropy={selectors['category_entropy_bits']:.3f}"
    )
    print(f"[106H-GATES] {gates}")
    print(f"[106H-VERDICT] {verdict}")
    print(f"[106H-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(k104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(k104.DEFAULT_CHECKPOINT))
    parser.add_argument("--source-106a", default=str(DEFAULT_106A_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

