#!/usr/bin/env python3
"""GLIM3_62: frozen causal anatomy of the GLIM3_61 relation branch.

This experiment adds no learning rule. It replays the registered GLIM3_31
anchor and the final GLIM3_61 relation-prototype checkpoint, then removes the
prototype contribution globally and one layer at a time. The purpose is to
separate three causes of the failed semantic trajectory: branch bypass,
harmful relation content, and conflicting layer placement.
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_30_COLAB as g30
import GLIM3_61_COLAB as g61


CODE_VERSION = "GLIM3_62"
SOURCE_61_CHECKPOINT = os.environ.get(
    "GLIM3_62_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_61_relation_prototype_step6000.pt",
)
SOURCE_61_RESULTS = os.environ.get(
    "GLIM3_62_SOURCE_RESULTS",
    "/content/drive/MyDrive/glim3_61_relation_prototype_results.json",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_62_RESULTS",
    "/content/drive/MyDrive/glim3_62_relation_branch_causal_anatomy_results.json",
)

FULL_EVAL_WINDOWS = 512
LAYER_EVAL_WINDOWS = 256
TRACE_WINDOWS = 32
FINAL_SCALE = g61.PROTOTYPE_FINAL_SCALE
SEED = g21.SEED + 62000

BYPASS_TOP1_GATE = 0.01
BYPASS_BPC_GATE = 0.003
BYPASS_SEMANTIC_GATE = 0.005
CONTENT_HARM_GATE = 0.010
LAYER_CONFLICT_GATE = 0.010


def _atomic_json_dump(payload, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _load_json(path):
    with open(path, "r", encoding="utf-8") as input_file:
        return json.load(input_file)


def _load_models(data):
    source_payload, source_result, source_final = g61._load_source(data)
    if not os.path.exists(SOURCE_61_CHECKPOINT):
        raise FileNotFoundError(
            f"GLIM3_61 candidate checkpoint not found: {SOURCE_61_CHECKPOINT}"
        )
    if not os.path.exists(SOURCE_61_RESULTS):
        raise FileNotFoundError(f"GLIM3_61 result not found: {SOURCE_61_RESULTS}")

    result61 = _load_json(SOURCE_61_RESULTS)
    if result61.get("code_version") != "GLIM3_61":
        raise AssertionError("62 requires the registered GLIM3_61 result")
    if result61.get("verdict") != "BINARY_RELATION_PROTOTYPE_FORMULA_REJECT":
        raise AssertionError("unexpected GLIM3_61 verdict")

    checkpoint61 = g21._torch_load_checkpoint(SOURCE_61_CHECKPOINT)
    required = {
        "code_version",
        "architecture",
        "arm",
        "model_state",
        "probe_state",
        "char2idx",
        "step",
        "measurements",
    }
    missing = sorted(required - set(checkpoint61))
    if missing:
        raise KeyError(f"GLIM3_61 checkpoint missing keys: {missing}")
    if checkpoint61["code_version"] != "GLIM3_61":
        raise AssertionError("candidate checkpoint code version differs")
    if checkpoint61["arm"] != "relation_prototype":
        raise AssertionError("62 requires the relation-prototype arm")
    if int(checkpoint61["step"]) != g61.TOTAL_STEPS:
        raise AssertionError("candidate checkpoint is not step 6000")
    if checkpoint61["char2idx"] != data.char2idx:
        raise AssertionError("candidate checkpoint vocabulary differs")

    source_model, source_probe = g30._build_model(data, source_payload)
    candidate_model, candidate_probe = g61._build_arm(
        data, source_payload, "relation_prototype"
    )
    candidate_model.load_state_dict(checkpoint61["model_state"], strict=True)
    candidate_probe.load_state_dict(checkpoint61["probe_state"], strict=True)
    source_model.eval()
    source_probe.eval()
    candidate_model.eval()
    candidate_probe.eval()
    for parameter in source_model.parameters():
        parameter.requires_grad_(False)
    for parameter in source_probe.parameters():
        parameter.requires_grad_(False)
    for parameter in candidate_model.parameters():
        parameter.requires_grad_(False)
    for parameter in candidate_probe.parameters():
        parameter.requires_grad_(False)
    return {
        "source_model": source_model,
        "source_probe": source_probe,
        "candidate_model": candidate_model,
        "candidate_probe": candidate_probe,
        "source_final": source_final,
        "source_result": source_result,
        "result61": result61,
        "checkpoint61": checkpoint61,
    }


def _set_layer_scales(model, disabled_layer=None, all_off=False):
    scales = []
    for index, layer in enumerate(model.context_layers):
        if not isinstance(layer, g61.BinaryRelationPrototypeLayer):
            raise AssertionError("candidate context layer lost prototype type")
        scale = 0.0 if all_off or index == disabled_layer else FINAL_SCALE
        layer.prototype_scale = scale
        scales.append(scale)
    return scales


def _mix_audit(model):
    layers = []
    for index, layer in enumerate(model.context_layers):
        raw = layer.prototype_mix.detach().float().cpu()
        prototype = layer.prototype_weight.detach().float().cpu()
        layers.append(
            {
                "layer": index,
                "mix_abs_mean": float(raw.abs().mean().item()),
                "mix_l2": float(raw.square().sum().sqrt().item()),
                "mix_near_zero": float((raw.abs() < 1e-3).float().mean().item()),
                "prototype_abs_mean": float(prototype.abs().mean().item()),
                "prototype_l2": float(
                    prototype.square().sum().sqrt().item()
                ),
            }
        )
    return {
        "layers": layers,
        "mean_mix_abs": float(np.mean([item["mix_abs_mean"] for item in layers])),
        "mean_mix_l2": float(np.mean([item["mix_l2"] for item in layers])),
        "mean_mix_near_zero": float(
            np.mean([item["mix_near_zero"] for item in layers])
        ),
    }


def _teacher_trace(model, data):
    rng = np.random.default_rng(SEED + 1)
    positions = rng.choice(
        len(data.val_starts), size=TRACE_WINDOWS, replace=False, shuffle=False
    )
    starts = data.val_starts[positions]
    x, y = g21.pack_batch(starts, data.val_ids)
    with torch.inference_mode():
        with g21.autocast_ctx():
            logits = model(x)
        logits32 = logits.float()
        losses = F.cross_entropy(
            logits32.reshape(-1, logits32.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).reshape_as(y)
        top1 = logits32.argmax(dim=-1)
        top2 = logits32.topk(2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
    return {
        "logits": logits.detach().to(device="cpu", dtype=torch.float16),
        "top1": top1.detach().cpu(),
        "loss_bits": (losses / math.log(2)).detach().cpu(),
        "top1_margin": margin.detach().cpu(),
        "windows": TRACE_WINDOWS,
    }


def _compare_traces(full, ablated):
    delta = full["logits"].float() - ablated["logits"].float()
    return {
        "top1_switch_rate": float(
            (full["top1"] != ablated["top1"]).float().mean().item()
        ),
        "logit_delta_abs_mean": float(delta.abs().mean().item()),
        "logit_delta_rms": float(delta.square().mean().sqrt().item()),
        "logit_delta_max": float(delta.abs().max().item()),
        "bpc_full_minus_ablated": float(
            (full["loss_bits"] - ablated["loss_bits"]).mean().item()
        ),
        "top1_margin_full": float(full["top1_margin"].mean().item()),
        "top1_margin_ablated": float(
            ablated["top1_margin"].mean().item()
        ),
    }


def _measure(
    name,
    model,
    probe,
    data,
    semantic_pairs,
    windows,
    generation=False,
):
    validation = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        windows,
        SEED + 2,
    )
    semantic = g61.semantic_continuation_metric(model, semantic_pairs)
    result = {
        "name": name,
        "validation": validation,
        "semantic_continuation": semantic,
    }
    if generation:
        prefix = g22.prefix_dependency(model, data)
        order = g24.order_dependency(model, data)
        runs, generation_result = g21.packed_generation_set21(
            model, data, f"62-{name}"
        )
        result.update(
            {
                "prefix_dependency": prefix,
                "order_dependency": order,
                "generation": generation_result,
                "runs": runs,
            }
        )
    return result


def _classify(source, full, off, layer_off, trace_delta):
    source_semantic = float(source["semantic_continuation"]["margin_bpc"])
    full_semantic = float(full["semantic_continuation"]["margin_bpc"])
    off_semantic = float(off["semantic_continuation"]["margin_bpc"])
    full_bpc = float(full["validation"]["glim_bpc"])
    off_bpc = float(off["validation"]["glim_bpc"])
    branch_semantic_effect = full_semantic - off_semantic
    branch_bpc_effect = off_bpc - full_bpc
    base_rewire_semantic_loss = off_semantic - source_semantic
    layer_effects = [
        full_semantic
        - float(item["semantic_continuation"]["margin_bpc"])
        for item in layer_off
    ]
    bypass = (
        trace_delta["top1_switch_rate"] <= BYPASS_TOP1_GATE
        and abs(branch_bpc_effect) <= BYPASS_BPC_GATE
        and abs(branch_semantic_effect) <= BYPASS_SEMANTIC_GATE
    )
    harmful = (
        branch_semantic_effect <= -CONTENT_HARM_GATE
        and abs(off_semantic - source_semantic)
        < abs(full_semantic - source_semantic)
    )
    conflict = (
        max(layer_effects) >= LAYER_CONFLICT_GATE
        and min(layer_effects) <= -LAYER_CONFLICT_GATE
    )
    if bypass:
        verdict = "RELATION_BRANCH_BYPASSED"
        next_step = (
            "give the relation branch gradient-isolated local responsibility; "
            "do not add more global-CE training"
        )
    elif harmful:
        verdict = "RELATION_CONTENT_HARMFUL"
        next_step = "close this prototype content formula and return to the 31 anchor"
    elif conflict:
        verdict = "RELATION_LAYER_PLACEMENT_CONFLICT"
        next_step = "retain only causally helpful layer placements in the next formula"
    elif branch_semantic_effect >= CONTENT_HARM_GATE:
        verdict = "RELATION_BRANCH_HELPFUL_BUT_INSUFFICIENT"
        next_step = "preserve the branch and isolate why the jointly trained base lost meaning"
    else:
        verdict = "RELATION_BRANCH_CAUSAL_ANATOMY_INCONCLUSIVE"
        next_step = "do not authorize a new learning formula from this checkpoint"
    return {
        "verdict": verdict,
        "next": next_step,
        "branch_semantic_effect_bpc": branch_semantic_effect,
        "branch_bpc_gain": branch_bpc_effect,
        "base_rewire_semantic_loss_bpc": base_rewire_semantic_loss,
        "source_to_full_semantic_change_bpc": full_semantic - source_semantic,
        "layer_semantic_effects_bpc": layer_effects,
        "gates": {
            "bypass": bypass,
            "harmful_content": harmful,
            "layer_conflict": conflict,
        },
    }


def run(data):
    loaded = _load_models(data)
    source_model = loaded["source_model"]
    source_probe = loaded["source_probe"]
    model = loaded["candidate_model"]
    probe = loaded["candidate_probe"]
    semantic_pairs = g61._build_semantic_pairs(data)

    print(
        f"[SOURCE-62] 31={g61.SOURCE_CHECKPOINT_PATH} "
        f"61={SOURCE_61_CHECKPOINT} strict-load=PASS vocab=PASS"
    )
    print("[MODE] frozen branch ablation; training=0 backward=0 optimizer=0")

    source = _measure(
        "source31",
        source_model,
        source_probe,
        data,
        semantic_pairs,
        FULL_EVAL_WINDOWS,
        generation=True,
    )

    _set_layer_scales(model)
    full_trace = _teacher_trace(model, data)
    full = _measure(
        "relation_on",
        model,
        probe,
        data,
        semantic_pairs,
        FULL_EVAL_WINDOWS,
        generation=True,
    )
    diagnostics = g61.prototype_diagnostics(model, data)
    mix_audit = _mix_audit(model)

    _set_layer_scales(model, all_off=True)
    off_trace = _teacher_trace(model, data)
    off = _measure(
        "relation_off",
        model,
        probe,
        data,
        semantic_pairs,
        FULL_EVAL_WINDOWS,
        generation=True,
    )
    trace_delta = _compare_traces(full_trace, off_trace)
    del full_trace, off_trace

    layer_off = []
    for index in range(len(model.context_layers)):
        scales = _set_layer_scales(model, disabled_layer=index)
        measurement = _measure(
            f"layer_{index}_off",
            model,
            probe,
            data,
            semantic_pairs,
            LAYER_EVAL_WINDOWS,
            generation=False,
        )
        measurement["prototype_scales"] = scales
        layer_off.append(measurement)
        print(
            f"[62-LAYER-OFF/{index}] "
            f"BPC={measurement['validation']['glim_bpc']:.4f} "
            f"semantic={measurement['semantic_continuation']['margin_bpc']:+.4f}"
        )

    _set_layer_scales(model)
    classification = _classify(source, full, off, layer_off, trace_delta)
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Did GLIM3_61 bypass the active relation branch, learn harmful "
            "relation content, or place the branch in conflicting layers?"
        ),
        "invariant": {
            "source_anchor": "GLIM3_31 step5000",
            "candidate": "GLIM3_61 relation_prototype step6000",
            "training_steps": 0,
            "backward_calls": 0,
            "optimizer_state_bytes": 0,
            "parameter_change": 0,
            "same_validation_windows": True,
            "same_semantic_pairs": True,
            "full_prototype_scale": FINAL_SCALE,
        },
        "source": source,
        "relation_on": full,
        "relation_off": off,
        "layer_off": layer_off,
        "teacher_trace_on_vs_off": trace_delta,
        "prototype_diagnostics": diagnostics,
        "mix_audit": mix_audit,
        "classification": classification,
        "verdict": classification["verdict"],
        "next": classification["next"],
        "claims": {
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "packed_prototype_xnor_executed": 0,
            "speed_superiority_claimed": False,
            "semantic_formula_success_claimed": False,
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)

    print("\n" + "=" * 118)
    print("GLIM3 62 - FROZEN RELATION-BRANCH CAUSAL ANATOMY VERDICT")
    print("=" * 118)
    print(
        f"BPC source={source['validation']['glim_bpc']:.4f} "
        f"on={full['validation']['glim_bpc']:.4f} "
        f"off={off['validation']['glim_bpc']:.4f} | "
        f"branch-gain={classification['branch_bpc_gain']:+.4f}"
    )
    print(
        f"semantic source={source['semantic_continuation']['margin_bpc']:+.4f} "
        f"on={full['semantic_continuation']['margin_bpc']:+.4f} "
        f"off={off['semantic_continuation']['margin_bpc']:+.4f} | "
        f"branch-effect={classification['branch_semantic_effect_bpc']:+.4f}"
    )
    print(
        f"teacher top1-switch={trace_delta['top1_switch_rate']:.4f} "
        f"logit-rms={trace_delta['logit_delta_rms']:.4f} "
        f"base-rewire-semantic={classification['base_rewire_semantic_loss_bpc']:+.4f}"
    )
    print(
        "layer semantic effects when present="
        f"{classification['layer_semantic_effects_bpc']}"
    )
    print(
        f"repeat4 source={source['generation']['repeat4']:.4f} "
        f"on={full['generation']['repeat4']:.4f} "
        f"off={off['generation']['repeat4']:.4f}"
    )
    print(f"[GATES] {classification['gates']}")
    print(f"[VERDICT] {classification['verdict']}")
    print(f"[NEXT] {classification['next']}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _classify_counterexamples():
    def item(bpc, semantic):
        return {
            "validation": {"glim_bpc": bpc},
            "semantic_continuation": {"margin_bpc": semantic},
        }

    source = item(4.0, 0.08)
    full = item(4.0, 0.02)
    off = item(4.001, 0.021)
    trace = {"top1_switch_rate": 0.001}
    result = _classify(source, full, off, [item(4.0, 0.02)] * 6, trace)
    if result["verdict"] != "RELATION_BRANCH_BYPASSED":
        raise AssertionError("bypass classifier counterexample failed")

    full = item(4.0, 0.00)
    off = item(4.01, 0.07)
    trace = {"top1_switch_rate": 0.20}
    result = _classify(source, full, off, [item(4.0, 0.00)] * 6, trace)
    if result["verdict"] != "RELATION_CONTENT_HARMFUL":
        raise AssertionError("harmful-content classifier counterexample failed")

    full = item(4.0, 0.04)
    off = item(4.01, 0.02)
    layers = [item(4.0, 0.02), item(4.0, 0.06)] + [item(4.0, 0.04)] * 4
    result = _classify(source, full, off, layers, trace)
    if result["verdict"] != "RELATION_LAYER_PLACEMENT_CONFLICT":
        raise AssertionError("layer-conflict classifier counterexample failed")


def _self_test():
    _classify_counterexamples()
    torch.manual_seed(SEED)
    layer = g61.BinaryRelationPrototypeLayer(64, "relation", (4, 16))
    current = g21.fixed_word(torch.randn(2, 8, 64))
    layer.eval()
    layer.prototype_scale = 0.0
    with torch.inference_mode():
        off = layer(current)
    layer.prototype_scale = FINAL_SCALE
    with torch.inference_mode():
        on = layer(current)
    if torch.equal(on, off):
        raise AssertionError("prototype branch ablation produced no synthetic effect")
    print("[SELF-TEST] classifier=PASS branch-ablation=PASS")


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
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] source61={SOURCE_61_CHECKPOINT}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
