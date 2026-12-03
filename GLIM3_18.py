#!/usr/bin/env python3
"""GLIM3_18: exact integer q6 readout feeding the surviving GLIM rotor."""

import json
import os

import numpy as np
import torch

import GLIM3_14_COLAB as g14
import GLIM3_16 as g16


CODE_VERSION = "GLIM3_18"
LONG_RESULT_PATH = os.environ.get(
    "GLIM3_17_RESULTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "glim3_17_long_horizon_results.json"),
)
RESULTS_PATH = os.environ.get(
    "GLIM3_18_RESULTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "glim3_18_integer_readout_results.json"),
)
PHASE_RUN_OFFSETS = 2


def round_divide_even_signed(values, divisor):
    absolute = values.abs()
    quotient = torch.div(absolute, divisor, rounding_mode="floor")
    remainder = absolute - quotient * divisor
    half = divisor // 2
    increment = (remainder > half) | ((remainder == half) & ((quotient & 1) == 1))
    rounded = quotient + increment.to(quotient.dtype)
    return torch.where(values < 0, -rounded, rounded)


class IntegerQ6Readout:
    def __init__(self, model):
        with torch.inference_mode():
            prototypes, frame_bias = model.output_register()
            prototype_q3 = torch.round(prototypes.float() * 8).to(
                device=g14.DEVICE, dtype=torch.int8
            )
            self.bias_q3 = torch.round(frame_bias.float() * 8).to(
                device=g14.DEVICE, dtype=torch.int32
            )
        self.vocab_size = prototype_q3.size(0)
        # state/prototype are q3, so their 1/64 product scale cancels the q6
        # output scale. The remaining integer divisor is exactly the model's
        # power-of-two readout divisor (32 for D=512), not D itself.
        self.score_divisor_q = int(g14.power_of_two_divisor(model.dim))
        self.padded_vocab_size = ((self.vocab_size + 7) // 8) * 8
        padded = torch.zeros(
            self.padded_vocab_size,
            prototype_q3.size(1),
            device=g14.DEVICE,
            dtype=torch.int8,
        )
        padded[: self.vocab_size] = prototype_q3
        self.prototype_q3_t = padded.transpose(0, 1).contiguous()
        self.token_ids = torch.arange(
            self.vocab_size, device=g14.DEVICE, dtype=torch.int64
        )

    def scores_q6(self, state):
        state_q3 = torch.round(state.detach().float() * 8).to(torch.int8)
        # CUDA's real int8->int32 GEMM requires M>16. Padding rows preserves the
        # first logical stream exactly; GLIM3_19 is responsible for kernel cost.
        padded_rows = max(17, state_q3.size(0))
        padded_state = torch.zeros(
            padded_rows,
            state_q3.size(1),
            device=state_q3.device,
            dtype=torch.int8,
        )
        padded_state[: state_q3.size(0)] = state_q3
        dot = torch._int_mm(padded_state, self.prototype_q3_t)
        dot = dot[: state_q3.size(0), : self.vocab_size]
        scores = (
            round_divide_even_signed(dot, self.score_divisor_q)
            + self.bias_q3 * 8
        )
        scores[..., 0] = torch.iinfo(torch.int32).min // 4
        return scores

    def topk(self, scores_q6, k):
        # Explicit lower-row tie break makes the integer ranking device-independent.
        key = scores_q6.to(torch.int64) * (self.vocab_size + 1) - self.token_ids
        _, indices = torch.topk(key, k=min(k, self.vocab_size - 1), dim=-1)
        values = scores_q6.gather(-1, indices)
        return values, indices


def core_step(model, token_ids, recurrent_states):
    state = model.encode_frames(model.frame_table[token_ids])
    if state.ndim == 3:
        state = state[:, 0]
    if recurrent_states is None:
        recurrent_states = [None] * model.n_layers
    next_recurrent = []
    for layer, cache in zip(model.context_layers, recurrent_states):
        state, next_cache, _ = layer.step(state, cache=cache)
        next_recurrent.append(next_cache)
    return next_recurrent, state


def choice_from_q6(readout, scores_q6, config, seed, step, weight_lut):
    top_values, top_indices = readout.topk(scores_q6, config["top_k"])
    values = top_values[0].to(torch.int32).cpu().numpy()
    indices = top_indices[0].to(torch.int64).cpu().numpy()
    deltas = np.clip(values[0] - values, 0, g14.ROTOR_MAX_DELTA_Q)
    weights = weight_lut[deltas]
    total = int(weights.sum())
    phase_mask = (1 << config["phase_bits"]) - 1
    phase = g16.reverse_bits((int(seed) + int(step)) & phase_mask, config["phase_bits"])
    target = min((phase * total) >> config["phase_bits"], total - 1)
    rank = int(np.searchsorted(np.cumsum(weights), target, side="right"))
    return int(indices[rank]), rank


def selected_config(name):
    mapping = {
        "k16_q8_p8": {"name": name, "top_k": 16, "mass_bits": 8, "phase_bits": 8},
        "k16_q8_p16": {"name": name, "top_k": 16, "mass_bits": 8, "phase_bits": 16},
        "k40_q16_p16": {"name": name, "top_k": 40, "mass_bits": 16, "phase_bits": 16},
    }
    if name not in mapping:
        raise AssertionError(f"unsupported GLIM3_17 survivor: {name}")
    return mapping[name]


def run_integer_path(model, readout, prompt, data, config, offset, weight_lut):
    prompt_ids = [data.char2idx.get(char, 0) for char in prompt]
    if not prompt_ids or 0 in prompt_ids:
        raise AssertionError(f"prompt contains checkpoint OOV: {prompt!r}")
    seed = g16.prompt_seed(model, prompt_ids, config["phase_bits"], offset)
    recurrent = None
    generated_ids = []
    generated_chars = []
    ranks = []
    fp32_q6_errors = []
    amp_q6_errors = []
    fp32_top1_mismatches = []
    amp_top1_mismatches = []
    signatures = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=g14.DEVICE)
            with g14.autocast_ctx():
                recurrent, state = core_step(model, token, recurrent)
        for step in range(g14.GEN_MAX_NEW_TOKENS):
            integer_q6 = readout.scores_q6(state)
            with g14.autocast_ctx():
                amp_logits = model.score_states(state)
            with torch.autocast(device_type=g14.DEVICE.type, enabled=False):
                fp32_logits = model.score_states(state.float())
            amp_q6 = torch.round(amp_logits.detach().float() * 64).to(torch.int32)
            fp32_q6 = torch.round(fp32_logits.detach().float() * 64).to(torch.int32)
            amp_q6[..., 0] = integer_q6[..., 0]
            fp32_q6[..., 0] = integer_q6[..., 0]
            fp32_q6_errors.append(
                int((integer_q6[..., 1:] - fp32_q6[..., 1:]).abs().max().item())
            )
            amp_q6_errors.append(
                int((integer_q6[..., 1:] - amp_q6[..., 1:]).abs().max().item())
            )
            integer_top1 = int(readout.topk(integer_q6, 1)[1][0, 0].item())
            fp32_top1 = int(fp32_logits[..., 1:].argmax(dim=-1).item()) + 1
            amp_top1 = int(amp_logits[..., 1:].argmax(dim=-1).item()) + 1
            fp32_top1_mismatches.append(float(integer_top1 != fp32_top1))
            amp_top1_mismatches.append(float(integer_top1 != amp_top1))
            next_id, rank = choice_from_q6(
                readout, integer_q6, config, seed, step, weight_lut
            )
            generated_ids.append(next_id)
            generated_chars.append(data.idx2char.get(next_id, ""))
            ranks.append(float(rank))
            _, _, signature, _ = g14._state_codes(state)
            signatures.append(signature)
            token = torch.tensor([next_id], device=g14.DEVICE)
            with g14.autocast_ctx():
                recurrent, state = core_step(model, token, recurrent)
    continuation = "".join(generated_chars)
    return {
        "prompt": prompt,
        "offset": int(offset),
        "continuation": continuation,
        "text": prompt + continuation,
        "metrics": g14._trajectory_text_metrics(continuation, generated_ids),
        "chosen_rank": g14._mean_or_zero(ranks),
        "fp32_q6_max_error": max(fp32_q6_errors, default=0),
        "fp32_q6_mean_max_error": g14._mean_or_zero(fp32_q6_errors),
        "amp_q6_max_error": max(amp_q6_errors, default=0),
        "amp_q6_mean_max_error": g14._mean_or_zero(amp_q6_errors),
        "fp32_top1_mismatch": g14._mean_or_zero(fp32_top1_mismatches),
        "amp_top1_mismatch": g14._mean_or_zero(amp_top1_mismatches),
        "state_unique": len(set(signatures)) / max(len(signatures), 1),
    }


def main():
    if not os.path.exists(LONG_RESULT_PATH):
        raise FileNotFoundError(f"GLIM3_17 result not found: {LONG_RESULT_PATH}")
    with open(LONG_RESULT_PATH, "r", encoding="utf-8") as result_file:
        long_result = json.load(result_file)
    if long_result.get("verdict") != "LONG_HORIZON_ROTOR_PASS":
        raise AssertionError("18 requires a passing GLIM3_17 long-horizon result")
    config = selected_config(long_result["selected"])

    print(f"[DEVICE] {g14.DEVICE} | AMP={g14.USE_AMP} dtype={g14.AMP_DTYPE}")
    print(f"[MODE] exact integer q6 readout | rotor={config['name']}")
    data = g14.load_data()
    model, probe, source_result = g14.load_frozen_source(data)
    del probe
    digest_before = g14._module_digest(model)
    readout = IntegerQ6Readout(model)
    weight_lut = g16.make_weight_lut(config["mass_bits"])
    modulus = 1 << config["phase_bits"]
    offsets = (0, modulus // 2)[:PHASE_RUN_OFFSETS]
    runs = []
    for offset in offsets:
        for prompt in g14.PROMPTS:
            run = run_integer_path(
                model, readout, prompt, data, config, offset, weight_lut
            )
            runs.append(run)
            if offset == 0:
                print(f"[18-GEN/integer-q6] {run['text']}")
    if g14._module_digest(model) != digest_before:
        raise AssertionError("18 mutated the frozen source model")

    grouped = {}
    for run in runs:
        grouped.setdefault(run["offset"], []).append(run["continuation"])
    summary = {
        "repeat4": g14._mean_or_zero([run["metrics"]["repeat4"] for run in runs]),
        "cycle": g14._mean_or_zero(
            [run["metrics"]["suffix_cycle_ratio"] for run in runs]
        ),
        "unique": g14._mean_or_zero(
            [run["metrics"]["unique_char_ratio"] for run in runs]
        ),
        "cross6": g14._mean_or_zero(
            [g14.pairwise_ngram_jaccard(texts, width=6) for texts in grouped.values()]
        ),
        "state_unique": g14._mean_or_zero([run["state_unique"] for run in runs]),
        "fp32_q6_max_error": max(run["fp32_q6_max_error"] for run in runs),
        "fp32_q6_mean_max_error": g14._mean_or_zero(
            [run["fp32_q6_mean_max_error"] for run in runs]
        ),
        "amp_q6_max_error": max(run["amp_q6_max_error"] for run in runs),
        "amp_q6_mean_max_error": g14._mean_or_zero(
            [run["amp_q6_mean_max_error"] for run in runs]
        ),
        "fp32_top1_mismatch": g14._mean_or_zero(
            [run["fp32_top1_mismatch"] for run in runs]
        ),
        "amp_top1_mismatch": g14._mean_or_zero(
            [run["amp_top1_mismatch"] for run in runs]
        ),
    }
    gates = {
        "repeat4": summary["repeat4"] <= 0.10,
        "cycle": summary["cycle"] <= 0.20,
        "cross6": summary["cross6"] <= 0.10,
        "unique": summary["unique"] >= 0.30,
        "state_unique": summary["state_unique"] >= 0.90,
        "fp32_q6_identity": summary["fp32_q6_max_error"] <= 1,
        "fp32_top1_identity": summary["fp32_top1_mismatch"] == 0.0,
        "amp_top1_boundary": summary["amp_top1_mismatch"] <= 0.02,
    }
    passed = all(gates.values())
    verdict = "INTEGER_Q6_READOUT_PASS" if passed else "INTEGER_Q6_READOUT_FAIL"
    next_step = (
        "GLIM3_19: bit-sliced readout cost and replay benchmark"
        if passed
        else "keep float score boundary; integer algebra is not behaviorally equivalent"
    )
    result = {
        "code_version": CODE_VERSION,
        "source_checkpoint": g14.SOURCE_CHECKPOINT_PATH,
        "source_result": source_result,
        "long_source": LONG_RESULT_PATH,
        "configuration": config,
        "summary": summary,
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "training": 0,
            "backward": 0,
            "optimizer": 0,
            "random_calls": 0,
            "integer_readout_executed": True,
            "packed_xnor_executed": 0,
            "bit_slice_xnor_eligible_planes": 36,
        },
        "runs": runs,
    }
    g14._atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 18 - INTEGER Q6 READOUT VERDICT")
    print("=" * 118)
    print(
        f"repeat4={summary['repeat4']:.4f} cycle={summary['cycle']:.4f} "
        f"cross6={summary['cross6']:.4f} unique={summary['unique']:.4f}"
    )
    print(
        f"FP32 q6 max-error={summary['fp32_q6_max_error']} "
        f"top1-mismatch={summary['fp32_top1_mismatch']:.4f} | "
        f"AMP q6 max-error={summary['amp_q6_max_error']} "
        f"top1-mismatch={summary['amp_top1_mismatch']:.4f} "
        f"state-unique={summary['state_unique']:.4f}"
    )
    print("integer-readout executed=True | packed-XNOR executed=0 | training=0 backward=0")
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
