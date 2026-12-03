#!/usr/bin/env python3
"""GLIM3_16: Pareto compression of the successful GLIM3_14 mass rotor."""

import json
import math
import os

import numpy as np
import torch

import GLIM3_14_COLAB as g14


CODE_VERSION = "GLIM3_16"
RESULTS_PATH = os.environ.get(
    "GLIM3_16_RESULTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "glim3_16_rotor_pareto_results.json"),
)

CONFIGS = (
    {"name": "k4_q8_p8", "top_k": 4, "mass_bits": 8, "phase_bits": 8},
    {"name": "k8_q8_p8", "top_k": 8, "mass_bits": 8, "phase_bits": 8},
    {"name": "k16_q8_p8", "top_k": 16, "mass_bits": 8, "phase_bits": 8},
    {"name": "k16_q12_p12", "top_k": 16, "mass_bits": 12, "phase_bits": 12},
    {"name": "k40_q16_p16", "top_k": 40, "mass_bits": 16, "phase_bits": 16},
)

REPEAT4_GATE = 0.10
CYCLE_GATE = 0.15
CROSS6_GATE = 0.15
UNIQUE_GATE = 0.40
SWITCH_GATE = 0.20
CHOSEN_NLL_GATE = 2.60


def reverse_bits(value, bits):
    result = 0
    for _ in range(bits):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result


def make_weight_lut(mass_bits):
    scale = (1 << mass_bits) - 1
    return np.asarray(
        [
            max(
                1,
                int(
                    round(
                        scale
                        * math.exp(
                            -(delta_q / g14.ROTOR_LOGIT_Q)
                            * g14.ROTOR_TEMPERATURE_DEN
                            / g14.ROTOR_TEMPERATURE_NUM
                        )
                    )
                ),
            )
            for delta_q in range(g14.ROTOR_MAX_DELTA_Q + 1)
        ],
        dtype=np.int64,
    )


def integer_choice(logits, config, seed, step, weight_lut):
    scores = logits.detach().float().clone()
    scores[..., 0] = -torch.inf
    k = min(config["top_k"], scores.size(-1) - 1)
    top_values, top_indices = torch.topk(scores, k=k, dim=-1)
    values_q = torch.round(top_values[0] * g14.ROTOR_LOGIT_Q).to(torch.int32).cpu().numpy()
    indices = top_indices[0].to(torch.int64).cpu().numpy()
    deltas = np.clip(values_q[0] - values_q, 0, g14.ROTOR_MAX_DELTA_Q)
    weights = weight_lut[deltas]
    total = int(weights.sum())
    phase_mask = (1 << config["phase_bits"]) - 1
    phase = reverse_bits((int(seed) + int(step)) & phase_mask, config["phase_bits"])
    target = min((phase * total) >> config["phase_bits"], total - 1)
    rank = int(np.searchsorted(np.cumsum(weights), target, side="right"))
    return int(indices[rank]), rank


def prompt_seed(model, prompt_ids, phase_bits, offset):
    seed = 0x1D0F ^ int(offset)
    for token_id in prompt_ids:
        seed = g14._fold_glim_frame(seed, model.frame_table[token_id])
    return seed & ((1 << phase_bits) - 1)


def run_config(model, prompt, data, config, offset, weight_lut):
    prompt_ids = [data.char2idx.get(char, 0) for char in prompt]
    if not prompt_ids or 0 in prompt_ids:
        raise AssertionError(f"prompt contains checkpoint OOV: {prompt!r}")
    seed = prompt_seed(model, prompt_ids, config["phase_bits"], offset)
    recurrent = None
    generated_ids = []
    generated_chars = []
    switches = []
    ranks = []
    nlls = []
    signatures = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=g14.DEVICE)
            with g14.autocast_ctx():
                logits, recurrent, state = model.step_token(token, recurrent)
        for step in range(g14.GEN_MAX_NEW_TOKENS):
            argmax_id = int(logits[..., 1:].argmax(dim=-1).item()) + 1
            next_id, rank = integer_choice(logits, config, seed, step, weight_lut)
            generated_ids.append(next_id)
            generated_chars.append(data.idx2char.get(next_id, ""))
            switches.append(float(next_id != argmax_id))
            ranks.append(float(rank))
            nlls.append(g14._chosen_nll(logits, next_id))
            _, _, signature, _ = g14._state_codes(state)
            signatures.append(signature)
            token = torch.tensor([next_id], device=g14.DEVICE)
            with g14.autocast_ctx():
                logits, recurrent, state = model.step_token(token, recurrent)
    continuation = "".join(generated_chars)
    return {
        "config": config["name"],
        "prompt": prompt,
        "offset": int(offset),
        "continuation": continuation,
        "text": prompt + continuation,
        "metrics": g14._trajectory_text_metrics(continuation, generated_ids),
        "switch_rate": g14._mean_or_zero(switches),
        "chosen_rank": g14._mean_or_zero(ranks),
        "chosen_nll": g14._mean_or_zero(nlls),
        "state_unique": len(set(signatures)) / max(len(signatures), 1),
    }


def summarize(runs, config):
    offsets = {}
    for run in runs:
        offsets.setdefault(run["offset"], []).append(run["continuation"])
    summary = {
        "repeat4": g14._mean_or_zero([run["metrics"]["repeat4"] for run in runs]),
        "cycle": g14._mean_or_zero(
            [run["metrics"]["suffix_cycle_ratio"] for run in runs]
        ),
        "unique": g14._mean_or_zero(
            [run["metrics"]["unique_char_ratio"] for run in runs]
        ),
        "cross6": g14._mean_or_zero(
            [g14.pairwise_ngram_jaccard(texts, width=6) for texts in offsets.values()]
        ),
        "switch_rate": g14._mean_or_zero([run["switch_rate"] for run in runs]),
        "chosen_rank": g14._mean_or_zero([run["chosen_rank"] for run in runs]),
        "chosen_nll": g14._mean_or_zero([run["chosen_nll"] for run in runs]),
        "state_unique": g14._mean_or_zero([run["state_unique"] for run in runs]),
        "logical_state_bits": int(config["phase_bits"] * 2),
        "candidate_mass_adds_per_token": int(config["top_k"]),
    }
    summary["gates"] = {
        "repeat4": summary["repeat4"] <= REPEAT4_GATE,
        "cycle": summary["cycle"] <= CYCLE_GATE,
        "cross6": summary["cross6"] <= CROSS6_GATE,
        "unique": summary["unique"] >= UNIQUE_GATE,
        "active": summary["switch_rate"] >= SWITCH_GATE,
        "chosen_nll": summary["chosen_nll"] <= CHOSEN_NLL_GATE,
    }
    summary["pass"] = all(summary["gates"].values())
    return summary


def verify_phase_permutations():
    for bits in (8, 12, 16):
        values = {reverse_bits(index, bits) for index in range(1 << bits)}
        if len(values) != (1 << bits):
            raise AssertionError(f"{bits}-bit phase is not a permutation")
    print("[VERIFY-16] 8/12/16-bit phase permutations passed")


def main():
    print(f"[DEVICE] {g14.DEVICE} | AMP={g14.USE_AMP} dtype={g14.AMP_DTYPE}")
    print("[MODE] frozen GLIM3_05 rotor Pareto compression; no training")
    verify_phase_permutations()
    data = g14.load_data()
    model, probe, source_result = g14.load_frozen_source(data)
    del probe
    digest_before = g14._module_digest(model)
    config_results = {}
    all_runs = {}
    for config in CONFIGS:
        modulus = 1 << config["phase_bits"]
        offsets = (0, modulus // 4, modulus // 2, 3 * modulus // 4)
        weight_lut = make_weight_lut(config["mass_bits"])
        runs = []
        for offset in offsets:
            for prompt in g14.PROMPTS:
                run = run_config(model, prompt, data, config, offset, weight_lut)
                runs.append(run)
                if offset == 0:
                    print(f"[16-GEN/{config['name']}] {run['text']}")
        summary = summarize(runs, config)
        config_results[config["name"]] = {"configuration": config, **summary}
        all_runs[config["name"]] = runs
        print(
            f"[16-PARETO/{config['name']}] repeat4={summary['repeat4']:.4f} "
            f"cycle={summary['cycle']:.4f} cross6={summary['cross6']:.4f} "
            f"unique={summary['unique']:.4f} switch={summary['switch_rate']:.3f} "
            f"rank={summary['chosen_rank']:.2f} nll={summary['chosen_nll']:.3f} "
            f"pass={summary['pass']}"
        )
    if g14._module_digest(model) != digest_before:
        raise AssertionError("Pareto evaluation mutated the frozen source model")

    survivors = [
        config for config in CONFIGS if config_results[config["name"]]["pass"]
    ]
    selected = survivors[0]["name"] if survivors else None
    verdict = "ROTOR_PARETO_SURVIVOR" if selected else "ROTOR_COMPRESSION_FAIL"
    next_step = (
        f"GLIM3_17: long-horizon cycle test for {selected}"
        if selected
        else "return to GLIM3_14 q16/k40 anchor"
    )
    result = {
        "code_version": CODE_VERSION,
        "source_checkpoint": g14.SOURCE_CHECKPOINT_PATH,
        "source_result": source_result,
        "gates": {
            "repeat4": REPEAT4_GATE,
            "cycle": CYCLE_GATE,
            "cross6": CROSS6_GATE,
            "unique": UNIQUE_GATE,
            "switch": SWITCH_GATE,
            "chosen_nll": CHOSEN_NLL_GATE,
        },
        "config_results": config_results,
        "selected": selected,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "training": 0,
            "backward": 0,
            "optimizer": 0,
            "random_calls": 0,
            "packed_xnor_executed": 0,
        },
        "runs": all_runs,
    }
    g14._atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 16 - INTEGER ROTOR PARETO VERDICT")
    print("=" * 118)
    print(f"survivors={[config['name'] for config in survivors]} selected={selected}")
    if selected:
        winner = config_results[selected]
        print(
            f"winner repeat4={winner['repeat4']:.4f} cycle={winner['cycle']:.4f} "
            f"cross6={winner['cross6']:.4f} unique={winner['unique']:.4f} "
            f"state={winner['logical_state_bits']} bits adds={winner['candidate_mass_adds_per_token']}/tok"
        )
    print("training=0 | backward=0 | optimizer=0 | packed-XNOR executed=0")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
