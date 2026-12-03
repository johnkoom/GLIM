#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-652: C/J/T component probabilities as an open-vocabulary output composer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL as g648
import GLIM3_649_COMPOSITIONAL_OPEN_VOCAB_OUTPUT_LOCAL as g649
import GLIM3_650_DENSE_OPEN_VOCAB_GRAFT_LOCAL as g650


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_652_CJT_OPEN_VOCAB_COMPOSER_V1"
ARMS = g647.ARMS
GROUPS = (20, 22, 29)
DEFAULT_SEED = 652_101
AUX_WEIGHT = 0.25
BETAS = np.asarray([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0], dtype=np.float32)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[652-SAVE] {path.resolve()}", flush=True)


def component_maps(
    chars: list[str], frequency: np.ndarray, seed: int
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    vocab = len(chars)
    true = np.zeros((vocab, 3), dtype=np.int64)
    hangul: list[int] = []
    for token_id, character in enumerate(chars):
        if g647.is_hangul(character):
            offset = ord(character) - 0xAC00
            true[token_id] = (
                offset // 588 + 1,
                (offset % 588) // 28 + 1,
                offset % 28 + 1,
            )
            hangul.append(token_id)
    active = np.asarray(hangul, dtype=np.int64)
    ordered = active[np.lexsort((active, frequency[active]))]
    shuffled = true.copy()
    rng = np.random.default_rng(seed + 77)
    bins: list[int] = []
    for bucket in np.array_split(ordered, 8):
        target = bucket.copy()
        rng.shuffle(target)
        donor = np.roll(target, 1)
        shuffled[target] = true[donor]
        bins.append(int(len(bucket)))

    all_triples = np.stack(np.meshgrid(
        np.arange(1, GROUPS[0]), np.arange(1, GROUPS[1]),
        np.arange(1, GROUPS[2]), indexing="ij"
    ), axis=-1).reshape(-1, 3)
    rng.shuffle(all_triples)
    token = np.zeros_like(true)
    token[active] = all_triples[: len(active)]

    digest = lambda rows: hashlib.sha256(
        rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))].tobytes()
    ).hexdigest()
    moved = np.any(true[active] != shuffled[active], axis=1)
    token_unique = int(len(np.unique(token[active], axis=0)))
    audit = {
        "hangul_rows": int(len(active)),
        "frequency_bins": bins,
        "shuffle_moved_rate": float(moved.mean()),
        "true_tuple_multiset_sha256": digest(true[active]),
        "shuffle_tuple_multiset_sha256": digest(shuffled[active]),
        "token_unique_triples": token_unique,
        "maps_sha256": {
            "TRUE": g647.array_sha256(true),
            "TOKEN": g647.array_sha256(token),
            "SHUFFLE": g647.array_sha256(shuffled),
        },
    }
    if audit["true_tuple_multiset_sha256"] != audit["shuffle_tuple_multiset_sha256"]:
        raise RuntimeError("shuffle changed component tuple multiset")
    if audit["shuffle_moved_rate"] < 0.95 or token_unique != len(active):
        raise RuntimeError(f"invalid component controls: {audit}")
    return {
        "TRUE": torch.from_numpy(true),
        "TOKEN": torch.from_numpy(token),
        "SHUFFLE": torch.from_numpy(shuffled),
    }, audit


class ComponentHead(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(dim, groups) for groups in GROUPS])

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(head(hidden) for head in self.heads)


class ComponentHybridLM(nn.Module):
    def __init__(
        self, chars: list[str], input_table: torch.Tensor,
        seq_len: int, dim: int, layers: int, heads: int,
    ) -> None:
        super().__init__()
        self.input = g604.StructuralInput(chars, input_table, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.dense_head = nn.Linear(dim, len(chars), bias=False)
        self.component_head = ComponentHead(dim)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        length = ids.shape[1]
        positions = torch.arange(length, device=ids.device)
        value = self.input(ids) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        hidden = self.norm(value)
        return self.dense_head(hidden), self.component_head(hidden)


def build_models(
    chars: list[str], input_table: torch.Tensor,
    args: argparse.Namespace, device: torch.device, seed: int,
) -> dict[str, ComponentHybridLM]:
    models: dict[str, ComponentHybridLM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = ComponentHybridLM(
            chars, input_table, args.seq_len, args.dim, args.layers, args.heads
        )
    for name in ARMS[1:]:
        g647.copy_parameters(models["TRUE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def train_models(
    models: dict[str, ComponentHybridLM], maps: dict[str, torch.Tensor],
    train: np.ndarray, remap: np.ndarray, heldout_mask: torch.Tensor,
    schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    device_maps = {name: value.to(device) for name, value in maps.items()}
    mask = heldout_mask.to(device).view(1, 1, -1)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    dense_total = {name: 0.0 for name in models}
    role_total = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                dense, roles = model.train()(x)
                dense = dense.float().masked_fill(mask, -torch.inf)
                dense_loss = F.cross_entropy(dense.reshape(-1, dense.shape[-1]), targets.reshape(-1))
                target_roles = device_maps[name][targets]
                role_loss = sum(
                    F.cross_entropy(logit.reshape(-1, logit.shape[-1]), target_roles[..., index].reshape(-1))
                    for index, logit in enumerate(roles)
                )
                loss = dense_loss + AUX_WEIGHT * role_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            dense_total[name] += float(dense_loss.detach())
            role_total[name] += float(role_loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "dense_bpc": {name: dense_total[name] / divisor / math.log(2.0) for name in models},
                "role_bpc_sum": {name: role_total[name] / divisor / math.log(2.0) for name in models},
            }
            curve.append(row)
            print(
                f"[652-TRAIN {step}/{len(schedule)}] "
                + " ".join(f"{name}={row['dense_bpc'][name]:.3f}/{row['role_bpc_sum'][name]:.3f}" for name in ARMS),
                flush=True,
            )
            dense_total = {name: 0.0 for name in models}
            role_total = {name: 0.0 for name in models}
    return curve


@torch.no_grad()
def beta_loss_grid(
    model: ComponentHybridLM, component_map: torch.Tensor,
    val: np.ndarray, remap: np.ndarray, positions: np.ndarray,
    known_mask: torch.Tensor, candidate_mask: torch.Tensor,
    args: argparse.Namespace, device: torch.device,
) -> np.ndarray:
    result = np.empty((len(BETAS), len(positions)), dtype=np.float32)
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    known = known_mask.to(device)
    candidate = candidate_mask.to(device)
    mapping = component_map.to(device)
    candidate_ids = torch.nonzero(candidate, as_tuple=False).squeeze(1)
    candidate_roles = mapping[candidate_ids]
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model.eval()
    for left in range(0, len(positions), args.eval_batch_size):
        active = positions[left : left + args.eval_batch_size]
        x_np = remap[val[active[:, None] + offsets[None, :]]]
        target_np = val[active + 1]
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        targets = torch.from_numpy(target_np.astype(np.int64, copy=False)).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            dense, role_logits = model(x)
            dense = dense[:, -1].float()
            role_logprob = [F.log_softmax(value[:, -1].float(), dim=-1) for value in role_logits]
        structural = sum(
            role_logprob[index][:, candidate_roles[:, index]] for index in range(3)
        )
        joint = torch.full(
            (len(BETAS), len(active), dense.shape[-1]), -torch.inf,
            device=device, dtype=torch.float32,
        )
        joint[:, :, known] = dense[:, known].unsqueeze(0)
        beta = torch.as_tensor(BETAS, device=device).view(-1, 1, 1)
        joint[:, :, candidate] = structural.unsqueeze(0) + beta
        repeated = targets.unsqueeze(0).expand(len(BETAS), -1)
        losses = F.cross_entropy(
            joint.reshape(-1, joint.shape[-1]), repeated.reshape(-1), reduction="none"
        ).reshape(len(BETAS), len(active)) / math.log(2.0)
        result[:, left : left + len(active)] = losses.cpu().numpy()
    return result


def calibrate(grids: dict[str, np.ndarray]) -> tuple[dict[str, int], dict[str, Any]]:
    selected: dict[str, int] = {}
    audit: dict[str, Any] = {}
    for name, values in grids.items():
        means = values.mean(axis=1)
        index = int(np.argmin(means))
        selected[name] = index
        audit[name] = {
            "bpc_by_beta": {str(float(beta)): float(means[i]) for i, beta in enumerate(BETAS)},
            "selected_index": index,
            "selected_beta": float(BETAS[index]),
        }
    return selected, audit


def selected_metrics(
    grids: dict[str, np.ndarray], selected: dict[str, int],
    seed: int, active_vocab: int,
) -> dict[str, Any]:
    chosen = {name: values[selected[name]] for name, values in grids.items()}
    result: dict[str, Any] = {
        "tokens": int(len(chosen["TRUE"])),
        "active_vocab": active_vocab,
        "uniform_bpc": math.log2(active_vocab),
        "arms": {},
        "ownership": {},
    }
    for name in ARMS:
        result["arms"][name] = {
            "selected_beta": float(BETAS[selected[name]]),
            "bpc": float(chosen[name].mean()),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["ownership"][f"TRUE_vs_{control}"] = g647.bootstrap(
            chosen[control] - chosen["TRUE"], seed + index
        )
    return result


def gate_metrics(
    initial: dict[str, dict[str, np.ndarray]], initial_selected: dict[str, int],
    final: dict[str, dict[str, np.ndarray]], final_selected: dict[str, int],
    metrics: dict[str, Any], seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    learned: dict[str, Any] = {}
    final_combined = {
        name: np.concatenate((final["generic"][name], final["k_stroke"][name]), axis=1)[final_selected[name]]
        for name in ARMS
    }
    initial_combined = {
        name: np.concatenate((initial["generic"][name], initial["k_stroke"][name]), axis=1)[initial_selected[name]]
        for name in ARMS
    }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        key = f"TRUE_vs_{control}"
        values = (
            (final_combined[control] - final_combined["TRUE"])
            - (initial_combined[control] - initial_combined["TRUE"])
        )
        learned[key] = g647.bootstrap(values, seed + 20 + index)
    combined = metrics["combined"]
    gates = {
        "combined_true_bpc_below_uniform_minus_025": combined["arms"]["TRUE"]["bpc"] <= combined["uniform_bpc"] - 0.25,
    }
    for control in ("TOKEN", "SHUFFLE"):
        final_value = combined["ownership"][f"TRUE_vs_{control}"]
        learned_value = learned[f"TRUE_vs_{control}"]
        gates[f"combined_true_vs_{control.lower()}_ge_050_ci_positive"] = final_value["mean"] >= 0.50 and final_value["ci95"][0] > 0.0
        gates[f"learned_true_vs_{control.lower()}_ge_050_ci_positive"] = learned_value["mean"] >= 0.50 and learned_value["ci95"][0] > 0.0
        for group in ("generic", "k_stroke"):
            value = metrics[group]["ownership"][f"TRUE_vs_{control}"]
            gates[f"{group}_true_vs_{control.lower()}_ge_025_ci_positive"] = value["mean"] >= 0.25 and value["ci95"][0] > 0.0
    return learned, gates


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-652")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, split_audit = g604.select_holdouts(chars, split_train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    heldout_mask_np = np.zeros(vocab, dtype=bool)
    heldout_mask_np[holdout] = True
    known_mask_np = ~heldout_mask_np
    candidate_mask_np = heldout_mask_np.copy()
    split_frequency = np.bincount(split_train, minlength=vocab)
    generic_cal, generic_test, generic_split = g648.split_character_ids(generic_ids, split_frequency)
    k_cal, k_test, k_split = g648.split_character_ids(k_ids, split_frequency)
    ids = {
        "cal": np.concatenate((generic_cal, k_cal)),
        "generic": generic_test,
        "k_stroke": k_test,
    }
    positions = {
        name: g649.target_positions(
            val, values, args.seq_len,
            args.cal_samples if name == "cal" else args.test_samples,
            seed + 31 + index,
        )
        for index, (name, values) in enumerate(ids.items())
    }
    frequency = np.bincount(train, minlength=vocab)
    input_tables, input_audit = g647.make_code_tables(chars, frequency, seed + 1_000)
    maps, map_audit = component_maps(chars, frequency, seed)
    models = build_models(chars, input_tables["TRUE"], args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/identity failure: {counts}, {parameter_error}")
    probe_generator = torch.Generator(device=device).manual_seed(seed + 91)
    probe = torch.randint(0, vocab, (2, args.seq_len), generator=probe_generator, device=device)
    with torch.no_grad():
        probe_outputs = {name: model.eval()(probe) for name, model in models.items()}
    step0_output_error = 0.0
    step0_finite = True
    for name in ARMS[1:]:
        step0_output_error = max(
            step0_output_error,
            float((probe_outputs["TRUE"][0] - probe_outputs[name][0]).abs().max()),
            *(float((probe_outputs["TRUE"][1][role] - probe_outputs[name][1][role]).abs().max()) for role in range(3)),
        )
    for dense, roles in probe_outputs.values():
        step0_finite = step0_finite and bool(torch.isfinite(dense).all())
        step0_finite = step0_finite and all(bool(torch.isfinite(value).all()) for value in roles)
    if step0_output_error != 0.0 or not step0_finite:
        raise RuntimeError(f"step0 output identity failed: {step0_output_error}, finite={step0_finite}")
    heldout_mask = torch.from_numpy(heldout_mask_np)
    known_mask = torch.from_numpy(known_mask_np)
    candidate_mask = torch.from_numpy(candidate_mask_np)

    def collect() -> dict[str, dict[str, np.ndarray]]:
        return {
            group: {
                name: beta_loss_grid(
                    model, maps[name], val, remap, positions[group],
                    known_mask, candidate_mask, args, device,
                )
                for name, model in models.items()
            }
            for group in positions
        }

    initial = collect()
    initial_selected, initial_calibration = calibrate(initial["cal"])
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = train_models(models, maps, train, remap, heldout_mask, schedule, args, device)
    final = collect()
    final_selected, final_calibration = calibrate(final["cal"])
    active_vocab = int(known_mask_np.sum() + candidate_mask_np.sum())
    metrics = {
        group: selected_metrics(final[group], final_selected, seed + 100 * index, active_vocab)
        for index, group in enumerate(("generic", "k_stroke"))
    }
    combined_grids = {
        name: np.concatenate((final["generic"][name], final["k_stroke"][name]), axis=1)
        for name in ARMS
    }
    metrics["combined"] = selected_metrics(combined_grids, final_selected, seed + 300, active_vocab)
    learned, gates = gate_metrics(initial, initial_selected, final, final_selected, metrics, seed + 400)
    rng = np.random.default_rng(seed + 90)
    starts = np.sort(rng.choice(
        np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64),
        size=args.standard_windows, replace=False,
    ))
    standard = g650.standard_dense_bpc(
        models, val, remap, heldout_mask, starts, args, device
    )
    standard_gate = standard["TRUE"] <= min(standard["TOKEN"], standard["SHUFFLE"]) + 0.05
    gates["known_dense_within_005_of_best_control"] = standard_gate
    verdict = "CJT_OPEN_VOCAB_COMPOSER_PROMOTE" if all(gates.values()) else "CJT_OPEN_VOCAB_COMPOSER_FAIL"
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "cache": str(args.cache.resolve()),
            "train_chars_pool": int(len(train)),
            "split_train_chars_fixed": int(len(split_train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "auxiliary_component_loss_weight": AUX_WEIGHT,
            "betas": BETAS.tolist(),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "dependency_647": sha256(Path(g647.__file__)),
            "cache": sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {name: g647.array_sha256(value) for name, value in positions.items()},
        },
        "split_audit": split_audit,
        "character_split_audit": {"generic": generic_split, "k_stroke": k_split},
        "position_audit": {
            name: {"tokens": int(len(value)), "targets_used_for_beta_selection": name == "cal"}
            for name, value in positions.items()
        },
        "input_table_audit": input_audit,
        "component_map_audit": map_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "step0_output_max_error": step0_output_error,
            "step0_finite": step0_finite,
            "heldout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
        },
        "initial_calibration": initial_calibration,
        "training_curve": curve,
        "final_calibration": final_calibration,
        "known_dense_bpc": standard,
        "test": metrics,
        "learned_ownership": learned,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "C/J/T-composed heldout output rows with disjoint-character beta calibration; no full-LM superiority claim.",
    }
    save_once(args.output, report)
    print(
        f"[652-FINAL] {verdict} TRUE={metrics['combined']['arms']['TRUE']['bpc']:.4f} "
        f"vsTOKEN={metrics['combined']['ownership']['TRUE_vs_TOKEN']['mean']:+.4f} "
        f"vsSHUFFLE={metrics['combined']['ownership']['TRUE_vs_SHUFFLE']['mean']:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_652_CJT_OPEN_VOCAB_COMPOSER_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--cal-samples", type=int, default=2_048)
    parser.add_argument("--test-samples", type=int, default=2_048)
    parser.add_argument("--standard-windows", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
