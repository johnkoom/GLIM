#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-654: original-loss independent GLIM58/CJT row experts."""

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
import GLIM3_652_CJT_OPEN_VOCAB_COMPOSER_LOCAL as g652
import GLIM3_653_ROW_ROUTED_DUAL_COMPOSER_LOCAL as g653


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_654_ORIGINAL_LOSS_INDEPENDENT_ROW_EXPERTS_V1"
ARMS = g647.ARMS
DEFAULT_SEED = 654_101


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
    print(f"[654-SAVE] {path.resolve()}", flush=True)


class IndependentRowExperts(nn.Module):
    def __init__(
        self, chars: list[str], input_table: torch.Tensor, output_table: torch.Tensor,
        seq_len: int, dim: int, layers: int, heads: int, init_seed: int,
    ) -> None:
        super().__init__()
        # Reset before each expert so each reproduces its original standalone init.
        g604.seed_all(init_seed)
        self.address = g649.AddressLM(
            chars, input_table, output_table, seq_len, dim, layers, heads
        )
        g604.seed_all(init_seed)
        self.component = g652.ComponentHybridLM(
            chars, input_table, seq_len, dim, layers, heads
        )


def build_models(
    chars: list[str], input_table: torch.Tensor,
    output_tables: dict[str, torch.Tensor], args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, IndependentRowExperts]:
    models = {
        name: IndependentRowExperts(
            chars, input_table, output_tables[name], args.seq_len,
            args.dim, args.layers, args.heads, seed + 17,
        )
        for name in ARMS
    }
    for name in ARMS[1:]:
        g647.copy_parameters(models["TRUE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def train_models(
    models: dict[str, IndependentRowExperts], maps: dict[str, torch.Tensor],
    train: np.ndarray, remap: np.ndarray, heldout_mask: torch.Tensor,
    schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    address_optimizers = {
        name: torch.optim.AdamW(model.address.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    component_optimizers = {
        name: torch.optim.AdamW(model.component.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    device_maps = {name: value.to(device) for name, value in maps.items()}
    mask = heldout_mask.to(device).view(1, 1, -1)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    totals = {
        branch: {name: 0.0 for name in models}
        for branch in ("address", "dense", "component")
    }
    curve: list[dict[str, Any]] = []
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            address_optimizer = address_optimizers[name]
            address_optimizer.zero_grad(set_to_none=True)
            model.address.train()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                address_logits = model.address(x).float().masked_fill(mask, -torch.inf)
                address_loss = F.cross_entropy(
                    address_logits.reshape(-1, address_logits.shape[-1]), targets.reshape(-1)
                )
            address_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.address.parameters(), 1.0)
            address_optimizer.step()
            with torch.no_grad():
                model.address.head.log_scale.clamp_(-3.0, math.log(10.0))

            component_optimizer = component_optimizers[name]
            component_optimizer.zero_grad(set_to_none=True)
            model.component.train()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                dense, roles = model.component(x)
                dense = dense.float().masked_fill(mask, -torch.inf)
                dense_loss = F.cross_entropy(
                    dense.reshape(-1, dense.shape[-1]), targets.reshape(-1)
                )
                target_roles = device_maps[name][targets]
                component_loss = sum(
                    F.cross_entropy(
                        logit.reshape(-1, logit.shape[-1]),
                        target_roles[..., index].reshape(-1),
                    )
                    for index, logit in enumerate(roles)
                )
                combined_component_loss = dense_loss + g652.AUX_WEIGHT * component_loss
            combined_component_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.component.parameters(), 1.0)
            component_optimizer.step()

            totals["address"][name] += float(address_loss.detach())
            totals["dense"][name] += float(dense_loss.detach())
            totals["component"][name] += float(component_loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "bpc": {
                    branch: {
                        name: totals[branch][name] / divisor / math.log(2.0)
                        for name in models
                    }
                    for branch in totals
                },
            }
            curve.append(row)
            print(
                f"[654-TRAIN {step}/{len(schedule)}] "
                + " ".join(
                    f"{name}={row['bpc']['address'][name]:.2f}/"
                    f"{row['bpc']['dense'][name]:.2f}/"
                    f"{row['bpc']['component'][name]:.2f}"
                    for name in ARMS
                ),
                flush=True,
            )
            totals = {
                branch: {name: 0.0 for name in models}
                for branch in ("address", "dense", "component")
            }
    return curve


@torch.no_grad()
def pair_loss_grid(
    model: IndependentRowExperts, component_map: torch.Tensor,
    val: np.ndarray, remap: np.ndarray, positions: np.ndarray,
    known_mask: torch.Tensor, k_mask: torch.Tensor, generic_mask: torch.Tensor,
    args: argparse.Namespace, device: torch.device,
) -> np.ndarray:
    result = np.empty((len(g653.PAIRS), len(positions)), dtype=np.float32)
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    known = known_mask.to(device)
    k_rows = k_mask.to(device)
    generic_rows = generic_mask.to(device)
    mapping = component_map.to(device)
    generic_ids = torch.nonzero(generic_rows, as_tuple=False).squeeze(1)
    generic_roles = mapping[generic_ids]
    address_betas = torch.as_tensor(
        [pair[0] for pair in g653.PAIRS], device=device
    ).view(-1, 1, 1)
    component_betas = torch.as_tensor(
        [pair[1] for pair in g653.PAIRS], device=device
    ).view(-1, 1, 1)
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
            address = model.address(x)[:, -1].float()
            dense, roles = model.component(x)
            dense = dense[:, -1].float()
            role_logprob = [
                F.log_softmax(value[:, -1].float(), dim=-1) for value in roles
            ]
        component = sum(
            role_logprob[index][:, generic_roles[:, index]] for index in range(3)
        )
        joint = torch.full(
            (len(g653.PAIRS), len(active), dense.shape[-1]), -torch.inf,
            device=device, dtype=torch.float32,
        )
        joint[:, :, known] = dense[:, known].unsqueeze(0)
        joint[:, :, k_rows] = address[:, k_rows].unsqueeze(0) + address_betas
        joint[:, :, generic_rows] = component.unsqueeze(0) + component_betas
        repeated = targets.unsqueeze(0).expand(len(g653.PAIRS), -1)
        losses = F.cross_entropy(
            joint.reshape(-1, joint.shape[-1]), repeated.reshape(-1), reduction="none"
        ).reshape(len(g653.PAIRS), len(active)) / math.log(2.0)
        result[:, left : left + len(active)] = losses.cpu().numpy()
    return result


@torch.no_grad()
def standard_dense_bpc(
    models: dict[str, IndependentRowExperts], val: np.ndarray, remap: np.ndarray,
    heldout_mask: torch.Tensor, starts: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> dict[str, float]:
    totals = {name: 0.0 for name in models}
    tokens = 0
    mask = heldout_mask.to(device).view(1, 1, -1)
    for left in range(0, len(starts), args.eval_batch_size):
        x, targets = g604.make_batch(
            val, remap, starts[left : left + args.eval_batch_size], args.seq_len, device
        )
        for name, model in models.items():
            dense, _ = model.component.eval()(x)
            dense = dense.float().masked_fill(mask, -torch.inf)
            totals[name] += float(F.cross_entropy(
                dense.reshape(-1, dense.shape[-1]), targets.reshape(-1), reduction="sum"
            ))
        tokens += int(targets.numel())
    return {name: value / tokens / math.log(2.0) for name, value in totals.items()}


def grids_are_finite(grids: dict[str, dict[str, np.ndarray]]) -> bool:
    return all(
        bool(np.isfinite(values).all())
        for group in grids.values() for values in group.values()
    )


def parameters_are_finite(models: dict[str, nn.Module]) -> bool:
    return all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-654")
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
    k_mask_np = np.zeros(vocab, dtype=bool)
    k_mask_np[[i for i in holdout if g604.initial_index(chars[int(i)]) == 15]] = True
    generic_mask_np = heldout_mask_np & ~k_mask_np
    split_frequency = np.bincount(split_train, minlength=vocab)
    generic_cal, generic_test, generic_split = g648.split_character_ids(
        generic_ids, split_frequency
    )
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
    output_tables, output_audit = g649.output_codebooks(chars, frequency, seed)
    maps, map_audit = g652.component_maps(chars, frequency, seed)
    models = build_models(chars, input_tables["TRUE"], output_tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/identity failure: {counts}, {parameter_error}")
    expert_counts = {
        name: {
            "address": sum(parameter.numel() for parameter in model.address.parameters()),
            "component": sum(parameter.numel() for parameter in model.component.parameters()),
        }
        for name, model in models.items()
    }
    heldout_mask = torch.from_numpy(heldout_mask_np)
    known_mask = torch.from_numpy(known_mask_np)
    k_mask = torch.from_numpy(k_mask_np)
    generic_mask = torch.from_numpy(generic_mask_np)

    def collect() -> dict[str, dict[str, np.ndarray]]:
        return {
            group: {
                name: pair_loss_grid(
                    model, maps[name], val, remap, positions[group],
                    known_mask, k_mask, generic_mask, args, device,
                )
                for name, model in models.items()
            }
            for group in positions
        }

    initial = collect()
    if not grids_are_finite(initial):
        raise RuntimeError("non-finite initial loss grid")
    initial_selected, initial_calibration = g653.calibrate(initial["cal"])
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = train_models(models, maps, train, remap, heldout_mask, schedule, args, device)
    final = collect()
    finite_audit = {
        "initial_loss_grids": grids_are_finite(initial),
        "final_loss_grids": grids_are_finite(final),
        "trainable_parameters": parameters_are_finite(models),
    }
    if not all(finite_audit.values()):
        raise RuntimeError(f"finite audit failure: {finite_audit}")
    final_selected, final_calibration = g653.calibrate(final["cal"])
    metrics = {
        group: g653.metrics_for(final[group], final_selected, seed + 100 * index, vocab)
        for index, group in enumerate(("generic", "k_stroke"))
    }
    combined_grids = {
        name: np.concatenate((final["generic"][name], final["k_stroke"][name]), axis=1)
        for name in ARMS
    }
    metrics["combined"] = g653.metrics_for(
        combined_grids, final_selected, seed + 300, vocab
    )
    initial_combined = {
        name: np.concatenate(
            (initial["generic"][name], initial["k_stroke"][name]), axis=1
        )[initial_selected[name]]
        for name in ARMS
    }
    final_combined = {
        name: combined_grids[name][final_selected[name]] for name in ARMS
    }
    learned: dict[str, Any] = {}
    gates = {
        "combined_true_bpc_below_uniform_minus_025": (
            metrics["combined"]["arms"]["TRUE"]["bpc"]
            <= metrics["combined"]["uniform_bpc"] - 0.25
        ),
    }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        key = f"TRUE_vs_{control}"
        learned[key] = g647.bootstrap(
            (final_combined[control] - final_combined["TRUE"])
            - (initial_combined[control] - initial_combined["TRUE"]),
            seed + 400 + index,
        )
        combined_value = metrics["combined"]["ownership"][key]
        gates[f"combined_{key}_ge_050_ci_positive"] = (
            combined_value["mean"] >= 0.50 and combined_value["ci95"][0] > 0.0
        )
        gates[f"learned_{key}_ge_050_ci_positive"] = (
            learned[key]["mean"] >= 0.50 and learned[key]["ci95"][0] > 0.0
        )
        for group in ("generic", "k_stroke"):
            value = metrics[group]["ownership"][key]
            gates[f"{group}_{key}_ge_050_ci_positive"] = (
                value["mean"] >= 0.50 and value["ci95"][0] > 0.0
            )
    rng = np.random.default_rng(seed + 90)
    starts = np.sort(rng.choice(
        np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64),
        size=args.standard_windows, replace=False,
    ))
    standard = standard_dense_bpc(
        models, val, remap, heldout_mask, starts, args, device
    )
    gates["known_dense_within_005_of_best_control"] = standard["TRUE"] <= min(
        standard["TOKEN"], standard["SHUFFLE"]
    ) + 0.05
    gates["finite_audit"] = all(finite_audit.values())
    gates["heldout_raw_ids_after_remap_zero"] = int(
        np.count_nonzero(np.isin(remap[train], holdout))
    ) == 0
    verdict = (
        "ORIGINAL_LOSS_INDEPENDENT_ROW_EXPERTS_PROMOTE"
        if all(gates.values()) else "ORIGINAL_LOSS_INDEPENDENT_ROW_EXPERTS_FAIL"
    )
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
            "observed_train_tokens_per_expert": int(args.steps * args.batch_size * args.seq_len),
            "total_expert_update_tokens": int(2 * args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "address_loss_weight": 1.0,
            "component_aux_weight": g652.AUX_WEIGHT,
            "address_betas": g653.ADDRESS_BETAS.tolist(),
            "component_betas": g653.COMPONENT_BETAS.tolist(),
            "routing": "candidate cho=K uses independent 649; other heldout rows use independent 652",
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "dependency_647": sha256(Path(g647.__file__)),
            "dependency_649": sha256(Path(g649.__file__)),
            "dependency_652": sha256(Path(g652.__file__)),
            "dependency_653": sha256(Path(g653.__file__)),
            "cache": sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {
                name: g647.array_sha256(value) for name, value in positions.items()
            },
        },
        "split_audit": split_audit,
        "character_split_audit": {"generic": generic_split, "k_stroke": k_split},
        "position_audit": {
            name: {
                "tokens": int(len(value)),
                "targets_used_for_pair_selection": name == "cal",
            }
            for name, value in positions.items()
        },
        "input_table_audit": input_audit,
        "output_table_audit": output_audit,
        "component_map_audit": map_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "expert_parameter_counts": expert_counts,
            "parameter_identity_max_error": parameter_error,
            "heldout_raw_ids_after_remap": int(
                np.count_nonzero(np.isin(remap[train], holdout))
            ),
            "k_candidate_rows": int(k_mask_np.sum()),
            "generic_candidate_rows": int(generic_mask_np.sum()),
            "independent_parameter_storage": all(
                not set(map(id, model.address.parameters()))
                & set(map(id, model.component.parameters()))
                for model in models.values()
            ),
        },
        "finite_audit": finite_audit,
        "initial_calibration": initial_calibration,
        "training_curve": curve,
        "final_calibration": final_calibration,
        "known_dense_bpc": standard,
        "test": metrics,
        "learned_ownership": learned,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Independent original-loss row experts for artificial heldout Hangul outputs; "
            "no generic full-LM claim."
        ),
    }
    save_once(args.output, report)
    print(
        f"[654-FINAL] {verdict} TRUE={metrics['combined']['arms']['TRUE']['bpc']:.4f} "
        f"vsTOKEN={metrics['combined']['ownership']['TRUE_vs_TOKEN']['mean']:+.4f} "
        f"vsSHUFFLE={metrics['combined']['ownership']['TRUE_vs_SHUFFLE']['mean']:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM3_654_ORIGINAL_LOSS_INDEPENDENT_ROW_EXPERTS_LOCAL.json",
    )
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
    run(parser.parse_args())


if __name__ == "__main__":
    main()
