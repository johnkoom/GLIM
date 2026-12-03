#!/usr/bin/env python3
"""GLIM85: RWKV-7 first-layer value-residual direct probe."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_85_RWKV7_FIRST_LAYER_VALUE_RESIDUAL_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name(
    "GLIM_85_RWKV7_FIRST_LAYER_VALUE_RESIDUAL_DIRECT_CARD.md"
)
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")
EXPECTED_CARD_SHA256 = (
    "73556e4141330ccae27f953fa6f23a159d8bc9e6ba2d16bbce81fc4db68f73b7"
)
EXPECTED_G81_SHA256 = "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"

TRUE = "RWKV7_VALUE_TRUE"
SHUFFLE = "RWKV7_VALUE_SHUFFLE"
LEGACY = "RWKV_LEGACY"
ARMS = (TRUE, SHUFFLE, LEGACY)
SEED = 85_001
PREFLIGHT_SEED = 85_999
RANK = 8


class ContractError(RuntimeError):
    pass


class ValueResidualTimeMixing(g81.base.RWKVTimeMixing):
    def __init__(self, layer_id: int, shuffle_owner: bool) -> None:
        super().__init__(g81.base.HIDDEN)
        self.layer_id = layer_id
        self.shuffle_owner = shuffle_owner
        if layer_id == 1:
            dim = g81.base.HIDDEN
            linear = torch.arange(dim, dtype=torch.float32) / (dim - 1) - 0.5
            self.v0 = nn.Parameter(0.73 - linear * 0.4)
            self.v1 = nn.Parameter(torch.zeros(dim, RANK))
            self.v2 = nn.Parameter(torch.empty(RANK, dim))
            nn.init.orthogonal_(self.v2, gain=0.1)

    def forward(
        self, x: torch.Tensor, v_first: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        xr = mix_r * x + (1 - mix_r) * previous
        xk = mix_k * x + (1 - mix_k) * previous
        xv = mix_v * x + (1 - mix_v) * previous
        receptance = torch.sigmoid(self.w_r(xr))
        key = self.w_k(xk)
        value = self.w_v(xv)
        if self.layer_id == 0:
            v_first = value
        else:
            if v_first is None:
                raise ContractError("layer 2 received no first-layer value")
            owner = v_first
            if self.shuffle_owner and batch > 1:
                owner = torch.roll(owner, shifts=1, dims=0)
            gate = torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
            value = value + (owner - value) * gate
        decay = torch.exp(torch.clamp(self.decay_parameter, max=-0.001))
        weight = torch.exp(
            torch.clamp(self.decay_parameter.view(1, 1, dim) + key, max=30.0)
        )
        weighted_value = weight * value
        numerator = torch.zeros(batch, dim, device=x.device, dtype=x.dtype)
        denominator = torch.zeros_like(numerator)
        output = torch.empty_like(x)
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            numerator_before, numerator = self._parallel_decay_scan(
                numerator, weighted_value[:, start:end], decay
            )
            denominator_before, denominator = self._parallel_decay_scan(
                denominator, weight[:, start:end], decay
            )
            output[:, start:end] = (numerator_before + weighted_value[:, start:end]) / (
                denominator_before + weight[:, start:end] + 1e-8
            )
        return self.w_o(receptance * output), v_first


class ValueResidualBlock(nn.Module):
    def __init__(self, layer_id: int, shuffle_owner: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(g81.base.HIDDEN)
        self.norm2 = nn.LayerNorm(g81.base.HIDDEN)
        self.time_mix = ValueResidualTimeMixing(layer_id, shuffle_owner)
        self.channel_mix = nn.Sequential(
            nn.Linear(g81.base.HIDDEN, g81.base.HIDDEN * 4),
            nn.GELU(),
            nn.Linear(g81.base.HIDDEN * 4, g81.base.HIDDEN),
        )

    def forward(
        self, x: torch.Tensor, v_first: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        update, v_first = self.time_mix(self.norm1(x), v_first)
        x = x + update
        x = x + self.channel_mix(self.norm2(x))
        return x, v_first


class ValueResidualBackbone(nn.Module):
    def __init__(self, shuffle_owner: bool) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [ValueResidualBlock(i, shuffle_owner) for i in range(g81.base.LAYERS)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_first = None
        for block in self.blocks:
            x, v_first = block(x, v_first)
        return x


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def build_models(table: torch.Tensor, seed: int) -> dict[str, nn.Module]:
    g81.base.seed_everything(seed)
    legacy = g81.base.TinyGLIMLM(table, "rwkv", Path(".")).float()
    true_model = copy.deepcopy(legacy)
    candidate_backbone = ValueResidualBackbone(False)
    missing, unexpected = candidate_backbone.load_state_dict(
        legacy.backbone.state_dict(), strict=False
    )
    expected_missing = {
        "blocks.1.time_mix.v0",
        "blocks.1.time_mix.v1",
        "blocks.1.time_mix.v2",
    }
    if set(missing) != expected_missing or unexpected:
        raise ContractError(f"authority copy mismatch: {missing=} {unexpected=}")
    true_model.backbone = candidate_backbone
    shuffle_model = copy.deepcopy(true_model)
    for block in shuffle_model.backbone.blocks:
        block.time_mix.shuffle_owner = True
    return {TRUE: true_model, SHUFFLE: shuffle_model, LEGACY: legacy}


def state_hash(model: nn.Module, exclude_residual: bool) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if exclude_residual and name.rsplit(".", 1)[-1] in {"v0", "v1", "v2"}:
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {arm: g81.base.count_parameters(model) for arm, model in models.items()}
    common = {arm: state_hash(model, True) for arm, model in models.items()}
    full = {arm: state_hash(model, False) for arm, model in models.items()}
    ratio = counts[TRUE][0] / counts[LEGACY][0]
    passed = (
        counts[TRUE] == (479_585, 225_312)
        and counts[SHUFFLE] == counts[TRUE]
        and counts[LEGACY] == (477_953, 223_680)
        and full[TRUE] == full[SHUFFLE]
        and len(set(common.values())) == 1
        and abs(ratio - 1.0) <= 0.05
    )
    return {
        "counts": {
            arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()
        },
        "common_state_sha256": common,
        "full_state_sha256": full,
        "candidate_over_legacy_ratio": ratio,
        "pass": passed,
    }


@torch.no_grad()
def activation(
    models: dict[str, nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> dict:
    x, _, _ = g81.make_windows(
        contract["eval_ids"], starts, 128, contract["heldout"], device, False
    )
    left = models[TRUE].eval()(x)
    right = models[SHUFFLE].eval()(x)
    difference = (left - right).abs().amax(-1)
    rate = float((difference > 1e-5).float().mean().cpu())
    return {
        "changed_token_rate": rate,
        "max_abs_logit_difference": float(difference.max().cpu()),
        "pass": rate >= 0.20,
    }


def train(
    model: nn.Module,
    contract: dict,
    starts: list[int],
    device: torch.device,
    started: float,
    limit: float,
) -> dict:
    optimizer = g81.optimizer(model)
    trace = []
    residual_gradients = []
    model.train()
    for step in range(2):
        g81.check_deadline(started, limit, f"train/{step}")
        batch = starts[step * 8 : (step + 1) * 8]
        x, y, _ = g81.make_windows(
            contract["train_ids"], batch, 128, contract["heldout"], device, True
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        if isinstance(model.backbone, ValueResidualBackbone):
            module = model.backbone.blocks[1].time_mix
            residual_gradients.append(
                {
                    key: float(getattr(module, key).grad.norm().detach().cpu())
                    for key in ("v0", "v1", "v2")
                }
            )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameters")
        trace.append(float(loss.detach().cpu()) / np.log(2.0))
    return {
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "residual_gradient_norms_by_step": residual_gradients,
        "finite": True,
    }


@torch.no_grad()
def score(
    models: dict[str, nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> dict:
    x, y, rare = g81.make_windows(
        contract["eval_ids"], starts, 128, contract["heldout"], device, False
    )
    valid = y.ne(-100)
    rare &= valid
    losses = {
        arm: g81.per_token_losses(model.eval()(x), y) for arm, model in models.items()
    }

    def block(mask: torch.Tensor) -> dict:
        rows = {arm: g81.masked_bpc(losses[arm], mask)[0] for arm in ARMS}
        rows["tokens"] = int(mask.sum().cpu())
        rows["gain_vs_shuffle"] = rows[SHUFFLE] - rows[TRUE]
        rows["gain_vs_legacy"] = rows[LEGACY] - rows[TRUE]
        rows["paired_vs_shuffle"] = g81.signed_gap(losses[TRUE], losses[SHUFFLE], mask)
        rows["paired_vs_legacy"] = g81.signed_gap(losses[TRUE], losses[LEGACY], mask)
        return rows

    return {"full": block(valid), "unlearned_context": block(rare)}


@torch.no_grad()
def outputs(
    models: dict[str, nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    metrics = {}
    private = {}
    for arm in (TRUE, LEGACY):
        rows = []
        raw = []
        for start in starts[:2]:
            prompt = contract["eval_ids"][start : start + 160].tolist()
            generated = g81.generate_ids(models[arm], prompt, 128, device)
            rows.append(g81.sequence_metrics(generated))
            raw.append(generated)
        metrics[arm] = {
            key: float(np.mean([row[key] for row in rows])) for key in rows[0]
        }
        private[arm] = raw
    metrics["gains"] = {
        "valid": metrics[TRUE]["valid_character_rate"]
        - metrics[LEGACY]["valid_character_rate"],
        "repetition": metrics[LEGACY]["trigram_repetition_rate"]
        - metrics[TRUE]["trigram_repetition_rate"],
        "unique": metrics[TRUE]["unique_character_rate"]
        - metrics[LEGACY]["unique_character_rate"],
    }
    return metrics, private


def direct_gradient_pass(training: dict) -> bool:
    for arm in (TRUE, SHUFFLE):
        rows = training[arm]["residual_gradient_norms_by_step"]
        if len(rows) != 2:
            return False
        if rows[0]["v0"] <= 1e-8 or rows[0]["v1"] <= 1e-8:
            return False
        if any(rows[1][key] <= 1e-8 for key in ("v0", "v1", "v2")):
            return False
    return True


def judge(metrics: dict) -> dict:
    full = metrics["score"]["full"]
    rare = metrics["score"]["unlearned_context"]
    gains = metrics["output"]["gains"]
    checks = {
        "parameter_contract": metrics["parameter_contract"]["pass"],
        "ownership_activation": metrics["activation"]["pass"],
        "staged_residual_gradients_live": direct_gradient_pass(metrics["training"]),
        "all_arms_learn": all(
            metrics["training"][arm]["loss_drop"] >= 0.05 for arm in ARMS
        ),
        "full_beats_shuffle_0.02": full["gain_vs_shuffle"] >= 0.02,
        "full_beats_legacy_0.02": full["gain_vs_legacy"] >= 0.02,
        "full_direction_vs_shuffle_0.05": full["paired_vs_shuffle"]["signed_gap"]
        >= 0.05,
        "full_direction_vs_legacy_0.05": full["paired_vs_legacy"]["signed_gap"] >= 0.05,
        "full_non_ties_128": min(
            full["paired_vs_shuffle"]["non_ties"], full["paired_vs_legacy"]["non_ties"]
        )
        >= 128,
        "unlearned_sites_24": rare["tokens"] >= 24,
        "unlearned_beats_shuffle_0.02": rare["gain_vs_shuffle"] >= 0.02,
        "unlearned_beats_legacy_0.02": rare["gain_vs_legacy"] >= 0.02,
        "unlearned_direction_vs_shuffle": rare["paired_vs_shuffle"]["signed_gap"] > 0,
        "unlearned_direction_vs_legacy": rare["paired_vs_legacy"]["signed_gap"] > 0,
        "output_valid_non_regression": gains["valid"] >= 0,
        "output_repetition_non_regression": gains["repetition"] >= 0,
        "output_unique_non_regression": gains["unique"] >= 0,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": "PASS_AUTHORIZE_GLIM86_RWKV7_VALUE_RESIDUAL_60STEP_CONFIRMATION"
        if passed
        else "STOP_RWKV7_FIRST_LAYER_VALUE_RESIDUAL_NO_NUMERIC_REPAIR",
    }


def synthetic() -> dict:
    paired = {"signed_gap": 0.1, "non_ties": 128}
    block = {
        "gain_vs_shuffle": 0.03,
        "gain_vs_legacy": 0.03,
        "tokens": 26,
        "paired_vs_shuffle": paired,
        "paired_vs_legacy": paired,
    }
    grads = [{"v0": 1.0, "v1": 1.0, "v2": 0.0}, {"v0": 1.0, "v1": 1.0, "v2": 1.0}]
    return {
        "parameter_contract": {"pass": True},
        "activation": {"pass": True},
        "training": {
            arm: {"loss_drop": 0.1, "residual_gradient_norms_by_step": grads}
            for arm in ARMS
        },
        "score": {"full": block, "unlearned_context": block},
        "output": {"gains": {"valid": 0.0, "repetition": 0.0, "unique": 0.0}},
    }


def self_test() -> dict:
    generator = torch.Generator().manual_seed(85)
    table = torch.randint(0, 2, (2561, 58), generator=generator).float() * 2 - 1
    table[0].zero_()
    contract = parameter_contract(build_models(table, SEED))
    passing = judge(synthetic())
    fixture = synthetic()
    fixture["score"]["full"]["gain_vs_shuffle"] = -1
    checks = {
        "card_sha": g81.sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
        "parameter_contract": contract["pass"],
        "judge_pass": passing["pass"],
        "judge_reject": not judge(fixture)["pass"],
    }
    return {"checks": checks, "pass": all(checks.values())}


def source_hashes(data: Path, checkpoint: Path) -> dict:
    expected = {
        str(CARD_PATH): EXPECTED_CARD_SHA256,
        str(G81_PATH): EXPECTED_G81_SHA256,
        str(BASE_PATH): g81.EXPECTED_BASE_SHA256,
        str(data.resolve()): g81.EXPECTED_DATA_SHA256,
        str(checkpoint.resolve()): g81.EXPECTED_CHECKPOINT_SHA256,
    }
    actual = {path: g81.sha256_file(Path(path)) for path in expected}
    if actual != expected:
        raise ContractError("frozen source mismatch")
    actual[str(SCRIPT_PATH)] = g81.sha256_file(SCRIPT_PATH)
    return actual


def execute(
    mode: str, data: Path, checkpoint: Path, preflight: Path, output: Path
) -> dict:
    started = time.perf_counter()
    device = torch.device("cuda:0")
    sources = source_hashes(data, checkpoint)
    contract = g81.load_contract(data, checkpoint)
    if mode == "run":
        pre = json.loads(preflight.read_text(encoding="utf-8"))
        if (
            pre.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN"
            or pre.get("source_hashes") != sources
        ):
            raise ContractError("preflight mismatch")
        seed = SEED
        sample = g81.sample_contract(contract)
        starts = sample["train_short_starts"]
        eval_starts = sample["eval_short_starts"]
    else:
        seed = PREFLIGHT_SEED
        long_train, long_eval = g81.sacrificial_contract(contract)
        # GLIM81 희생 자료는 한 걸음용 8창이다. 같은 실제형 8창을 두 번
        # 재생해 공식의 2걸음 staged-gradient 경로만 끝까지 검사한다.
        starts = g81.short_from_long(long_train) * 2
        eval_starts = g81.short_from_long(long_eval)
        sample = "SACRIFICIAL_REDACTED"
    models = {
        arm: model.to(device)
        for arm, model in build_models(contract["table"], seed).items()
    }
    parameters = parameter_contract(models)
    activation_row = activation(models, contract, eval_starts, device)
    training = {
        arm: train(
            model,
            contract,
            starts,
            device,
            started,
            180 if mode == "preflight" else 300,
        )
        for arm, model in models.items()
    }
    direct_pass = (
        parameters["pass"]
        and activation_row["pass"]
        and direct_gradient_pass(training)
        and all(training[arm]["loss_drop"] >= 0.05 for arm in ARMS)
    )
    if not direct_pass:
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "blocked" if mode == "preflight" else "stop",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT"
            if mode == "preflight"
            else "STOP_RWKV7_FIRST_LAYER_VALUE_RESIDUAL_NO_NUMERIC_REPAIR",
            "score_opened": False,
            "source_hashes": sources,
            "parameter_contract": parameters,
            "activation": activation_row,
            "training": training,
        }
        atomic_write(output, receipt)
        return receipt
    score_row = score(models, contract, eval_starts, device)
    output_row, private = outputs(models, contract, eval_starts, device)
    if mode == "preflight":
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "pass",
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN",
            "score_opened": False,
            "source_hashes": sources,
            "environment": g81.runtime_environment(device),
            "parameter_contract": parameters,
            "activation": activation_row,
            "direct_contract": "PASS_REDACTED",
            "sacrificial_performance": "REDACTED_UNOPENED",
        }
    else:
        metrics = {
            "parameter_contract": parameters,
            "activation": activation_row,
            "training": training,
            "score": score_row,
            "output": output_row,
        }
        judgment = judge(metrics)
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "pass" if judgment["pass"] else "stop",
            "verdict": judgment["verdict"],
            "authorize_glim86": judgment["pass"],
            "score_opened": True,
            "source_hashes": sources,
            "sample_contract": sample,
            "metrics": metrics,
            "judgment": judgment,
            "expanded_output": (
                {
                    arm: [
                        g81.base.decode_ids(row, contract["vocab_chars"])
                        for row in rows
                    ]
                    for arm, rows in private.items()
                }
                if judgment["pass"]
                else "REDACTED_NOT_AUTHORIZED"
            ),
            "cost": {
                "model_exposed_raw_union": 4105,
                "optimizer_steps_per_arm": 2,
                "elapsed_seconds": time.perf_counter() - started,
                "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                "external_pretrained_calls": 0,
                "candidate_or_fallback_calls": 0,
            },
        }
    atomic_write(output, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("self-test", "preflight", "run"), default="self-test"
    )
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument(
        "--preflight-receipt", type=Path, default=Path("GLIM85_LOCAL_PREFLIGHT.json")
    )
    parser.add_argument("--output", type=Path, default=Path("GLIM85_OUTPUT.json"))
    args = parser.parse_args()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["pass"] else 1)
    started = time.perf_counter()
    try:
        g81.configure_float32()
        if (
            not torch.cuda.is_available()
            or torch.__version__.split("+")[0] != g81.EXPECTED_TORCH
        ):
            raise ContractError("CUDA/torch mismatch")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        result = execute(
            args.mode, args.data, args.checkpoint, args.preflight_receipt, args.output
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["status"] in ("pass", "stop") else 2)
    except SystemExit:
        raise
    except Exception as error:
        receipt = {
            "experiment": EXPERIMENT,
            "mode": args.mode,
            "status": "invalid",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT"
            if args.mode == "preflight"
            else "INVALID_NO_VERDICT",
            "score_opened": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_write(args.output, receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
