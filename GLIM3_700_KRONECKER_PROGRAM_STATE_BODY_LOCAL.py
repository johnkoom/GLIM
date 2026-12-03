#!/usr/bin/env python3
"""GLIM3-700: causal Kronecker Program State language-model screen."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_COLAB as glim
import GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL as g628
import GLIM3_683_GTQIM_LOCAL as g683
import GLIM3_687_GLIM_TENSOR_PROGRAM_RECURRENCE_LOCAL as common
import GLIM3_700_KPS_FUSED_CUDA as fused_cuda


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_700_KPS_FUSED_CUDA_SCREEN_SEED700101.json"
EXPERIMENT = "GLIM3_700_KRONECKER_PROGRAM_STATE_BODY_V5_FUSED_CUDA"
ALL_ARMS = ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")
SEED = 700_101
ROLE_SIZES = (19, 21, 28)
MAX_PROGRAM = 18


def canonical_frames(chars: list[str]) -> torch.Tensor:
    value = np.asarray([glim.bits58(character) for character in chars], dtype=np.float32)
    if value.shape != (len(chars), 58):
        raise RuntimeError(f"canonical GLIM58 table shape failure: {value.shape}")
    if not np.isin(value, (0.0, 1.0)).all():
        raise RuntimeError("canonical GLIM58 table is not binary")
    if len(np.unique(value, axis=0)) != len(chars):
        raise RuntimeError("canonical GLIM58 table is not injective on vocabulary")
    return torch.from_numpy(value)


def component_program_table() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    programs: list[list[tuple[int, ...] | None]] = [
        [None] * ROLE_SIZES[role] for role in range(3)
    ]
    for offset in range(11_172):
        character = chr(0xAC00 + offset)
        roles = glim.split_hangul(character)
        if roles is None:
            raise RuntimeError("modern Hangul split failed")
        frame = torch.tensor(glim.bits58(character), dtype=torch.float32)
        words = g628.payload_words(frame, True)
        for role, word in words:
            key = int(roles[role])
            value = tuple(int(bit) for bit in word)
            previous = programs[role][key]
            if previous is None:
                programs[role][key] = value
            elif previous != value:
                raise RuntimeError(f"component program disagreement: {role=} {key=}")
    bits = torch.zeros(3, max(ROLE_SIZES) + 1, MAX_PROGRAM, dtype=torch.long)
    mask = torch.zeros_like(bits, dtype=torch.bool)
    digest_rows: list[tuple[int, int, tuple[int, ...]]] = []
    for role, size in enumerate(ROLE_SIZES):
        for component in range(size):
            word = programs[role][component]
            if word is None or len(word) > MAX_PROGRAM:
                raise RuntimeError(f"invalid component program: {role=} {component=}")
            bits[role, component, : len(word)] = torch.tensor(word, dtype=torch.long)
            mask[role, component, : len(word)] = True
            digest_rows.append((role, component, word))
    audit = {
        "role_sizes": ROLE_SIZES,
        "unique_programs": [len(set(value for value in row if value is not None)) for row in programs],
        "maximum_lengths": [max(len(value or ()) for value in row) for row in programs],
        "program_sha256": common.sha256_array(
            np.frombuffer(repr(digest_rows).encode("utf-8"), dtype=np.uint8)
        ),
    }
    if audit["unique_programs"] != list(ROLE_SIZES):
        raise RuntimeError(f"component program collision: {audit}")
    return bits, mask, audit


PROGRAM_BITS, PROGRAM_MASK, PROGRAM_AUDIT = component_program_table()


def mode_apply_sequence(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, state: torch.Tensor,
) -> torch.Tensor:
    batch, length, lanes, n, _, _ = state.shape
    value = torch.matmul(a, state.reshape(batch, length, lanes, n, n * n))
    value = value.reshape(batch, length, lanes, n, n, n)
    value = value.permute(0, 1, 2, 4, 3, 5).reshape(
        batch, length, lanes, n, n * n
    )
    value = torch.matmul(b, value)
    value = value.reshape(batch, length, lanes, n, n, n).permute(
        0, 1, 2, 4, 3, 5
    )
    value = torch.matmul(
        value.reshape(batch, length, lanes, n * n, n),
        c.transpose(-1, -2),
    )
    return value.reshape(batch, length, lanes, n, n, n)


def kronecker_affine_scan(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, bias: torch.Tensor,
) -> torch.Tensor:
    """Inclusive Hillis-Steele scan of s[t]=K[t]s[t-1]+bias[t]."""
    length = int(bias.shape[1])
    offset = 1
    while offset < length:
        right_a, left_a = a[:, offset:], a[:, :-offset]
        right_b, left_b = b[:, offset:], b[:, :-offset]
        right_c, left_c = c[:, offset:], c[:, :-offset]
        composed_a = torch.matmul(right_a, left_a)
        composed_b = torch.matmul(right_b, left_b)
        composed_c = torch.matmul(right_c, left_c)
        composed_bias = (
            mode_apply_sequence(
                right_a, right_b, right_c, bias[:, :-offset]
            )
            + bias[:, offset:]
        )
        a = torch.cat((a[:, :offset], composed_a), dim=1)
        b = torch.cat((b[:, :offset], composed_b), dim=1)
        c = torch.cat((c[:, :offset], composed_c), dim=1)
        bias = torch.cat((bias[:, :offset], composed_bias), dim=1)
        offset *= 2
    return bias


class KroneckerAffineScanFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        states = kronecker_affine_scan(a, b, c, bias)
        ctx.save_for_backward(a, b, c, states)
        return states

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a, b, c, states = ctx.saved_tensors
        batch, length, lanes, n, _ = a.shape
        identity = torch.eye(n, device=a.device, dtype=a.dtype).view(
            1, 1, 1, n, n
        ).expand(batch, 1, lanes, n, n)

        def reverse_adjoint(value: torch.Tensor) -> torch.Tensor:
            tail = value[:, 1:].flip(1).transpose(-1, -2)
            return torch.cat((identity, tail), dim=1)

        reverse_gradient = grad_output.flip(1)
        reverse_lambda = kronecker_affine_scan(
            reverse_adjoint(a),
            reverse_adjoint(b),
            reverse_adjoint(c),
            reverse_gradient,
        )
        lambdas = reverse_lambda.flip(1)
        zero = torch.zeros_like(states[:, :1])
        previous = torch.cat((zero, states[:, :-1]), dim=1)

        with torch.enable_grad():
            a_local = a.detach().requires_grad_(True)
            b_local = b.detach().requires_grad_(True)
            c_local = c.detach().requires_grad_(True)
            transformed = mode_apply_sequence(
                a_local, b_local, c_local, previous.detach()
            )
            grad_a, grad_b, grad_c = torch.autograd.grad(
                transformed,
                (a_local, b_local, c_local),
                lambdas.detach(),
                retain_graph=False,
                create_graph=False,
            )
        return grad_a, grad_b, grad_c, lambdas


def scan_equivalence_audit(mode_size: int) -> float:
    generator = torch.Generator().manual_seed(700_991)
    batch, length, lanes = 2, 9, 2
    identity = torch.eye(mode_size, dtype=torch.float64)
    factors = []
    for _ in range(3):
        noise = torch.randn(
            batch, length, lanes, mode_size, mode_size,
            dtype=torch.float64, generator=generator,
        )
        factors.append(identity.view(1, 1, 1, mode_size, mode_size) + 0.01 * noise)
    bias = torch.randn(
        batch, length, lanes, mode_size, mode_size, mode_size,
        dtype=torch.float64, generator=generator,
    ) * 0.03
    parallel = kronecker_affine_scan(*factors, bias)
    state = torch.zeros_like(bias[:, 0])
    sequential = []
    for position in range(length):
        state = mode_apply_sequence(
            factors[0][:, position : position + 1],
            factors[1][:, position : position + 1],
            factors[2][:, position : position + 1],
            state.unsqueeze(1),
        ).squeeze(1) + bias[:, position]
        sequential.append(state)
    reference = torch.stack(sequential, dim=1)
    return float((parallel - reference).abs().max())


def scan_gradient_audit() -> float:
    generator = torch.Generator().manual_seed(700_992)
    batch, length, lanes, n = 1, 5, 1, 2
    identity = torch.eye(n, dtype=torch.float64).view(1, 1, 1, n, n)
    values = [
        (
            identity
            + 0.01 * torch.randn(
                batch, length, lanes, n, n,
                dtype=torch.float64, generator=generator,
            )
        ).requires_grad_(True)
        for _ in range(3)
    ]
    bias = (
        0.03 * torch.randn(
            batch, length, lanes, n, n, n,
            dtype=torch.float64, generator=generator,
        )
    ).requires_grad_(True)
    weight = torch.randn(
        batch, length, lanes, n, n, n,
        dtype=torch.float64, generator=generator,
    )

    state = torch.zeros_like(bias[:, 0])
    rows = []
    for position in range(length):
        state = mode_apply_sequence(
            values[0][:, position : position + 1],
            values[1][:, position : position + 1],
            values[2][:, position : position + 1],
            state.unsqueeze(1),
        ).squeeze(1) + bias[:, position]
        rows.append(state)
    reference = torch.stack(rows, dim=1)
    reference_grads = torch.autograd.grad(
        (reference * weight).sum(), (*values, bias)
    )

    custom_values = [value.detach().clone().requires_grad_(True) for value in values]
    custom_bias = bias.detach().clone().requires_grad_(True)
    custom = KroneckerAffineScanFunction.apply(*custom_values, custom_bias)
    custom_grads = torch.autograd.grad(
        (custom * weight).sum(), (*custom_values, custom_bias)
    )
    return max(
        float((left - right).abs().max())
        for left, right in zip(reference_grads, custom_grads)
    )


def fused_scan_audit(device: torch.device) -> tuple[float, float]:
    """Independently compare the live NVRTC kernel with PyTorch autograd."""
    if device.type != "cuda":
        return 0.0, 0.0
    generator = torch.Generator(device=device).manual_seed(700_996)
    batch, length, lanes, n = 1, 5, 1, 4
    identity = torch.eye(n, device=device).view(1, 1, 1, n, n)
    originals = [
        identity + 0.01 * torch.randn(
            batch, length, lanes, n, n,
            device=device, generator=generator,
        )
        for _ in range(3)
    ]
    original_bias = 0.03 * torch.randn(
        batch, length, lanes, n, n, n,
        device=device, generator=generator,
    )
    weight = torch.randn(
        batch, length, lanes, n, n, n,
        device=device, generator=generator,
    )
    reference_values = [
        value.detach().clone().requires_grad_(True) for value in originals
    ]
    reference_bias = original_bias.detach().clone().requires_grad_(True)
    reference = fused_cuda.reference_scan(*reference_values, reference_bias)
    reference_grads = torch.autograd.grad(
        (reference * weight).sum(), (*reference_values, reference_bias)
    )
    fused_values = [
        value.detach().clone().requires_grad_(True) for value in originals
    ]
    fused_bias = original_bias.detach().clone().requires_grad_(True)
    observed = fused_cuda.fused_kps4_scan(*fused_values, fused_bias)
    observed_grads = torch.autograd.grad(
        (observed * weight).sum(), (*fused_values, fused_bias)
    )
    torch.cuda.synchronize(device)
    forward_error = float((observed - reference).abs().max().cpu())
    gradient_error = max(
        float((left - right).abs().max().cpu())
        for left, right in zip(observed_grads, reference_grads)
    )
    return forward_error, gradient_error


def fixed_program_operators(
    mode_size: int, lanes: int, layer_index: int,
) -> torch.Tensor:
    """Compile the fixed raw-bit programs once; no trainable component table."""
    identity = torch.eye(mode_size, dtype=torch.float64)
    generators = torch.empty(3, 2, lanes, mode_size, mode_size, dtype=torch.float64)
    row = torch.arange(1, mode_size + 1, dtype=torch.float64).view(mode_size, 1)
    col = torch.arange(1, mode_size + 1, dtype=torch.float64).view(1, mode_size)
    for role in range(3):
        for bit in range(2):
            for lane in range(lanes):
                phase = (
                    math.sqrt(2.0 + bit) * (lane + 1)
                    + math.sqrt(5.0 + role)
                    + math.sqrt(7.0 + layer_index)
                )
                raw = torch.sin(phase * row + (role + 1.5) * col)
                skew = raw - raw.T
                skew = 0.17 * skew / torch.linalg.matrix_norm(skew).clamp_min(1e-12)
                generators[role, bit, lane] = torch.linalg.solve(
                    identity - skew, identity + skew
                )
    result = identity.view(1, 1, 1, mode_size, mode_size).expand(
        3, max(ROLE_SIZES) + 1, lanes, mode_size, mode_size
    ).clone()
    for role, size in enumerate(ROLE_SIZES):
        for component in range(size):
            operator = identity.expand(lanes, mode_size, mode_size).clone()
            for position in range(MAX_PROGRAM):
                if not bool(PROGRAM_MASK[role, component, position]):
                    continue
                bit = int(PROGRAM_BITS[role, component, position])
                operator = torch.matmul(generators[role, bit], operator)
            result[role, component] = operator
    return result.float()


class KPSMixer(nn.Module):
    def __init__(
        self, width: int, mode_size: int, role_map: torch.Tensor,
        layer_index: int,
    ) -> None:
        super().__init__()
        state_width = mode_size**3
        if width % state_width:
            raise ValueError(f"KPS width must be divisible by n^3={state_width}")
        self.width = width
        self.mode_size = mode_size
        self.lanes = width // state_width
        self.register_buffer("role_map", role_map.detach().clone(), persistent=True)
        self.register_buffer(
            "fixed_programs",
            fixed_program_operators(mode_size, self.lanes, layer_index),
            persistent=True,
        )
        self.role_gate = nn.Parameter(torch.zeros(3))
        self.decay_logit = nn.Parameter(torch.full((self.lanes,), math.log(4.0)))
        self.write = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def component_operators(self) -> list[torch.Tensor]:
        n = self.mode_size
        identity = torch.eye(
            n, device=self.fixed_programs.device, dtype=torch.float32
        ).view(1, 1, n, n)
        outputs: list[torch.Tensor] = []
        for role, size in enumerate(ROLE_SIZES):
            fixed = self.fixed_programs[role, : size + 1].float()
            gate = torch.tanh(self.role_gate[role].float())
            outputs.append(identity + gate * (fixed - identity))
        return outputs

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        batch, length, _ = hidden.shape
        n = self.mode_size
        writes = torch.tanh(self.write(hidden)).reshape(
            batch, length, self.lanes, n, n, n
        )
        operators = self.component_operators()
        routes = self.role_map[token_ids]
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            a = operators[0][routes[..., 0]].float()
            b = operators[1][routes[..., 1]].float()
            c = operators[2][routes[..., 2]].float()
            decay = torch.sigmoid(self.decay_logit.float()).view(
                1, 1, self.lanes, 1, 1
            )
            factor_decay = decay.pow(1.0 / 3.0)
            a, b, c = factor_decay * a, factor_decay * b, factor_decay * c
            bias = (1.0 - decay).unsqueeze(-1) * writes.float()
            if hidden.device.type == "cuda" and n == 4:
                states = fused_cuda.fused_kps4_scan(a, b, c, bias)
            else:
                states = (
                    KroneckerAffineScanFunction.apply(a, b, c, bias)
                    if self.training
                    else kronecker_affine_scan(a, b, c, bias)
                )
        joined = states.reshape(batch, length, self.width).to(hidden.dtype)
        return self.output(joined)


class KPSBlock(nn.Module):
    def __init__(
        self, width: int, mode_size: int, expansion: int, role_map: torch.Tensor,
        layer_index: int,
    ) -> None:
        super().__init__()
        self.norm1 = g683.RMSNorm(width)
        self.norm2 = g683.RMSNorm(width)
        self.mixer = KPSMixer(width, mode_size, role_map, layer_index)
        self.ffn = g683.SwiGLU(width, expansion)

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.mixer(self.norm1(hidden), token_ids)
        return hidden + self.ffn(self.norm2(hidden))


class KPSLanguageModel(nn.Module):
    def __init__(
        self,
        frame_table: torch.Tensor,
        width: int,
        layers: int,
        mode_size: int,
        expansion: int,
        role_map: torch.Tensor,
        checkpoint_blocks: bool,
    ) -> None:
        super().__init__()
        self.arm = "KPS"
        self.checkpoint_blocks = checkpoint_blocks
        self.register_buffer("frame_table", frame_table.detach().clone(), persistent=True)
        self.input_projection = nn.Linear(58, width, bias=False)
        self.blocks = nn.ModuleList([
            KPSBlock(width, mode_size, expansion, role_map, layer_index)
            for layer_index in range(layers)
        ])
        self.norm = g683.RMSNorm(width)
        self.output = nn.Linear(width, frame_table.shape[0], bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        frames = self.frame_table[token_ids].to(self.input_projection.weight.dtype)
        hidden = self.input_projection(frames)
        for block in self.blocks:
            hidden = (
                checkpoint(block, hidden, token_ids, use_reentrant=False)
                if self.training and self.checkpoint_blocks
                else block(hidden, token_ids)
            )
        return self.output(self.norm(hidden))


def build_model(
    arm: str,
    vocab: int,
    frames: torch.Tensor,
    maps: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> nn.Module:
    if arm == "TF":
        return g683.LanguageModel(
            vocab, args.seq_len, args.hidden, args.layers, args.heads,
            args.tf_ff, "TF", None, args.basis, args.checkpoint_blocks,
        )
    return KPSLanguageModel(
        frames, args.hidden, args.layers, args.mode_size, args.kps_ff,
        maps[arm], args.checkpoint_blocks,
    )


def role_audits(
    arms: tuple[str, ...], vocab: int, frames: torch.Tensor,
    maps: dict[str, torch.Tensor], args: argparse.Namespace, device: torch.device,
) -> tuple[float, float]:
    role_arms = [arm for arm in arms if arm != "TF"]
    if not role_arms:
        return 0.0, 0.0
    probe = (
        torch.arange(2 * args.seq_len, dtype=torch.long)
        .reshape(2, args.seq_len).remainder(vocab).to(device)
    )
    outputs: dict[str, torch.Tensor] = {}
    anchor_model: nn.Module | None = None
    for arm in role_arms:
        common.seed_all(args.seed)
        model = build_model(arm, vocab, frames, maps, args).to(device).eval()
        with torch.no_grad():
            outputs[arm] = model(probe).float().cpu()
        if anchor_model is None:
            anchor_model = model
        else:
            model.to("cpu")
    anchor = outputs[role_arms[0]]
    step0 = max(float((anchor - outputs[arm]).abs().max()) for arm in role_arms)
    if anchor_model is None:
        raise RuntimeError("missing KPS causal audit model")
    changed = probe.clone()
    changed[:, args.seq_len // 2 :] = torch.flip(changed[:, args.seq_len // 2 :], dims=(1,))
    with torch.no_grad():
        original = anchor_model(probe)
        perturbed = anchor_model(changed)
    future = float(
        (original[:, : args.seq_len // 2] - perturbed[:, : args.seq_len // 2])
        .abs().max().float().cpu()
    )
    anchor_model.to("cpu")
    torch.cuda.empty_cache()
    return step0, future


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required unless --allow-cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    arms = tuple(value.strip().upper() for value in args.arms.split(",") if value.strip())
    if not arms or any(arm not in ALL_ARMS for arm in arms):
        raise ValueError(f"invalid arms: {arms}")
    if args.hidden % (args.mode_size**3):
        raise ValueError("hidden must be divisible by mode_size^3")

    scan_error = scan_equivalence_audit(args.mode_size)
    if scan_error > 1e-10:
        raise RuntimeError(f"KPS parallel scan mismatch: {scan_error}")
    gradient_error = scan_gradient_audit()
    if gradient_error > 1e-10:
        raise RuntimeError(f"KPS custom adjoint mismatch: {gradient_error}")
    fused_forward_error, fused_gradient_error = fused_scan_audit(device)
    if fused_forward_error > 2e-5 or fused_gradient_error > 2e-4:
        raise RuntimeError(
            "KPS fused CUDA mismatch: "
            f"{fused_forward_error=} {fused_gradient_error=}"
        )

    train, val, chars, frequency = common.load_data(args.train_chars)
    frames = canonical_frames(chars)
    maps, map_audit = g683.build_role_maps(chars, frequency)
    schedule = common.schedule(
        len(train), args.seq_len, args.batch_size, args.steps, args.seed
    )
    eval_starts = np.linspace(
        0, len(val) - args.seq_len - 1, args.eval_windows, dtype=np.int64
    )

    counts: dict[str, int] = {}
    initial: dict[str, dict[str, torch.Tensor]] = {}
    for arm in arms:
        common.seed_all(args.seed)
        model = build_model(arm, len(chars), frames, maps, args)
        counts[arm] = common.trainable_count(model)
        initial[arm] = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
    role_counts = {counts[arm] for arm in arms if arm != "TF"}
    if len(role_counts) > 1:
        raise RuntimeError(f"KPS role parameter mismatch: {counts}")

    step0, future = role_audits(arms, len(chars), frames, maps, args, device)
    if step0 != 0.0 or future > 2e-5:
        raise RuntimeError(f"KPS identity/causal audit failed: {step0=} {future=}")
    parameter_delta = None
    if "TF" in counts and "TRUE" in counts:
        parameter_delta = (counts["TRUE"] - counts["TF"]) / counts["TF"]

    provenance = {
        "code_sha256": common.sha256_file(Path(__file__).resolve()),
        "dependency_683_sha256": common.sha256_file(Path(g683.__file__).resolve()),
        "dependency_699_audit_sha256": common.sha256_file(
            ROOT / "GLIM3_699_KRONECKER_PROGRAM_STATE_AUDIT.json"
        ),
        "fused_cuda_code_sha256": common.sha256_file(
            Path(fused_cuda.__file__).resolve()
        ),
        "fused_cuda_source_sha256": common.sha256_array(
            np.frombuffer(fused_cuda.CUDA_SOURCE.encode("utf-8"), dtype=np.uint8)
        ),
        "cache_sha256": common.sha256_file(common.CACHE),
        "train_sha256": common.sha256_array(train),
        "val_sha256": common.sha256_array(val),
        "frame_table_sha256": common.sha256_array(frames.numpy()),
        "schedule_sha256": common.sha256_array(schedule),
        "eval_starts_sha256": common.sha256_array(eval_starts),
        "external_pretrained_model_weight_embedding_teacher": False,
    }
    audits: dict[str, Any] = {
        "parameter_counts": counts,
        "parameter_delta_true_vs_tf": parameter_delta,
        "role_step0_max_abs_error": step0,
        "future_prefix_max_abs_error": future,
        "learned_token_embedding_in_kps": False,
        "learned_position_embedding_in_kps": False,
        "canonical_glim58_input": True,
        "component_program_audit": PROGRAM_AUDIT,
        "fixed_program_operator_cache": True,
        "trainable_component_or_token_operator_table": False,
        "tensor_state_width": args.mode_size**3,
        "tensor_lanes": args.hidden // (args.mode_size**3),
        "parallel_scan_sequential_max_abs_error": scan_error,
        "custom_adjoint_autograd_max_abs_error": gradient_error,
        "fused_cuda_forward_max_abs_error": fused_forward_error,
        "fused_cuda_gradient_max_abs_error": fused_gradient_error,
        "cuda_scan_backend": (
            "nvrtc_fused_sm86" if device.type == "cuda" else "torch_reference"
        ),
        "parallel_scan_stages": int(math.ceil(math.log2(args.seq_len))),
    }
    if args.probe_only:
        result = {
            "experiment": EXPERIMENT,
            "verdict": "KPS_PROBE_PASS",
            "configuration": vars(args) | {"arms_parsed": arms},
            "device": {"name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
            "provenance": provenance,
            "role_map_audit": map_audit,
            "audits": audits,
            "claim_boundary": "Architecture, parameter, step0, and causal probe only.",
        }
        common.atomic_json(Path(args.output), result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    results: dict[str, Any] = {}
    for arm in arms:
        common.seed_all(args.seed)
        model = build_model(arm, len(chars), frames, maps, args)
        results[arm] = g683.train_arm(
            arm, model, initial[arm], train, val, schedule, eval_starts,
            args, device, amp_dtype,
        )
    bpc = {arm: float(row["final_bpc"]) for arm, row in results.items()}
    gains = {
        f"{arm}_minus_TRUE": score - bpc["TRUE"]
        for arm, score in bpc.items() if arm != "TRUE"
    } if "TRUE" in bpc else {}
    wall_ratio = None
    if "TF" in results and "TRUE" in results:
        wall_ratio = results["TRUE"]["elapsed_seconds"] / results["TF"]["elapsed_seconds"]
    ownership = min(
        gains.get("TOKEN_minus_TRUE", -math.inf),
        gains.get("SHUFFLE_minus_TRUE", -math.inf),
    )
    gates = {
        "finite": all(row["finite"] for row in results.values()),
        "step0_exact": step0 == 0.0,
        "causal": future <= 2e-5,
        "parallel_scan_exact": scan_error <= 1e-10,
        "custom_adjoint_exact": gradient_error <= 1e-10,
        "fused_cuda_forward_exact": fused_forward_error <= 2e-5,
        "fused_cuda_adjoint_exact": fused_gradient_error <= 2e-4,
        "role_parameters_equal": len(role_counts) <= 1,
        "parameter_delta_abs_le_0_5pct": parameter_delta is None or abs(parameter_delta) <= 0.005,
        "true_program_path_used": "TRUE" not in results or results["TRUE"]["role_path_used"],
        "wall_time_ratio_le_1_25": wall_ratio is None or wall_ratio <= 1.25,
        "tf_gap_ge_0_15": gains.get("TF_minus_TRUE", -math.inf) >= 0.15,
        "gi_program_gain_ge_0_15": gains.get("GI_minus_TRUE", -math.inf) >= 0.15,
        "token_and_shuffle_ownership_ge_0_10": ownership >= 0.10,
    }
    technical_names = (
        "finite", "step0_exact", "causal", "parallel_scan_exact", "custom_adjoint_exact",
        "fused_cuda_forward_exact", "fused_cuda_adjoint_exact", "role_parameters_equal",
        "parameter_delta_abs_le_0_5pct", "true_program_path_used",
    )
    if args.smoke:
        verdict = "KPS_SMOKE_PASS" if all(gates[name] for name in technical_names) else "KPS_SMOKE_FAIL"
    elif all(arm in arms for arm in ALL_ARMS):
        verdict = "PROMOTE_KPS_TO_3SEED_4X" if all(gates.values()) else "KILL_KPS_SCREEN_GATE_FAIL"
    else:
        verdict = "KPS_PARTIAL_MEASUREMENT"
    audits["wall_time_ratio_true_vs_tf"] = wall_ratio
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": vars(args) | {"arms_parsed": arms},
        "device": {
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "total_memory": torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else 0,
            "amp_dtype": str(amp_dtype),
        },
        "provenance": provenance,
        "role_map_audit": map_audit,
        "audits": audits,
        "arms": results,
        "final_bpc": bpc,
        "gains": gains,
        "gates": gates,
        "claim_boundary": "One-seed scratch KPS screen; only all registered gates permit scaling.",
    }
    common.atomic_json(Path(args.output), report)
    print(json.dumps(
        {"verdict": verdict, "final_bpc": bpc, "gains": gains, "gates": gates},
        ensure_ascii=False, indent=2,
    ))
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(OUT))
    value.add_argument("--arms", default="TF,GI,TRUE,TOKEN,SHUFFLE")
    value.add_argument("--train-chars", type=int, default=50_000_000)
    value.add_argument("--seq-len", type=int, default=128)
    value.add_argument("--batch-size", type=int, default=2)
    value.add_argument("--steps", type=int, default=1000)
    value.add_argument("--hidden", type=int, default=512)
    value.add_argument("--layers", type=int, default=7)
    value.add_argument("--heads", type=int, default=8)
    value.add_argument("--basis", type=int, default=8)
    value.add_argument("--mode-size", type=int, default=4)
    value.add_argument("--tf-ff", type=int, default=1365)
    value.add_argument("--kps-ff", type=int, default=1714)
    value.add_argument("--lr", type=float, default=3e-4)
    value.add_argument("--eval-windows", type=int, default=64)
    value.add_argument("--eval-batch", type=int, default=8)
    value.add_argument("--eval-every", type=int, default=100)
    value.add_argument("--seed", type=int, default=SEED)
    value.add_argument("--checkpoint-blocks", action="store_true")
    value.add_argument("--allow-cpu", action="store_true")
    value.add_argument("--probe-only", action="store_true")
    value.add_argument("--smoke", action="store_true")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.smoke:
        args.output = str(ROOT / "GLIM3_700_KPS_FUSED_CUDA_SMOKE.json")
        args.arms = "GI,TRUE,TOKEN,SHUFFLE"
        args.train_chars = 100_000
        args.seq_len = 8
        args.batch_size = 2
        args.steps = 2
        args.hidden = 64
        args.layers = 1
        args.heads = 4
        args.mode_size = 4
        args.tf_ff = 176
        args.kps_ff = 218
        args.eval_windows = 4
        args.eval_batch = 2
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
