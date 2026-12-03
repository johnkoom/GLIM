"""GLIM3 617: contextual operator metric scout.

This is a kill-or-continue test, not a performance claim.  The model has no
token embedding table and no learned vocabulary output head.  A 58-bit token
address selects shared binary primitive operators.  A candidate token is
scored by applying its address-assembled operator to the current binary state.

Arm T uses canonical GLIM v2 Hangul addresses.  Arm S uses the same addresses
shuffled between similarly frequent Hangul characters.  Arm C keeps the true
addresses but replaces the non-commuting Feistel program with a commuting XOR
mask.  All trainable tensors, batches, negatives, and optimizer settings are
otherwise identical.  Finite binary half-life lanes provide controlled loss.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from glim_encoder import encode_syllable


EXP_NAME = "GLIM3_617_CONTEXTUAL_OPERATOR_METRIC_SCOUT_V1"
UNK = "\ufffd"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=EXP_NAME)
    p.add_argument("--corpus", type=str, default=r"D:\COPURS_말뭉치\korean_corpus.txt")
    p.add_argument("--max-chars", type=int, default=6_000_000)
    p.add_argument("--vocab", type=int, default=384)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--seq-len", type=int, default=24)
    p.add_argument("--burn-in", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--negatives", type=int, default=64)
    p.add_argument("--half-lives", type=str, default="1,2,4,8,16,32,64,128,256")
    p.add_argument("--tbptt", type=int, default=4)
    p.add_argument("--round-grad-scale", type=float, default=0.5)
    p.add_argument("--initial-scale", type=float, default=8.0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--control-margin", type=float, default=0.05)
    p.add_argument("--validity-margin", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=617_001)
    p.add_argument("--shuffle-seed", type=int, default=617_911)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--output", type=str, default="glim3_617_results.json")
    p.add_argument("--smoke", action="store_true")
    args, unknown = p.parse_known_args()
    if unknown:
        print(f"[617-ARGS] ignoring notebook arguments: {unknown}")
    if args.smoke:
        args.max_chars = min(args.max_chars, 300_000)
        args.vocab = min(args.vocab, 192)
        args.dim = min(args.dim, 32)
        args.rounds = min(args.rounds, 4)
        args.seq_len = min(args.seq_len, 12)
        args.burn_in = min(args.burn_in, 2)
        args.batch_size = min(args.batch_size, 6)
        args.negatives = min(args.negatives, 16)
        args.steps = min(args.steps, 3)
        args.eval_every = 1
        args.eval_batches = 1
        args.tbptt = min(args.tbptt, 2)
    return args


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(want: str) -> torch.device:
    if want == "cpu":
        return torch.device("cpu")
    if want == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_text(path: Path, max_chars: int) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        text = f.read(max_chars)
    if len(text) < 20_000:
        raise RuntimeError(f"corpus too short: {len(text):,} chars")
    return text


def make_vocab(train_text: str, size: int) -> tuple[list[str], dict[str, int], Counter]:
    counts = Counter(train_text)
    chars = [c for c, _ in counts.most_common(max(1, size - 1)) if c != UNK]
    itos = [UNK] + chars[: size - 1]
    stoi = {c: i for i, c in enumerate(itos)}
    return itos, stoi, counts


def ids_from_text(text: str, stoi: dict[str, int]) -> torch.Tensor:
    return torch.tensor([stoi.get(c, 0) for c in text], dtype=torch.long)


def fallback_bits(char: str) -> str:
    # Non-Hangul symbols are controls, not a GLIM claim.  Give them stable,
    # collision-resistant 58-bit addresses and never shuffle those rows.
    digest = hashlib.sha256(("GLIM617:" + char).encode("utf-8")).digest()
    return "".join(f"{b:08b}" for b in digest)[:58]


def code_for_char(char: str) -> str:
    bits = encode_syllable(char)
    return bits if bits is not None else fallback_bits(char)


def build_code_tables(
    itos: list[str], counts: Counter, shuffle_seed: int
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    true_rows = [code_for_char(c) for c in itos]
    if any(len(bits) != 58 for bits in true_rows):
        raise AssertionError("all code rows must contain 58 bits")

    shuffled_rows = list(true_rows)
    hangul_ids = [i for i, c in enumerate(itos) if "\uac00" <= c <= "\ud7a3"]
    # Adjacent frequency ranks are grouped in windows of 32.  This removes the
    # easy unigram confound while still moving almost every Hangul address.
    hangul_ids.sort(key=lambda i: (-counts[itos[i]], itos[i]))
    rng = random.Random(shuffle_seed)
    for start in range(0, len(hangul_ids), 32):
        group = hangul_ids[start : start + 32]
        if len(group) < 2:
            continue
        perm = group[:]
        for _ in range(20):
            rng.shuffle(perm)
            if all(a != b for a, b in zip(group, perm)):
                break
        for dst, src in zip(group, perm):
            shuffled_rows[dst] = true_rows[src]

    moved = sum(true_rows[i] != shuffled_rows[i] for i in hangul_ids)
    true_tensor = torch.tensor([[int(b) for b in row] for row in true_rows], dtype=torch.float32)
    shuffled_tensor = torch.tensor(
        [[int(b) for b in row] for row in shuffled_rows], dtype=torch.float32
    )
    stats = {
        "hangul_rows": len(hangul_ids),
        "moved_hangul_rows": moved,
        "moved_rate": moved / max(1, len(hangul_ids)),
        "unique_true": len(set(true_rows)),
        "unique_shuffled": len(set(shuffled_rows)),
    }
    return true_tensor, shuffled_tensor, stats


def ste_sign(x: torch.Tensor) -> torch.Tensor:
    hard = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return x + (hard - x).detach()


def scale_gradient(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Identity forward, scaled backward; prevents Feistel Jacobian explosion."""
    return x.detach() + scale * (x - x.detach())


class ContextualOperatorMetric(nn.Module):
    def __init__(
        self,
        codes: torch.Tensor,
        dim: int,
        rounds: int,
        half_lives: list[int],
        operator_mode: str = "feistel",
        round_grad_scale: float = 0.5,
        initial_scale: float = 8.0,
    ):
        super().__init__()
        if dim % 2:
            raise ValueError("dim must be even")
        if rounds < 2:
            raise ValueError("rounds must be at least two")
        if operator_mode not in {"feistel", "commuting"}:
            raise ValueError(f"unknown operator mode: {operator_mode}")
        if not half_lives or any(x < 1 for x in half_lives):
            raise ValueError("half-lives must be positive integers")
        if not 0.0 < round_grad_scale <= 1.0:
            raise ValueError("round-grad-scale must be in (0, 1]")
        if initial_scale <= 1.0:
            raise ValueError("initial-scale must be > 1")
        self.dim = dim
        self.half = dim // 2
        self.rounds = rounds
        self.operator_mode = operator_mode
        self.round_grad_scale = round_grad_scale
        self.register_buffer("codes", codes.clone())
        # Contiguous binary lanes on a log2 time grid.  Reset phases are spread
        # inside each lane so a whole timescale does not disappear at once.
        lane_sizes = [dim // len(half_lives)] * len(half_lives)
        for i in range(dim % len(half_lives)):
            lane_sizes[i] += 1
        periods_list: list[int] = []
        phases_list: list[int] = []
        for period, lane_size in zip(half_lives, lane_sizes):
            periods_list.extend([period] * lane_size)
            phases_list.extend([(j * period) // lane_size for j in range(lane_size)])
        periods = torch.tensor(periods_list, dtype=torch.long)
        phases = torch.tensor(phases_list, dtype=torch.long)
        self.register_buffer("decay_periods", periods)
        self.register_buffer("decay_phases", phases)
        self.primitive_logits = nn.Parameter(torch.empty(58, self.half))
        self.forecast_1 = nn.Parameter(torch.empty(dim, dim))
        self.forecast_2 = nn.Parameter(torch.empty(dim, dim))
        self.initial_state = nn.Parameter(torch.empty(dim))
        raw_scale = math.log(math.expm1(initial_scale - 1.0))
        self.logit_scale_raw = nn.Parameter(torch.tensor(raw_scale))
        nn.init.normal_(self.primitive_logits, std=0.35)
        nn.init.normal_(self.forecast_1, std=0.18)
        nn.init.normal_(self.forecast_2, std=0.18)
        nn.init.normal_(self.initial_state, std=0.35)

        groups = []
        for r in range(rounds):
            idx = torch.arange(r, 58, rounds, dtype=torch.long)
            self.register_buffer(f"bit_group_{r}", idx)
            groups.append(idx.tolist())
        self.bit_groups = groups

    def program_table(self) -> torch.Tensor:
        masks = ste_sign(self.primitive_logits)
        programs = []
        for r in range(self.rounds):
            idx = getattr(self, f"bit_group_{r}")
            selected = torch.where(
                self.codes[:, idx, None] > 0.5,
                masks[idx][None, :, :],
                torch.ones(1, 1, self.half, device=masks.device, dtype=masks.dtype),
            )
            programs.append(selected.prod(dim=1))
        return torch.stack(programs, dim=1)  # [vocab, rounds, half]

    def _round(self, l: torch.Tensor, r: torch.Tensor, p: torch.Tensor, round_id: int):
        s1 = 1 + (2 * round_id) % max(2, r.shape[-1] - 1)
        s2 = 1 + (3 * round_id + 1) % max(2, r.shape[-1] - 1)
        left_rotation = torch.roll(r, shifts=s1, dims=-1)
        right_rotation = torch.roll(r, shifts=-s2, dims=-1)
        # Critical: the token program selects the linear map, rather than only
        # adding an XOR offset.  Forward gate is exactly binary; STE carries its
        # training gradient.  Therefore T_x(c)=M_x c+b_x and M_x depends on x.
        gate = 0.5 * (p + 1.0)
        selected = gate * left_rotation + (1.0 - gate) * right_rotation
        offset = torch.roll(p, shifts=round_id + 1, dims=-1)
        f = selected * offset
        new_l, new_r = r, l * f
        return (
            scale_gradient(new_l, self.round_grad_scale),
            scale_gradient(new_r, self.round_grad_scale),
        )

    def decay(self, state: torch.Tensor, step_index: int) -> torch.Tensor:
        """Log-spaced deterministic binary overwrite lanes with finite memory."""
        reset = (step_index % self.decay_periods) == self.decay_phases
        initial = ste_sign(self.initial_state)
        return torch.where(reset, initial, state)

    def _apply_aligned(
        self, state: torch.Tensor, program: torch.Tensor, step_index: int
    ) -> torch.Tensor:
        state = self.decay(state, step_index)
        if self.operator_mode == "commuting":
            left_mask = program.prod(dim=-2)
            shifted = [
                torch.roll(program[..., j, :], shifts=j + 1, dims=-1)
                for j in range(self.rounds)
            ]
            right_mask = torch.stack(shifted, dim=-2).prod(dim=-2)
            return state * torch.cat((left_mask, right_mask), dim=-1)

        l, r = state[..., : self.half], state[..., self.half :]
        for j in range(self.rounds):
            l, r = self._round(l, r, program[..., j, :], j)
        return torch.cat((l, r), dim=-1)

    def apply_observed(
        self, state: torch.Tensor, program: torch.Tensor, step_index: int
    ) -> torch.Tensor:
        return self._apply_aligned(state, program, step_index)

    def apply_candidates(
        self,
        state: torch.Tensor,
        programs: torch.Tensor,
        step_index: int,
        candidate_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Full evaluation: programs [V,R,H].  Sampled training: ids [B,K].
        candidate_programs = (
            programs[None, :, :, :] if candidate_ids is None else programs[candidate_ids]
        )
        return self._apply_aligned(state[:, None, :], candidate_programs, step_index)

    def forecast(self, state: torch.Tensor) -> torch.Tensor:
        w1 = ste_sign(self.forecast_1)
        w2 = ste_sign(self.forecast_2)
        h = ste_sign(F.linear(state, w1) / math.sqrt(self.dim))
        return ste_sign(F.linear(h, w2) / math.sqrt(self.dim))

    def sequence_loss(
        self,
        tokens: torch.Tensor,
        burn_in: int,
        negative_ids: torch.Tensor | None = None,
        truncate_every: int = 0,
    ) -> torch.Tensor:
        batch = tokens.shape[0]
        programs = self.program_table()
        state = ste_sign(self.initial_state)[None, :].expand(batch, -1)
        losses = []
        for t in range(tokens.shape[1]):
            target = tokens[:, t]
            if t >= burn_in:
                q = self.forecast(state)
                if negative_ids is None:
                    candidate_ids = None
                    labels = target
                else:
                    candidate_ids = torch.cat((target[:, None], negative_ids[t]), dim=1)
                    labels = torch.zeros(batch, dtype=torch.long, device=tokens.device)
                candidate_states = self.apply_candidates(
                    state, programs, t + 1, candidate_ids
                )
                scale = 1.0 + F.softplus(self.logit_scale_raw)
                logits = scale * (candidate_states * q[:, None, :]).mean(dim=-1)
                losses.append(F.cross_entropy(logits, labels))
            state = self.apply_observed(state, programs[target], t + 1)
            if truncate_every > 0 and (t + 1) % truncate_every == 0:
                state = state.detach()
        if not losses:
            raise ValueError("burn-in consumes the entire sequence")
        return torch.stack(losses).mean()

    @torch.no_grad()
    def generate(self, prompt: list[int], length: int) -> list[int]:
        programs = self.program_table()
        state = ste_sign(self.initial_state)[None, :]
        for step_index, token in enumerate(prompt, start=1):
            idx = torch.tensor([token], device=state.device)
            state = self.apply_observed(state, programs[idx], step_index)
        out = []
        for _ in range(length):
            q = self.forecast(state)
            step_index = len(prompt) + len(out) + 1
            candidate_states = self.apply_candidates(state, programs, step_index)
            logits = (candidate_states * q[:, None, :]).mean(dim=-1)
            token = int(logits.argmax(dim=-1).item())
            out.append(token)
            idx = torch.tensor([token], device=state.device)
            state = self.apply_observed(state, programs[idx], step_index)
        return out


def make_batch(
    ids: torch.Tensor,
    batch_size: int,
    span: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    hi = ids.numel() - span - 1
    starts = torch.randint(0, hi, (batch_size,), generator=generator)
    offsets = torch.arange(span)
    return ids[starts[:, None] + offsets[None, :]].to(device, non_blocking=True)


def make_negative_ids(
    tokens: torch.Tensor,
    vocab_size: int,
    negatives: int,
    generator: torch.Generator,
) -> torch.Tensor:
    if vocab_size < 2:
        raise ValueError("vocabulary must contain at least two symbols")
    target = tokens.detach().cpu().transpose(0, 1).unsqueeze(-1)
    raw = torch.randint(
        0,
        vocab_size - 1,
        (tokens.shape[1], tokens.shape[0], negatives),
        generator=generator,
    )
    sampled = raw + (raw >= target).to(raw.dtype)
    return sampled.to(tokens.device, non_blocking=True)


@torch.no_grad()
def evaluate(
    model: ContextualOperatorMetric,
    ids: torch.Tensor,
    starts: torch.Tensor,
    span: int,
    burn_in: int,
    device: torch.device,
) -> float:
    model.eval()
    offsets = torch.arange(span)
    losses = []
    for row in starts:
        batch = ids[row[:, None] + offsets[None, :]].to(device, non_blocking=True)
        losses.append(float(model.sequence_loss(batch, burn_in).item()))
    model.train()
    return sum(losses) / len(losses) / math.log(2.0)


def clone_trainable_state(source: nn.Module, target: nn.Module) -> None:
    with torch.no_grad():
        source_params = dict(source.named_parameters())
        target_params = dict(target.named_parameters())
        if source_params.keys() != target_params.keys():
            raise AssertionError("arm parameter sets differ")
        for name in source_params:
            target_params[name].copy_(source_params[name])


@torch.no_grad()
def context_dependence_self_test(
    model: ContextualOperatorMetric, seed: int, contexts: int = 16
) -> dict:
    """Reject the old affine-offset bug before spending one training step."""
    if model.operator_mode != "feistel":
        raise ValueError("context-dependence test requires the Feistel arm")
    programs = model.program_table()
    limit = min(64, programs.shape[0])
    flat = programs[:limit].reshape(limit, -1)
    pairwise = (flat[:, None, :] != flat[None, :, :]).sum(dim=-1)
    best = int(pairwise.argmax().item())
    x, y = divmod(best, limit)

    generator = torch.Generator().manual_seed(seed)
    states = torch.randint(0, 2, (contexts, model.dim), generator=generator)
    states = states.to(programs.device, dtype=programs.dtype).mul_(2.0).sub_(1.0)
    candidate_ids = torch.tensor([x, y], device=programs.device).repeat(contexts, 1)
    outputs = model.apply_candidates(states, programs, 3, candidate_ids)
    distances = (outputs[:, 0] != outputs[:, 1]).sum(dim=-1).cpu().tolist()
    unique_distances = sorted(set(int(x) for x in distances))
    return {
        "token_pair": [x, y],
        "program_hamming": int(pairwise[x, y].item()),
        "distances": [int(x) for x in distances],
        "unique_distances": unique_distances,
        "pass": len(unique_distances) >= 2,
    }


def train_one(
    model: ContextualOperatorMetric,
    optimizer: torch.optim.Optimizer,
    batch: torch.Tensor,
    burn_in: int,
    negative_ids: torch.Tensor,
    truncate_every: int,
) -> tuple[torch.Tensor, float]:
    optimizer.zero_grad(set_to_none=True)
    loss = model.sequence_loss(batch, burn_in, negative_ids, truncate_every)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("non-finite training loss")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return loss, float(grad_norm.item())


def decode(ids: list[int], itos: list[str]) -> str:
    return "".join(itos[i] if i else "?" for i in ids)


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    half_lives = [int(x.strip()) for x in args.half_lives.split(",") if x.strip()]

    text = read_text(Path(args.corpus), args.max_chars)
    cut = int(len(text) * 0.9)
    train_text, heldout_text = text[:cut], text[cut:]
    itos, stoi, counts = make_vocab(train_text, args.vocab)
    train_ids = ids_from_text(train_text, stoi)
    heldout_ids = ids_from_text(heldout_text, stoi)
    true_codes, shuffled_codes, shuffle_stats = build_code_tables(itos, counts, args.shuffle_seed)
    coverage_train = float((train_ids != 0).float().mean().item())
    coverage_eval = float((heldout_ids != 0).float().mean().item())

    model_true = ContextualOperatorMetric(
        true_codes,
        args.dim,
        args.rounds,
        half_lives,
        "feistel",
        args.round_grad_scale,
        args.initial_scale,
    ).to(device)
    model_shuffle = ContextualOperatorMetric(
        shuffled_codes,
        args.dim,
        args.rounds,
        half_lives,
        "feistel",
        args.round_grad_scale,
        args.initial_scale,
    ).to(device)
    model_commuting = ContextualOperatorMetric(
        true_codes,
        args.dim,
        args.rounds,
        half_lives,
        "commuting",
        args.round_grad_scale,
        args.initial_scale,
    ).to(device)
    clone_trainable_state(model_true, model_shuffle)
    clone_trainable_state(model_true, model_commuting)
    context_probe = context_dependence_self_test(model_true, args.seed + 99)
    print(
        f"[617-SELFTEST] pair={context_probe['token_pair']} "
        f"distances={context_probe['distances']} "
        f"{'PASS' if context_probe['pass'] else 'FAIL'}"
    )
    if not context_probe["pass"]:
        raise RuntimeError("context dependence invariant failed; refusing to train")
    opt_true = torch.optim.AdamW(model_true.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    opt_shuffle = torch.optim.AdamW(
        model_shuffle.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    opt_commuting = torch.optim.AdamW(
        model_commuting.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    span = args.burn_in + args.seq_len
    train_gen = torch.Generator().manual_seed(args.seed + 10)
    negative_gen = torch.Generator().manual_seed(args.seed + 11)
    eval_gen = torch.Generator().manual_seed(args.seed + 20)
    eval_starts = []
    eval_batch_size = min(args.batch_size, 12)
    for _ in range(args.eval_batches):
        hi = heldout_ids.numel() - span - 1
        eval_starts.append(torch.randint(0, hi, (eval_batch_size,), generator=eval_gen))

    config = {
        "experiment": EXP_NAME,
        "corpus": str(Path(args.corpus)),
        "chars": len(text),
        "vocab": len(itos),
        "dim": args.dim,
        "rounds": args.rounds,
        "seq_len": args.seq_len,
        "burn_in": args.burn_in,
        "batch_size": args.batch_size,
        "negative_samples": args.negatives,
        "half_lives": half_lives,
        "tbptt": args.tbptt,
        "round_grad_scale": args.round_grad_scale,
        "initial_scale": args.initial_scale,
        "control_margin": args.control_margin,
        "validity_margin": args.validity_margin,
        "steps": args.steps,
        "lr": args.lr,
        "device": str(device),
        "coverage_train": coverage_train,
        "coverage_eval": coverage_eval,
        "shuffle": shuffle_stats,
        "parameters_per_arm": sum(p.numel() for p in model_true.parameters()),
        "context_dependence_self_test": context_probe,
        "binary_contract": {
            "token_input": "fixed 58-bit address, no embedding table",
            "context": "bipolar Feistel plus log2-spaced binary overwrite lanes",
            "candidate_output": "address-assembled intervention plus XNOR score",
            "train_scaffold": "STE, CE, AdamW",
        },
        "verdict_contract": {
            "INVALID_UNTRAINED": f"any arm fails to beat uniform by {args.validity_margin:.3f} BPC",
            "KILL": f"true GLIM does not beat both controls by {args.control_margin:.3f} BPC",
            "PARK_PENDING_101": f"true GLIM beats both controls by >= {args.control_margin:.3f}; absolute 101 gate remains",
            "PROMOTE": "reserved for a paired GLIM3-101 absolute BPC win",
        },
    }
    print("[617-CONFIG] " + json.dumps(config, ensure_ascii=False))

    t0 = time.time()
    initial_true = evaluate(
        model_true, heldout_ids, eval_starts, span, args.burn_in, device
    )
    initial_shuffle = evaluate(
        model_shuffle, heldout_ids, eval_starts, span, args.burn_in, device
    )
    initial_commuting = evaluate(
        model_commuting, heldout_ids, eval_starts, span, args.burn_in, device
    )
    initial_gain_shuffle = initial_shuffle - initial_true
    initial_gain_commuting = initial_commuting - initial_true
    print(
        f"[MILESTONE 0] T={initial_true:.5f} S={initial_shuffle:.5f} "
        f"C={initial_commuting:.5f} | S-T={initial_gain_shuffle:+.5f} "
        f"C-T={initial_gain_commuting:+.5f}"
    )

    history = []
    last_true = initial_true
    last_shuffle = initial_shuffle
    last_commuting = initial_commuting
    for step in range(1, args.steps + 1):
        batch = make_batch(train_ids, args.batch_size, span, train_gen, device)
        negative_ids = make_negative_ids(batch, len(itos), args.negatives, negative_gen)

        loss_true, grad_true = train_one(
            model_true,
            opt_true,
            batch,
            args.burn_in,
            negative_ids,
            args.tbptt,
        )
        loss_shuffle, grad_shuffle = train_one(
            model_shuffle,
            opt_shuffle,
            batch,
            args.burn_in,
            negative_ids,
            args.tbptt,
        )
        loss_commuting, grad_commuting = train_one(
            model_commuting,
            opt_commuting,
            batch,
            args.burn_in,
            negative_ids,
            args.tbptt,
        )

        if step % args.eval_every == 0 or step == args.steps:
            last_true = evaluate(
                model_true, heldout_ids, eval_starts, span, args.burn_in, device
            )
            last_shuffle = evaluate(
                model_shuffle, heldout_ids, eval_starts, span, args.burn_in, device
            )
            last_commuting = evaluate(
                model_commuting, heldout_ids, eval_starts, span, args.burn_in, device
            )
            gain_shuffle = last_shuffle - last_true
            gain_commuting = last_commuting - last_true
            excess_shuffle = gain_shuffle - initial_gain_shuffle
            excess_commuting = gain_commuting - initial_gain_commuting
            elapsed = time.time() - t0
            point = {
                "step": step,
                "train_true_bpc": float(loss_true.item() / math.log(2.0)),
                "train_shuffled_bpc": float(loss_shuffle.item() / math.log(2.0)),
                "train_commuting_bpc": float(loss_commuting.item() / math.log(2.0)),
                "grad_norm_true": grad_true,
                "grad_norm_shuffled": grad_shuffle,
                "grad_norm_commuting": grad_commuting,
                "logit_scale_true": float(
                    (1.0 + F.softplus(model_true.logit_scale_raw)).item()
                ),
                "heldout_true_bpc": last_true,
                "heldout_shuffled_bpc": last_shuffle,
                "heldout_commuting_bpc": last_commuting,
                "gain_vs_shuffled": gain_shuffle,
                "gain_vs_commuting": gain_commuting,
                "excess_vs_shuffled": excess_shuffle,
                "excess_vs_commuting": excess_commuting,
                "elapsed_sec": elapsed,
            }
            history.append(point)
            print(
                f"[BPC {step:5d}] train T={point['train_true_bpc']:.4f} "
                f"S={point['train_shuffled_bpc']:.4f} C={point['train_commuting_bpc']:.4f} "
                f"| heldout T={last_true:.4f} S={last_shuffle:.4f} C={last_commuting:.4f} "
                f"| excess S={excess_shuffle:+.4f} C={excess_commuting:+.4f} "
                f"| grad T={grad_true:.2g} S={grad_shuffle:.2g} C={grad_commuting:.2g} "
                f"scale={point['logit_scale_true']:.2f} "
                f"elapsed={elapsed:.1f}s"
            )

    prompts = ["오늘 연구실에서 우리는", "인공지능이 긴 문맥을 기억하려면"]
    generations = []
    for prompt in prompts:
        prompt_ids = [stoi.get(c, 0) for c in prompt]
        gen_true = decode(model_true.generate(prompt_ids, 100), itos)
        gen_shuffle = decode(model_shuffle.generate(prompt_ids, 100), itos)
        gen_commuting = decode(model_commuting.generate(prompt_ids, 100), itos)
        generations.append(
            {
                "prompt": prompt,
                "true": gen_true,
                "shuffled": gen_shuffle,
                "commuting": gen_commuting,
            }
        )
        print(f"[GEN/T] {prompt}{gen_true}")
        print(f"[GEN/S] {prompt}{gen_shuffle}")
        print(f"[GEN/C] {prompt}{gen_commuting}")

    uniform_bpc = math.log2(len(itos))
    validity_threshold = uniform_bpc - args.validity_margin
    all_arms_trained = max(last_true, last_shuffle, last_commuting) <= validity_threshold
    final_gain_shuffle = last_shuffle - last_true
    final_gain_commuting = last_commuting - last_true
    excess_shuffle = final_gain_shuffle - initial_gain_shuffle
    excess_commuting = final_gain_commuting - initial_gain_commuting
    if not all_arms_trained:
        verdict = "INVALID_UNTRAINED"
    elif (
        final_gain_shuffle >= args.control_margin
        and final_gain_commuting >= args.control_margin
    ):
        verdict = "PARK_PENDING_101"
    else:
        verdict = "KILL"
    result = {
        "config": config,
        "initial": {
            "true_bpc": initial_true,
            "shuffled_bpc": initial_shuffle,
            "commuting_bpc": initial_commuting,
            "gain_vs_shuffled": initial_gain_shuffle,
            "gain_vs_commuting": initial_gain_commuting,
        },
        "history": history,
        "final": {
            "true_bpc": last_true,
            "shuffled_bpc": last_shuffle,
            "commuting_bpc": last_commuting,
            "gain_vs_shuffled": final_gain_shuffle,
            "gain_vs_commuting": final_gain_commuting,
            "excess_vs_shuffled": excess_shuffle,
            "excess_vs_commuting": excess_commuting,
            "verdict": verdict,
            "uniform_bpc": uniform_bpc,
            "validity_threshold": validity_threshold,
            "all_arms_trained": all_arms_trained,
        },
        "generations": generations,
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[FINAL] GLIM617_{verdict} T={last_true:.5f} S={last_shuffle:.5f} "
        f"C={last_commuting:.5f} | excess S={excess_shuffle:+.5f} "
        f"C={excess_commuting:+.5f} | uniform={uniform_bpc:.5f} "
        f"valid<{validity_threshold:.5f}"
    )
    print(f"[SAVE] {output.resolve()}")


if __name__ == "__main__":
    main()
