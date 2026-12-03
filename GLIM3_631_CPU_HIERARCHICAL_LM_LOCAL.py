#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 631: GLIM64 CPU-oriented hierarchical LM output scout.

The body context is held fixed so the experiment isolates the output engine.
Dense softmax is compared with an exactly normalized two-stage softmax whose
first branch is the GLIM jong-payload length.  At autoregressive inference only
one leaf group is evaluated after the group decision.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_625_627_MATH_BRAIN_COMMON as common
import GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL as g628


EXPERIMENT = "GLIM3_631_GLIM64_CPU_HIERARCHICAL_LM_V1"
BASE_SEED = 631_001
LN2 = math.log(2.0)
JONG_LENGTH_SHIFT = 18  # frame bit positions 35:40 in a 58-bit MSB-first word
JONG_LENGTH_MASK = np.uint64(0x1F)
NON_HANGUL_GROUP = 31


def pack_frame_table(frame_table: torch.Tensor) -> np.ndarray:
    bits = frame_table.detach().round().to(torch.uint8).cpu().numpy().astype(np.uint64)
    weights = np.left_shift(np.uint64(1), np.arange(57, -1, -1, dtype=np.uint64))
    return (bits * weights).sum(axis=1, dtype=np.uint64)


def raw_jong_lengths(packed: np.ndarray, is_hangul: torch.Tensor) -> np.ndarray:
    result = ((packed >> np.uint64(JONG_LENGTH_SHIFT)) & JONG_LENGTH_MASK).astype(np.int64)
    result[~is_hangul.cpu().numpy()] = NON_HANGUL_GROUP
    return result


def contiguous_groups(raw: np.ndarray, registered_values: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    values = np.unique(raw) if registered_values is None else np.asarray(registered_values, dtype=np.int64)
    lookup = {int(value): index for index, value in enumerate(values.tolist())}
    groups = np.asarray([lookup[int(value)] for value in raw], dtype=np.int64)
    return groups, values


def group_audit(groups: np.ndarray) -> dict[str, Any]:
    counts = np.bincount(groups, minlength=int(groups.max()) + 1)
    return {
        "group_count": int(len(counts)),
        "sizes": counts.tolist(),
        "min_size": int(counts.min()),
        "max_size": int(counts.max()),
        "row_multiset_sha256": common.hashlib.sha256(np.sort(groups).tobytes()).hexdigest(),
    }


class DenseOutputHead(nn.Module):
    def __init__(self, hidden: int, rank: int, vocab: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden, rank, bias=False)
        self.norm = nn.LayerNorm(rank)
        self.output = nn.Linear(rank, vocab)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.norm(self.projection(states)))

    def nll(self, states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.output(self.encode(states)), targets, reduction="none")

    def greedy(self, states: torch.Tensor) -> torch.Tensor:
        return self.output(self.encode(states)).argmax(-1)


class HierarchicalOutputHead(nn.Module):
    def __init__(self, hidden: int, rank: int, vocab: int, group_of_token: np.ndarray) -> None:
        super().__init__()
        groups = torch.from_numpy(np.asarray(group_of_token, dtype=np.int64))
        if len(groups) != vocab:
            raise ValueError("group map and vocabulary size differ")
        self.vocab = vocab
        self.group_count = int(groups.max()) + 1
        self.projection = nn.Linear(hidden, rank, bias=False)
        self.norm = nn.LayerNorm(rank)
        self.group_output = nn.Linear(rank, self.group_count)
        self.leaf_weight = nn.Parameter(torch.empty(vocab, rank))
        self.leaf_bias = nn.Parameter(torch.zeros(vocab))
        nn.init.kaiming_uniform_(self.leaf_weight, a=math.sqrt(5.0))
        self.register_buffer("group_of_token", groups)
        local_index = torch.empty(vocab, dtype=torch.long)
        member_lists = []
        for group in range(self.group_count):
            members = torch.nonzero(groups == group, as_tuple=False).flatten()
            self.register_buffer(f"members_{group}", members)
            member_lists.append(members)
            local_index[members] = torch.arange(len(members))
        self.register_buffer("local_index", local_index)
        max_members = max(len(members) for members in member_lists)
        padded_members = torch.zeros(self.group_count, max_members, dtype=torch.long)
        padded_valid = torch.zeros(self.group_count, max_members, dtype=torch.bool)
        for group, members in enumerate(member_lists):
            padded_members[group, : len(members)] = members
            padded_valid[group, : len(members)] = True
        self.register_buffer("padded_members", padded_members)
        self.register_buffer("padded_valid", padded_valid)

    def members(self, group: int) -> torch.Tensor:
        return getattr(self, f"members_{group}")

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.norm(self.projection(states)))

    def nll_from_encoded(self, encoded: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        target_groups = self.group_of_token[targets]
        group_nll = F.cross_entropy(self.group_output(encoded), target_groups, reduction="none")
        positions = []
        values = []
        for group_tensor in torch.unique(target_groups):
            group = int(group_tensor)
            selected = torch.nonzero(target_groups == group, as_tuple=False).flatten()
            members = self.members(group)
            logits = encoded[selected] @ self.leaf_weight[members].T + self.leaf_bias[members]
            local_targets = self.local_index[targets[selected]]
            positions.append(selected)
            values.append(F.cross_entropy(logits, local_targets, reduction="none"))
        leaf_nll = torch.empty_like(group_nll).scatter(0, torch.cat(positions), torch.cat(values))
        return group_nll + leaf_nll

    def nll(self, states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.nll_from_encoded(self.encode(states), targets)

    def full_log_probs(self, states: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(states)
        group_log = F.log_softmax(self.group_output(encoded), dim=-1)
        output = encoded.new_full((len(encoded), self.vocab), -torch.inf)
        for group in range(self.group_count):
            members = self.members(group)
            leaf_logits = encoded @ self.leaf_weight[members].T + self.leaf_bias[members]
            output[:, members] = group_log[:, group : group + 1] + F.log_softmax(leaf_logits, dim=-1)
        return output

    def greedy(self, states: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(states)
        chosen_groups = self.group_output(encoded).argmax(-1)
        result = torch.empty(len(encoded), dtype=torch.long, device=encoded.device)
        for group_tensor in torch.unique(chosen_groups):
            group = int(group_tensor)
            selected = torch.nonzero(chosen_groups == group, as_tuple=False).flatten()
            members = self.members(group)
            leaf_logits = encoded[selected] @ self.leaf_weight[members].T + self.leaf_bias[members]
            result[selected] = members[leaf_logits.argmax(-1)]
        return result

    def greedy_padded(self, states: torch.Tensor) -> torch.Tensor:
        """Branch-free batch-1-friendly leaf selection for compiled CPU graphs."""
        encoded = self.encode(states)
        chosen_groups = self.group_output(encoded).argmax(-1)
        members = self.padded_members[chosen_groups]
        valid = self.padded_valid[chosen_groups]
        weights = self.leaf_weight[members]
        logits = torch.bmm(weights, encoded.unsqueeze(-1)).squeeze(-1) + self.leaf_bias[members]
        logits = logits.masked_fill(~valid, -torch.inf)
        local = logits.argmax(-1, keepdim=True)
        return members.gather(1, local).squeeze(1)


class DenseGreedyGraph(nn.Module):
    def __init__(self, head: DenseOutputHead) -> None:
        super().__init__()
        self.head = head

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.head.greedy(states)


class HierarchicalGreedyGraph(nn.Module):
    def __init__(self, head: HierarchicalOutputHead) -> None:
        super().__init__()
        self.head = head

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.head.greedy_padded(states)


class PrepackedHierarchicalGreedyGraph(nn.Module):
    """Inference export with group-contiguous padded leaf weights."""

    def __init__(self, head: HierarchicalOutputHead) -> None:
        super().__init__()
        self.projection = head.projection
        self.norm = head.norm
        self.group_output = head.group_output
        group_count, max_members = head.padded_members.shape
        rank = head.leaf_weight.shape[1]
        weight = head.leaf_weight.new_zeros(group_count, max_members, rank)
        bias = head.leaf_bias.new_zeros(group_count, max_members)
        tokens = head.padded_members.clone()
        valid = head.padded_valid.clone()
        with torch.no_grad():
            for group in range(group_count):
                count = int(valid[group].sum())
                members = tokens[group, :count]
                weight[group, :count] = head.leaf_weight[members]
                bias[group, :count] = head.leaf_bias[members]
        self.register_buffer("leaf_weight", weight.detach().contiguous())
        self.register_buffer("leaf_bias", bias.detach().contiguous())
        self.register_buffer("tokens", tokens)
        self.register_buffer("valid", valid)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        encoded = torch.tanh(self.norm(self.projection(states)))
        chosen = self.group_output(encoded).argmax(-1)
        weight = self.leaf_weight[chosen]
        logits = (weight * encoded.unsqueeze(1)).sum(-1) + self.leaf_bias[chosen]
        logits = logits.masked_fill(~self.valid[chosen], -torch.inf)
        local = logits.argmax(-1, keepdim=True)
        return self.tokens[chosen].gather(1, local).squeeze(1)


def copy_initialization(source: HierarchicalOutputHead, destination: HierarchicalOutputHead) -> None:
    common.copy_parameters(source, destination)


def initialize_dense_from_hierarchy(source: HierarchicalOutputHead, dense: DenseOutputHead) -> None:
    with torch.no_grad():
        dense.projection.weight.copy_(source.projection.weight)
        dense.norm.weight.copy_(source.norm.weight)
        dense.norm.bias.copy_(source.norm.bias)
        dense.output.weight.copy_(source.leaf_weight)
        dense.output.bias.copy_(source.leaf_bias)


def evaluate(cache, dense, true_head, shuffle_head, device, batch_windows: int) -> dict[str, Any]:
    names = ("body101", "dense", "true_jong", "shuffle_jong")
    token_parts: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    window_parts: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    correct = {name: 0 for name in names}
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        shape = cache.targets[sl].shape
        states = cache.states[sl].to(device=device, dtype=torch.float32).reshape(-1, cache.states.shape[-1])
        targets = cache.targets[sl].to(device=device).reshape(-1)
        body_logits = cache.logits[sl].to(device=device, dtype=torch.float32).reshape(-1, cache.logits.shape[-1])
        with torch.no_grad():
            losses = {
                "body101": F.cross_entropy(body_logits, targets, reduction="none"),
                "dense": dense.eval().nll(states, targets),
                "true_jong": true_head.eval().nll(states, targets),
                "shuffle_jong": shuffle_head.eval().nll(states, targets),
            }
            predictions = {
                "body101": body_logits.argmax(-1),
                "dense": dense.greedy(states),
                "true_jong": true_head.greedy(states),
                "shuffle_jong": shuffle_head.greedy(states),
            }
        for name in names:
            per = losses[name].reshape(shape).cpu()
            token_parts[name].append(per)
            window_parts[name].append(per.mean(dim=1))
            correct[name] += int(torch.count_nonzero(predictions[name] == targets))
    flat = {name: torch.cat(parts).reshape(-1) for name, parts in token_parts.items()}
    windows = {name: torch.cat(parts).double().numpy() / LN2 for name, parts in window_parts.items()}
    count = int(cache.targets.numel())
    bpc = {name: float(values.double().mean() / LN2) for name, values in flat.items()}
    return {
        "tokens": count,
        "bpc": bpc,
        "accuracy": {name: correct[name] / count for name in names},
        "gains": {
            "dense_minus_true": bpc["dense"] - bpc["true_jong"],
            "shuffle_minus_true": bpc["shuffle_jong"] - bpc["true_jong"],
        },
        "window_bpc": {name: value.tolist() for name, value in windows.items()},
    }


def train(cache, dense, true_head, shuffle_head, device, epochs, batch_windows, lr, seed) -> list[dict[str, Any]]:
    models = {"dense": dense, "true_jong": true_head, "shuffle_jong": shuffle_head}
    parameters = [parameter for model in models.values() for parameter in model.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1.0e-4)
    rng = np.random.default_rng(seed + 301)
    curve = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(cache.windows)
        sums = {name: 0.0 for name in models}
        seen = 0
        for left in range(0, cache.windows, batch_windows):
            indices = torch.from_numpy(order[left : left + batch_windows])
            states = cache.states[indices].to(device=device, dtype=torch.float32).reshape(-1, cache.states.shape[-1])
            targets = cache.targets[indices].to(device=device).reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            losses = {
                "dense": dense.train().nll(states, targets).mean(),
                "true_jong": true_head.train().nll(states, targets).mean(),
                "shuffle_jong": shuffle_head.train().nll(states, targets).mean(),
            }
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            active = int(targets.numel())
            for name, loss in losses.items():
                sums[name] += float(loss) * active
            seen += active
        row = {"epoch": epoch, "train_bpc": {name: sums[name] / seen / LN2 for name in models}}
        curve.append(row)
        print(
            f"[631-TRAIN {epoch}/{epochs}] dense={row['train_bpc']['dense']:.4f} "
            f"true={row['train_bpc']['true_jong']:.4f} shuffle={row['train_bpc']['shuffle_jong']:.4f}",
            flush=True,
        )
    return curve


def benchmark(call: Callable[[], Any], iterations: int, rounds: int = 7) -> dict[str, float]:
    with torch.inference_mode():
        for _ in range(30):
            call()
        timings = []
        for _ in range(rounds):
            started = time.perf_counter()
            for _ in range(iterations):
                call()
            timings.append((time.perf_counter() - started) / iterations)
    median = statistics.median(timings)
    return {
        "median_seconds_per_token": median,
        "median_microseconds_per_token": median * 1.0e6,
        "tokens_per_second": 1.0 / median,
        "round_seconds_per_token": timings,
    }


def cpu_benchmark(dense, hierarchy, states: torch.Tensor, threads: int, iterations: int) -> dict[str, Any]:
    torch.set_num_threads(threads)
    dense = dense.cpu().eval()
    hierarchy = hierarchy.cpu().eval()
    samples = states.reshape(-1, states.shape[-1])[:64].float().contiguous()
    cursor = {"dense": 0, "hier": 0}

    def dense_call():
        index = cursor["dense"] & 63
        cursor["dense"] += 1
        return dense.greedy(samples[index : index + 1])

    def hierarchy_call():
        index = cursor["hier"] & 63
        cursor["hier"] += 1
        return hierarchy.greedy(samples[index : index + 1])

    dense_result = benchmark(dense_call, iterations)
    hierarchy_result = benchmark(hierarchy_call, iterations)

    trace_input = samples[:1]
    dense_graph = torch.jit.trace(DenseGreedyGraph(dense).eval(), trace_input, check_trace=False)
    hierarchy_graph = torch.jit.trace(HierarchicalGreedyGraph(hierarchy).eval(), trace_input, check_trace=False)
    prepacked_module = PrepackedHierarchicalGreedyGraph(hierarchy).eval()
    prepacked_graph = torch.jit.trace(prepacked_module, trace_input, check_trace=False)
    graph_cursor = {"dense": 0, "hier": 0, "prepacked": 0}

    def dense_graph_call():
        index = graph_cursor["dense"] & 63
        graph_cursor["dense"] += 1
        return dense_graph(samples[index : index + 1])

    def hierarchy_graph_call():
        index = graph_cursor["hier"] & 63
        graph_cursor["hier"] += 1
        return hierarchy_graph(samples[index : index + 1])

    def prepacked_graph_call():
        index = graph_cursor["prepacked"] & 63
        graph_cursor["prepacked"] += 1
        return prepacked_graph(samples[index : index + 1])

    dense_graph_result = benchmark(dense_graph_call, iterations)
    hierarchy_graph_result = benchmark(hierarchy_graph_call, iterations)
    prepacked_graph_result = benchmark(prepacked_graph_call, iterations)
    return {
        "threads": threads,
        "batch": 1,
        "states_sampled": 64,
        "eager": {
            "dense": dense_result,
            "hierarchical_dynamic": hierarchy_result,
            "speedup": dense_result["median_seconds_per_token"] / hierarchy_result["median_seconds_per_token"],
        },
        "torchscript": {
            "dense": dense_graph_result,
            "hierarchical_padded": hierarchy_graph_result,
            "hierarchical_prepacked": prepacked_graph_result,
            "padded_speedup": dense_graph_result["median_seconds_per_token"] / hierarchy_graph_result["median_seconds_per_token"],
            "prepacked_speedup": dense_graph_result["median_seconds_per_token"] / prepacked_graph_result["median_seconds_per_token"],
            "prepacked_leaf_bytes": int(
                prepacked_module.leaf_weight.numel() * prepacked_module.leaf_weight.element_size()
                + prepacked_module.leaf_bias.numel() * prepacked_module.leaf_bias.element_size()
            ),
        },
    }


def packed_extract_benchmark(words: np.ndarray, iterations: int = 30) -> dict[str, Any]:
    if len(words) < 1_000_000:
        words = np.resize(words, 1_000_000)
    timings = []
    checksum = 0
    for _ in range(iterations):
        started = time.perf_counter()
        lengths = (words >> np.uint64(JONG_LENGTH_SHIFT)) & JONG_LENGTH_MASK
        timings.append(time.perf_counter() - started)
        checksum ^= int(lengths[0])
    median = statistics.median(timings)
    return {
        "words": int(len(words)),
        "median_seconds": median,
        "characters_per_second": len(words) / median,
        "nanoseconds_per_character": median * 1.0e9 / len(words),
        "checksum": checksum,
    }


def parameter_bytes(model: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    characters = ["<UNK>", "가", "각", "갃", "나", "낙", ".", ","]
    char2idx = {character: index for index, character in enumerate(characters)}
    frames = torch.stack(
        [torch.tensor(g628.glim.build_glim_frame(character), dtype=torch.float32) for character in characters]
    )
    mask = g628.hangul_mask(char2idx, len(characters))
    packed = pack_frame_table(frames)
    raw = raw_jong_lengths(packed, mask)
    groups, values = contiguous_groups(raw)
    extracted = []
    for index, character in enumerate(characters):
        words = g628.payload_words(frames[index], bool(mask[index]))
        expected = len(words[-1][1]) if bool(mask[index]) else NON_HANGUL_GROUP
        extracted.append(int(raw[index]) == expected)
    head = HierarchicalOutputHead(6, 4, len(characters), groups)
    states = torch.randn(5, 6)
    targets = torch.randint(0, len(characters), (5,))
    log_probs = head.full_log_probs(states)
    prepacked = PrepackedHierarchicalGreedyGraph(head).eval()
    probability_error = float((log_probs.exp().sum(-1) - 1.0).abs().max())
    nll_error = float((head.nll(states, targets) + log_probs[torch.arange(5), targets]).abs().max())
    head.nll(states, targets).mean().backward()
    result = {
        "packed_dtype": str(packed.dtype),
        "packed_max_bits": int(max(int(value).bit_length() for value in packed)),
        "jong_extract_all_equal": all(extracted),
        "registered_group_values": values.tolist(),
        "probability_sum_max_error": probability_error,
        "nll_identity_max_error": nll_error,
        "projection_gradient_max": float(head.projection.weight.grad.abs().max()),
        "greedy_in_range": bool(torch.all(head.greedy(states) < len(characters))),
        "padded_greedy_equal": bool(torch.equal(head.greedy(states), head.greedy_padded(states))),
        "prepacked_greedy_equal": bool(torch.equal(head.greedy(states), prepacked(states))),
    }
    result["passed"] = bool(
        result["packed_max_bits"] <= 58
        and result["jong_extract_all_equal"]
        and probability_error < 1.0e-6
        and nll_error < 1.0e-6
        and result["projection_gradient_max"] > 0.0
        and result["greedy_in_range"]
        and result["padded_greedy_equal"]
        and result["prepacked_greedy_equal"]
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_631_CPU_HIERARCHICAL_LM_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=64)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--cache-batch", type=int, default=4)
    parser.add_argument("--train-batch-windows", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--benchmark-iterations", type=int, default=500)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    audit = self_test()
    if not audit["passed"]:
        raise RuntimeError(f"self-test failed: {audit}")
    if args.self_test:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return

    seed = BASE_SEED
    started = time.time()
    data = common.prepare_arena(args, seed)
    output = Path(args.output).resolve()
    mask = g628.hangul_mask(data.char2idx, data.vocab)
    packed_true = pack_frame_table(data.frame_true)
    packed_shuffle = pack_frame_table(data.frame_shuffle)
    raw_true = raw_jong_lengths(packed_true, mask)
    true_groups, registered = contiguous_groups(raw_true)
    raw_shuffle = raw_jong_lengths(packed_shuffle, mask)
    shuffle_groups, _ = contiguous_groups(raw_shuffle, registered)
    if not np.array_equal(np.sort(true_groups), np.sort(shuffle_groups)):
        raise AssertionError("jong group shuffle changed group multiset")
    print(f"[631] gpu={torch.cuda.get_device_name(0)} groups={len(registered)} rank={args.rank}")
    print(f"[631] packed=uint64 group_multiset=PASS values={registered.tolist()}")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    true_head = HierarchicalOutputHead(hidden, args.rank, data.vocab, true_groups).to(data.device)
    shuffle_head = HierarchicalOutputHead(hidden, args.rank, data.vocab, shuffle_groups).to(data.device)
    copy_initialization(true_head, shuffle_head)
    dense = DenseOutputHead(hidden, args.rank, data.vocab).to(data.device)
    initialize_dense_from_hierarchy(true_head, dense)

    initial_cal = evaluate(data.cal, dense, true_head, shuffle_head, data.device, args.train_batch_windows)
    curve = train(
        data.train, dense, true_head, shuffle_head, data.device,
        args.epochs, args.train_batch_windows, args.lr, seed,
    )
    final_cal = evaluate(data.cal, dense, true_head, shuffle_head, data.device, args.train_batch_windows)
    test = evaluate(data.test, dense, true_head, shuffle_head, data.device, args.train_batch_windows)
    paired = {
        "dense_minus_true": common.bootstrap(test["window_bpc"]["dense"], test["window_bpc"]["true_jong"], seed + 501),
        "shuffle_minus_true": common.bootstrap(test["window_bpc"]["shuffle_jong"], test["window_bpc"]["true_jong"], seed + 502),
    }

    target_groups = true_groups[data.test.targets.numpy().reshape(-1)]
    group_sizes = np.bincount(true_groups, minlength=len(registered))
    weighted_leaf_size = float(group_sizes[target_groups].mean())
    dense_macs = hidden * args.rank + args.rank * data.vocab
    hierarchy_macs = hidden * args.rank + args.rank * len(registered) + args.rank * weighted_leaf_size
    cpu = cpu_benchmark(dense, true_head, data.test.states, args.cpu_threads, args.benchmark_iterations)
    packed_words = packed_true[data.test.previous.numpy().reshape(-1)]
    packed_benchmark = packed_extract_benchmark(packed_words)

    dense_params = sum(parameter.numel() for parameter in dense.parameters())
    hierarchy_params = sum(parameter.numel() for parameter in true_head.parameters())
    cpu_speedup = cpu["torchscript"]["prepacked_speedup"]
    verdict = (
        "GLIM3_631_CPU_HIERARCHY_PASS"
        if cpu_speedup > 1.0 and test["bpc"]["true_jong"] <= test["bpc"]["dense"] + 0.05
        else "GLIM3_631_CPU_HIERARCHY_TRADEOFF"
    )
    payload = {
        "experiment": EXPERIMENT,
        "question": "Can packed GLIM64 and jong-length hierarchical softmax reduce CPU output cost without destroying LM quality?",
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "rank": args.rank,
            "cpu_threads": args.cpu_threads,
            "group_values": registered.tolist(),
            "dense_parameters": dense_params,
            "hierarchical_parameters": hierarchy_params,
            "dense_parameter_bytes_fp32": parameter_bytes(dense),
            "hierarchical_parameter_bytes_fp32": parameter_bytes(true_head),
            "body_context": "frozen GLIM3-101 states; output-engine isolation",
            "packed_word": "one uint64 per GLIM58 character",
        },
        "self_test": audit,
        "group_audit": {
            "true": group_audit(true_groups),
            "shuffle": group_audit(shuffle_groups),
            "multiset_equal": bool(np.array_equal(np.sort(true_groups), np.sort(shuffle_groups))),
            "weighted_target_leaf_size": weighted_leaf_size,
        },
        "initial_calibration": initial_cal,
        "training_curve": curve,
        "final_calibration": final_cal,
        "test": test,
        "bootstrap": paired,
        "cpu_head_benchmark": cpu,
        "packed_length_extract_benchmark": packed_benchmark,
        "theoretical_macs_per_token": {
            "dense": dense_macs,
            "hierarchical_expected_teacher_forced": hierarchy_macs,
            "ratio_dense_over_hierarchical": dense_macs / hierarchy_macs,
            "note": "head projection plus output only; recurrent body excluded",
        },
        "elapsed_seconds": time.time() - started,
    }
    common.atomic_json(output, payload)
    bpc = test["bpc"]
    print(
        f"[631-BPC] body={bpc['body101']:.4f} dense={bpc['dense']:.4f} "
        f"true={bpc['true_jong']:.4f} shuffle={bpc['shuffle_jong']:.4f}"
    )
    print(
        f"[631-CPU/EAGER] dense={cpu['eager']['dense']['tokens_per_second']:.0f} tok/s "
        f"hier={cpu['eager']['hierarchical_dynamic']['tokens_per_second']:.0f} tok/s "
        f"speedup={cpu['eager']['speedup']:.2f}x"
    )
    print(
        f"[631-CPU/JIT] dense={cpu['torchscript']['dense']['tokens_per_second']:.0f} tok/s "
        f"hier={cpu['torchscript']['hierarchical_padded']['tokens_per_second']:.0f} tok/s "
        f"speedup={cpu['torchscript']['padded_speedup']:.2f}x"
    )
    print(
        f"[631-CPU/PACKED] dense={cpu['torchscript']['dense']['tokens_per_second']:.0f} tok/s "
        f"hier={cpu['torchscript']['hierarchical_prepacked']['tokens_per_second']:.0f} tok/s "
        f"speedup={cpu['torchscript']['prepacked_speedup']:.2f}x"
    )
    print(
        f"[631-PACK] {packed_benchmark['characters_per_second'] / 1.0e6:.1f}M chars/s "
        f"MAC-ratio={dense_macs / hierarchy_macs:.2f}x"
    )
    print(f"[631-FINAL] {verdict}")
    print(f"[631-SAVE] {output}")


if __name__ == "__main__":
    main()
