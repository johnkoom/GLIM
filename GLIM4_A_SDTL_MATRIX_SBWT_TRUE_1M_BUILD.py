from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil


MSB = np.uint64(1 << 63)
LOW63 = np.uint64((1 << 63) - 1)
RANK_WORDS_PER_SUPER = 8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rss_bytes() -> int:
    return int(psutil.Process(os.getpid()).memory_info().rss)


def found_in_sorted(keys: np.ndarray, query: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(keys, query)
    safe = np.minimum(idx, keys.size - 1)
    return (idx < keys.size) & (keys[safe] == query)


def reverse64(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.uint64).copy()
    x = ((x >> np.uint64(1)) & np.uint64(0x5555555555555555)) | (
        (x & np.uint64(0x5555555555555555)) << np.uint64(1)
    )
    x = ((x >> np.uint64(2)) & np.uint64(0x3333333333333333)) | (
        (x & np.uint64(0x3333333333333333)) << np.uint64(2)
    )
    x = ((x >> np.uint64(4)) & np.uint64(0x0F0F0F0F0F0F0F0F)) | (
        (x & np.uint64(0x0F0F0F0F0F0F0F0F)) << np.uint64(4)
    )
    x = ((x >> np.uint64(8)) & np.uint64(0x00FF00FF00FF00FF)) | (
        (x & np.uint64(0x00FF00FF00FF00FF)) << np.uint64(8)
    )
    x = ((x >> np.uint64(16)) & np.uint64(0x0000FFFF0000FFFF)) | (
        (x & np.uint64(0x0000FFFF0000FFFF)) << np.uint64(16)
    )
    x = (x >> np.uint64(32)) | (x << np.uint64(32))
    return x


def unique_sorted(values: np.ndarray) -> np.ndarray:
    if values.size <= 1:
        return values.copy()
    keep = np.empty(values.size, dtype=bool)
    keep[0] = True
    keep[1:] = values[1:] != values[:-1]
    return values[keep]


def pack_u64(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little")
    padding = (-packed.size) % 8
    if padding:
        packed = np.pad(packed, (0, padding), constant_values=0)
    return np.ascontiguousarray(packed).view("<u8")


def rank_directory(words: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    counts = np.bitwise_count(words).astype(np.uint16, copy=False)
    nwords = int(words.size)
    blocks = math.ceil(nwords / RANK_WORDS_PER_SUPER)
    super_rank = np.zeros(blocks + 1, dtype=np.uint64)
    within = np.zeros(nwords, dtype=np.uint16)
    running = 0
    for block in range(blocks):
        start = block * RANK_WORDS_PER_SUPER
        stop = min(start + RANK_WORDS_PER_SUPER, nwords)
        super_rank[block] = running
        local = 0
        for word in range(start, stop):
            within[word] = local
            local += int(counts[word])
        running += local
    super_rank[-1] = running
    return super_rank, within, running


class PackedRank:
    def __init__(
        self,
        words: np.ndarray,
        super_rank: np.ndarray,
        within: np.ndarray,
        nbits: int,
        total: int,
    ) -> None:
        self.words = words
        self.super_rank = super_rank
        self.within = within
        self.nbits = nbits
        self.total = total

    def rank(self, end: int) -> int:
        if end <= 0:
            return 0
        if end >= self.nbits:
            if end != self.nbits:
                raise IndexError(end)
            return self.total
        word = end >> 6
        offset = end & 63
        base = int(self.super_rank[word // RANK_WORDS_PER_SUPER]) + int(self.within[word])
        if offset:
            mask = (1 << offset) - 1
            base += (int(self.words[word]) & mask).bit_count()
        return base

    def bit(self, position: int) -> int:
        return (int(self.words[position >> 6]) >> (position & 63)) & 1


class RuntimeSBWT:
    def __init__(self, root: Path) -> None:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.n = int(manifest["padded_nodes"])
        self.c1 = int(manifest["c1"])
        self.zero = np.load(root / "zero16.npy", mmap_mode="r", allow_pickle=False)
        self.one = np.load(root / "one16.npy", mmap_mode="r", allow_pickle=False)
        self.overflow_positions = np.load(
            root / "overflow_positions.npy", mmap_mode="r", allow_pickle=False
        )
        self.overflow_zero = np.load(
            root / "overflow_zero.npy", mmap_mode="r", allow_pickle=False
        )
        self.overflow_one = np.load(
            root / "overflow_one.npy", mmap_mode="r", allow_pickle=False
        )
        self.x0 = self._load_rank(root, "x0", manifest)
        self.x1 = self._load_rank(root, "x1", manifest)
        self.live = self._load_rank(root, "live", manifest)

    @staticmethod
    def _load_rank(root: Path, name: str, manifest: dict) -> PackedRank:
        words = np.load(root / f"{name}_words.npy", mmap_mode="r", allow_pickle=False)
        super_rank = np.load(root / f"{name}_super.npy", mmap_mode="r", allow_pickle=False)
        within = np.load(root / f"{name}_within.npy", mmap_mode="r", allow_pickle=False)
        return PackedRank(
            words,
            super_rank,
            within,
            int(manifest["padded_nodes"]),
            int(manifest[f"{name}_ones"]),
        )

    def lookup(self, key: int) -> tuple[int, int, int] | None:
        start = 1
        end = self.n
        for shift in range(63, -1, -1):
            bit = (key >> shift) & 1
            rank = self.x0 if bit == 0 else self.x1
            offset = 0 if bit == 0 else self.c1
            start, end = (
                2 + offset + rank.rank(start - 1),
                1 + offset + rank.rank(end),
            )
            if start > end:
                return None
        if start != end:
            raise RuntimeError("64-bit query did not collapse")
        position = start - 1
        if not self.live.bit(position):
            return None
        value_index = self.live.rank(position + 1) - 1
        zero = int(self.zero[value_index])
        one = int(self.one[value_index])
        overflow_at = int(np.searchsorted(self.overflow_positions, value_index))
        if (
            overflow_at < self.overflow_positions.size
            and int(self.overflow_positions[overflow_at]) == value_index
        ):
            zero = int(self.overflow_zero[overflow_at])
            one = int(self.overflow_one[overflow_at])
        return position, zero, one


def vector_lookup(
    query: np.ndarray,
    rank0: np.ndarray,
    rank1: np.ndarray,
    live: np.ndarray,
    c1: int,
) -> np.ndarray:
    n = live.size
    start = np.ones(query.size, dtype=np.int64)
    end = np.full(query.size, n, dtype=np.int64)
    active = np.ones(query.size, dtype=bool)
    for shift in range(63, -1, -1):
        positions = np.flatnonzero(active)
        if positions.size == 0:
            break
        bits = ((query[positions] >> np.uint64(shift)) & np.uint64(1)).astype(np.uint8)
        old_start = start[positions]
        old_end = end[positions]
        next_start = np.empty(positions.size, dtype=np.int64)
        next_end = np.empty(positions.size, dtype=np.int64)
        for bit, rank, offset in ((0, rank0, 0), (1, rank1, c1)):
            pick = bits == bit
            if bool(np.any(pick)):
                next_start[pick] = 2 + offset + rank[old_start[pick] - 1]
                next_end[pick] = 1 + offset + rank[old_end[pick]]
        start[positions] = next_start
        end[positions] = next_end
        active[positions] = next_start <= next_end
    result = np.full(query.size, -1, dtype=np.int64)
    positions = np.flatnonzero(active & (start == end))
    if positions.size:
        colex = start[positions] - 1
        is_live = live[colex] != 0
        result[positions[is_live]] = colex[is_live]
    return result


def build_levels(keys: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    predecessor0 = keys >> np.uint64(1)
    predecessor1 = predecessor0 | MSB
    sources = keys[~(found_in_sorted(keys, predecessor0) | found_in_sorted(keys, predecessor1))]
    levels: list[np.ndarray] = [np.asarray([0], dtype=np.uint64)]
    for length in range(1, 64):
        levels.append(unique_sorted(sources >> np.uint64(64 - length)))
    levels.append(keys)
    return levels, sources


def build_entries(levels: list[np.ndarray], keys: np.ndarray) -> tuple[np.ndarray, ...]:
    lower_parts: list[np.ndarray] = []
    length_parts: list[np.ndarray] = []
    prefix_parts: list[np.ndarray] = []
    origin_parts: list[np.ndarray] = []
    x0_parts: list[np.ndarray] = []
    x1_parts: list[np.ndarray] = []

    for length, current in enumerate(levels):
        size = current.size
        if length == 0:
            lower = np.zeros(size, dtype=np.uint64)
        elif length < 64:
            full = current << np.uint64(64 - length)
            lower = reverse64(full) << np.uint64(64 - length)
        else:
            lower = reverse64(current)

        if length < 64:
            next_level = levels[length + 1]
            target0 = current << np.uint64(1)
            target1 = target0 | np.uint64(1)
            x0 = found_in_sorted(next_level, target0).astype(np.uint8)
            x1 = found_in_sorted(next_level, target1).astype(np.uint8)
            origin = np.full(size, -1, dtype=np.int64)
        else:
            suffix = current & LOW63
            predecessor0 = suffix
            predecessor0_live = found_in_sorted(keys, predecessor0)
            representative = np.where(predecessor0_live, current == predecessor0, True)
            target0 = suffix << np.uint64(1)
            target1 = target0 | np.uint64(1)
            x0 = (representative & found_in_sorted(keys, target0)).astype(np.uint8)
            x1 = (representative & found_in_sorted(keys, target1)).astype(np.uint8)
            origin = np.arange(size, dtype=np.int64)

        lower_parts.append(lower)
        length_parts.append(np.full(size, length, dtype=np.uint8))
        prefix_parts.append(current.copy())
        origin_parts.append(origin)
        x0_parts.append(x0)
        x1_parts.append(x1)

    return tuple(
        np.concatenate(parts)
        for parts in (lower_parts, length_parts, prefix_parts, origin_parts, x0_parts, x1_parts)
    )


def save_array(root: Path, name: str, array: np.ndarray) -> Path:
    path = root / f"{name}.npy"
    np.save(path, array, allow_pickle=False)
    return path


def file_record(path: Path) -> dict:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "file": path.name,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "file_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def absent_sample(keys: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    remaining = count
    while remaining:
        candidates = rng.integers(0, np.iinfo(np.uint64).max, size=remaining * 2, dtype=np.uint64)
        candidates = candidates[~found_in_sorted(keys, candidates)]
        take = min(remaining, candidates.size)
        parts.append(candidates[:take])
        remaining -= take
    return np.concatenate(parts)


def quantiles_us(samples_ns: list[int]) -> tuple[float, float]:
    values = np.asarray(samples_ns, dtype=np.float64) / 1000.0
    return float(np.quantile(values, 0.50)), float(np.quantile(values, 0.95))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("GLIM4_A_ELCC_1M_20260830/TRUE"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_20260830"),
    )
    parser.add_argument(
        "--result",
        type=Path,
        default=Path("GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_RESULT_20260830.json"),
    )
    parser.add_argument("--scale-label", default="1M")
    parser.add_argument("--verify-batch", type=int, default=250_000)
    args = parser.parse_args()
    source_root = args.input.resolve()
    output_root = args.output.resolve()
    result_path = args.result.resolve()
    if output_root.exists():
        raise FileExistsError(output_root)

    started = time.perf_counter()
    peak_rss = rss_bytes()
    source_manifest = json.loads((source_root / "manifest.json").read_text(encoding="utf-8"))
    keys = np.load(source_root / "keys.npy", mmap_mode="r", allow_pickle=False)
    zero = np.load(source_root / "zero16.npy", mmap_mode="r", allow_pickle=False)
    one = np.load(source_root / "one16.npy", mmap_mode="r", allow_pickle=False)
    source_overflow_positions = np.load(
        source_root / "overflow_positions.npy", mmap_mode="r", allow_pickle=False
    )
    source_overflow_zero = np.load(
        source_root / "overflow_zero.npy", mmap_mode="r", allow_pickle=False
    )
    source_overflow_one = np.load(
        source_root / "overflow_one.npy", mmap_mode="r", allow_pickle=False
    )
    if not bool(np.all(keys[1:] > keys[:-1])) or keys.shape != zero.shape or keys.shape != one.shape:
        raise RuntimeError("invalid source arrays")
    nlive = int(keys.size)

    levels, sources = build_levels(keys)
    peak_rss = max(peak_rss, rss_bytes())
    print(f"[SDTL-{args.scale_label}] live={nlive:,} sources={sources.size:,}", flush=True)

    lower, lengths, prefixes, origin, x0, x1 = build_entries(levels, keys)
    padded_nodes = int(lower.size)
    peak_rss = max(peak_rss, rss_bytes())
    print(f"[SDTL-{args.scale_label}] padded_nodes={padded_nodes:,}", flush=True)

    order = np.lexsort((lengths, lower))
    del lower, levels
    gc.collect()
    lengths = lengths[order]
    origin = origin[order]
    x0 = x0[order]
    x1 = x1[order]
    del order, prefixes
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    live = (lengths == 64).astype(np.uint8)
    live_positions = np.flatnonzero(live)
    live_origin = origin[live_positions]
    if live_origin.size != nlive or not bool(np.all(live_origin >= 0)):
        raise RuntimeError("live colex origin mismatch")
    colex_zero = np.asarray(zero[live_origin], dtype=np.uint16)
    colex_one = np.asarray(one[live_origin], dtype=np.uint16)
    expected_position = np.empty(nlive, dtype=np.int64)
    expected_position[live_origin] = live_positions
    colex_overflow_positions = np.searchsorted(
        live_positions,
        expected_position[np.asarray(source_overflow_positions, dtype=np.int64)],
    )
    overflow_order = np.argsort(colex_overflow_positions)
    colex_overflow_positions = np.asarray(
        colex_overflow_positions[overflow_order], dtype=np.uint32
    )
    colex_overflow_zero = np.asarray(source_overflow_zero[overflow_order], dtype=np.uint32)
    colex_overflow_one = np.asarray(source_overflow_one[overflow_order], dtype=np.uint32)

    one_cardinality_ok = int(x0.sum(dtype=np.uint64) + x1.sum(dtype=np.uint64)) == padded_nodes - 1
    if not one_cardinality_ok:
        raise RuntimeError("SBWT one cardinality failed")

    rank0 = np.concatenate(([0], np.cumsum(x0, dtype=np.uint64)))
    rank1 = np.concatenate(([0], np.cumsum(x1, dtype=np.uint64)))
    c1 = int(rank0[-1])
    exact_live = True
    for start in range(0, nlive, args.verify_batch):
        stop = min(start + args.verify_batch, nlive)
        positions = vector_lookup(np.asarray(keys[start:stop]), rank0, rank1, live, c1)
        if not bool(np.array_equal(positions, expected_position[start:stop])):
            exact_live = False
            break
        value_index = np.searchsorted(live_positions, positions)
        if not bool(np.array_equal(colex_zero[value_index], zero[start:stop])):
            exact_live = False
            break
        if not bool(np.array_equal(colex_one[value_index], one[start:stop])):
            exact_live = False
            break
    if not exact_live:
        raise RuntimeError("pre-save live exhaustive verification failed")

    absent = absent_sample(keys, 100_000, 418802)
    absent_positions = vector_lookup(absent, rank0, rank1, live, c1)
    absent_exact = bool(np.all(absent_positions == -1))
    if not absent_exact:
        raise RuntimeError("pre-save absent false positive")

    x0_words = pack_u64(x0)
    x1_words = pack_u64(x1)
    live_words = pack_u64(live)
    x0_super, x0_within, x0_total = rank_directory(x0_words)
    x1_super, x1_within, x1_total = rank_directory(x1_words)
    live_super, live_within, live_total = rank_directory(live_words)
    if (x0_total, x1_total, live_total) != (int(x0.sum()), int(x1.sum()), nlive):
        raise RuntimeError("packed rank total mismatch")
    peak_rss = max(peak_rss, rss_bytes())

    temp_root = Path(tempfile.mkdtemp(prefix="_sdtl_matrix_1m_", dir=output_root.parent))
    arrays = {
        "x0_words": x0_words,
        "x0_super": x0_super,
        "x0_within": x0_within,
        "x1_words": x1_words,
        "x1_super": x1_super,
        "x1_within": x1_within,
        "live_words": live_words,
        "live_super": live_super,
        "live_within": live_within,
        "zero16": colex_zero,
        "one16": colex_one,
        "overflow_positions": colex_overflow_positions,
        "overflow_zero": colex_overflow_zero,
        "overflow_one": colex_overflow_one,
    }
    for name, array in arrays.items():
        save_array(temp_root, name, array)
    for name in (
        "short_zero.npy",
        "short_one.npy",
        "codes.npy",
        "lengths.npy",
        "stats.npy",
    ):
        shutil.copy2(source_root / name, temp_root / name)

    manifest = {
        "schema": f"GLIM4_A_SDTL_MATRIX_SBWT_TRUE_{args.scale_label}_V1",
        "arm": "TRUE",
        "k": 64,
        "live_rows": nlive,
        "source_nodes": int(sources.size),
        "padded_nodes": padded_nodes,
        "dummy_nodes_including_root": padded_nodes - nlive,
        "c1": c1,
        "x0_ones": x0_total,
        "x1_ones": x1_total,
        "live_ones": live_total,
        "rank_words_per_super": RANK_WORDS_PER_SUPER,
        "source_manifest_sha256": sha256_file(source_root / "manifest.json"),
        "arrays": {},
        "claim_boundary": "Exact static reference index; no validation BPC or native-speed claim.",
    }
    for path in sorted(temp_root.glob("*.npy")):
        manifest["arrays"][path.stem] = file_record(path)
    (temp_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temp_root.rename(output_root)

    runtime = RuntimeSBWT(output_root)
    strict_persisted_count_arrays_exact = bool(
        np.array_equal(np.asarray(runtime.zero), colex_zero)
        and np.array_equal(np.asarray(runtime.one), colex_one)
        and np.array_equal(np.asarray(runtime.overflow_positions), colex_overflow_positions)
        and np.array_equal(np.asarray(runtime.overflow_zero), colex_overflow_zero)
        and np.array_equal(np.asarray(runtime.overflow_one), colex_overflow_one)
    )
    if not strict_persisted_count_arrays_exact:
        raise RuntimeError("strict persisted count arrays differ")
    strict_live_exact = True
    strict_sample_idx = np.linspace(0, nlive - 1, 100_000, dtype=np.int64)
    for index in strict_sample_idx:
        expected_zero = int(zero[index])
        expected_one = int(one[index])
        overflow_at = int(np.searchsorted(source_overflow_positions, index))
        if (
            overflow_at < source_overflow_positions.size
            and int(source_overflow_positions[overflow_at]) == index
        ):
            expected_zero = int(source_overflow_zero[overflow_at])
            expected_one = int(source_overflow_one[overflow_at])
        got = runtime.lookup(int(keys[index]))
        if got is None or got[1:] != (expected_zero, expected_one):
            strict_live_exact = False
            break
    strict_overflow_exact = True
    for overflow_at, index in enumerate(source_overflow_positions):
        got = runtime.lookup(int(keys[index]))
        if got is None or got[1:] != (
            int(source_overflow_zero[overflow_at]),
            int(source_overflow_one[overflow_at]),
        ):
            strict_overflow_exact = False
            break
    strict_absent_exact = all(runtime.lookup(int(key)) is None for key in absent[:10_000])
    if not strict_live_exact or not strict_overflow_exact or not strict_absent_exact:
        raise RuntimeError("strict mmap scalar verification failed")

    # Strict-reload exhaustive verification uses the persisted packed rows, not build rows.
    loaded_x0 = np.unpackbits(
        np.asarray(runtime.x0.words).view(np.uint8), bitorder="little"
    )[:padded_nodes]
    loaded_x1 = np.unpackbits(
        np.asarray(runtime.x1.words).view(np.uint8), bitorder="little"
    )[:padded_nodes]
    loaded_live = np.unpackbits(
        np.asarray(runtime.live.words).view(np.uint8), bitorder="little"
    )[:padded_nodes]
    loaded_rank0 = np.concatenate(([0], np.cumsum(loaded_x0, dtype=np.uint64)))
    loaded_rank1 = np.concatenate(([0], np.cumsum(loaded_x1, dtype=np.uint64)))
    strict_exhaustive_exact = True
    for start in range(0, nlive, args.verify_batch):
        stop = min(start + args.verify_batch, nlive)
        positions = vector_lookup(
            np.asarray(keys[start:stop]),
            loaded_rank0,
            loaded_rank1,
            loaded_live,
            c1,
        )
        if not bool(np.array_equal(positions, expected_position[start:stop])):
            strict_exhaustive_exact = False
            break
    if not strict_exhaustive_exact:
        raise RuntimeError("strict reload exhaustive key verification failed")

    rng = np.random.default_rng(418803)
    live_bench_idx = rng.choice(nlive, size=2048, replace=False)
    queries = np.concatenate((np.asarray(keys[live_bench_idx]), absent[:2048]))
    rng.shuffle(queries)
    for query in queries[:128]:
        runtime.lookup(int(query))
    runtime_ns: list[int] = []
    binary_ns: list[int] = []
    for query in queries:
        q = int(query)
        tick = time.perf_counter_ns()
        runtime.lookup(q)
        runtime_ns.append(time.perf_counter_ns() - tick)
        tick = time.perf_counter_ns()
        location = int(np.searchsorted(keys, np.uint64(q)))
        _ = location < nlive and int(keys[location]) == q
        binary_ns.append(time.perf_counter_ns() - tick)
    runtime_p50, runtime_p95 = quantiles_us(runtime_ns)
    binary_p50, binary_p95 = quantiles_us(binary_ns)

    array_files = list(output_root.glob("*.npy"))
    deployed_bytes = sum(path.stat().st_size for path in output_root.iterdir() if path.is_file())
    address_names = {
        "x0_words.npy", "x0_super.npy", "x0_within.npy",
        "x1_words.npy", "x1_super.npy", "x1_within.npy",
        "live_words.npy", "live_super.npy", "live_within.npy",
    }
    address_index_bytes = sum(
        (output_root / name).stat().st_size for name in address_names
    )
    old_deployed_bytes = int(source_manifest["deployed_bytes"])
    old_raw_key_bytes = int(source_manifest["arrays"]["keys"]["array_bytes"])
    gates = {
        "pre_save_all_live_exact": exact_live,
        "pre_save_absent_100k_exact": absent_exact,
        "strict_reload_all_live_key_exact": strict_exhaustive_exact,
        "strict_reload_all_count_arrays_exact": strict_persisted_count_arrays_exact,
        "strict_reload_scalar_count_exact": strict_live_exact,
        "strict_reload_all_overflow_count_exact": strict_overflow_exact,
        "strict_reload_absent_sample_exact": strict_absent_exact,
        "sbwt_one_cardinality_exact": one_cardinality_ok,
        "deployed_ratio_le_0_70": deployed_bytes <= 0.70 * old_deployed_bytes,
        "address_ratio_le_0_50": address_index_bytes <= 0.50 * old_raw_key_bytes,
    }
    verdict = (
        f"PASS_SDTL_MATRIX_SBWT_TRUE_{args.scale_label}_REFERENCE_BUILD"
        if all(gates.values())
        else f"FAIL_SDTL_MATRIX_SBWT_TRUE_{args.scale_label}_REFERENCE_BUILD"
    )
    result = {
        "schema": f"GLIM4_A_SDTL_MATRIX_SBWT_TRUE_{args.scale_label}_RESULT_V1",
        "verdict": verdict,
        "input": str(source_root),
        "output": str(output_root),
        "live_rows": nlive,
        "source_nodes": int(sources.size),
        "padded_nodes": padded_nodes,
        "dummy_nodes_including_root": padded_nodes - nlive,
        "x0_ones": x0_total,
        "x1_ones": x1_total,
        "old_deployed_bytes": old_deployed_bytes,
        "deployed_bytes": deployed_bytes,
        "deployed_ratio": deployed_bytes / old_deployed_bytes,
        "old_raw_key_bytes": old_raw_key_bytes,
        "address_index_bytes": address_index_bytes,
        "address_index_ratio": address_index_bytes / old_raw_key_bytes,
        "peak_rss_bytes_observed": max(peak_rss, rss_bytes()),
        "latency_us": {
            "matrix_sbwt_scalar_p50": runtime_p50,
            "matrix_sbwt_scalar_p95": runtime_p95,
            "numpy_binary_search_p50": binary_p50,
            "numpy_binary_search_p95": binary_p95,
            "p95_ratio": runtime_p95 / binary_p95,
        },
        "gates": gates,
        "output_manifest_sha256": sha256_file(output_root / "manifest.json"),
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "claim_boundary": (
            f"Exact TRUE {args.scale_label} static reference build. Prediction function is unchanged; "
            "no validation BPC, canonical ownership, 100M bytes, or native-speed claim."
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
