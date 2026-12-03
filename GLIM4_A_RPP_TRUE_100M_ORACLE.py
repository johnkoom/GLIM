from __future__ import annotations

import argparse
import gc
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil

from GLIM4_A_DSRW_TRUE import run_counts
from GLIM4_A_DSW_TRUE_1M import sha256_file


ROWS_EXPECTED = 41_313_682
OLD_TVC_VALUE_BYTES = 65_357_247
OLD_COMBINED_BYTES = 105_325_805
FIXED_SDTL_ADDRESS_PREFIX_BYTES = OLD_COMBINED_BYTES - OLD_TVC_VALUE_BYTES
CHUNK = 1_000_000


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("GLIM4_A_ELCC_TRUE_100M_EXTERNAL_20260830/TRUE"),
    )
    parser.add_argument(
        "--result",
        type=Path,
        default=Path("GLIM4_A_RPP_TRUE_100M_ORACLE_RESULT_20260830.json"),
    )
    args = parser.parse_args()
    source = args.source.resolve()
    result_path = args.result.resolve()
    if result_path.exists():
        raise FileExistsError("refusing to overwrite result")

    started = time.perf_counter()
    peak_rss = rss_bytes()
    zero16 = np.load(source / "zero16.npy", mmap_mode="r", allow_pickle=False)
    one16 = np.load(source / "one16.npy", mmap_mode="r", allow_pickle=False)
    overflow_positions = np.load(source / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    overflow_zero = np.load(source / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    overflow_one = np.load(source / "overflow_one.npy", mmap_mode="r", allow_pickle=False)
    rows = int(zero16.size)
    if one16.size != rows:
        raise RuntimeError("zero/one row mismatch")

    temp = Path(tempfile.mkstemp(prefix="_rpp_pairs_", suffix=".u64", dir=result_path.parent)[1])
    try:
        pairs = np.memmap(temp, mode="w+", dtype=np.uint64, shape=(rows,))
        max_numerator = 0
        max_denominator = 0
        reduction_exact = True
        for start in range(0, rows, CHUNK):
            end = min(start + CHUNK, rows)
            zero = np.asarray(zero16[start:end], dtype=np.uint64)
            one = np.asarray(one16[start:end], dtype=np.uint64)
            left = int(np.searchsorted(overflow_positions, start))
            right = int(np.searchsorted(overflow_positions, end))
            if right > left:
                local = overflow_positions[left:right].astype(np.int64) - start
                zero[local] = overflow_zero[left:right]
                one[local] = overflow_one[left:right]
            numerator = 2 * one + 1
            denominator = 2 * (zero + one + 1)
            divisor = np.gcd(numerator, denominator)
            reduced_numerator = numerator // divisor
            reduced_denominator = denominator // divisor
            reduction_exact = reduction_exact and bool(
                np.all(reduced_numerator * divisor == numerator)
                and np.all(reduced_denominator * divisor == denominator)
                and np.all(np.gcd(reduced_numerator, reduced_denominator) == 1)
            )
            max_numerator = max(max_numerator, int(reduced_numerator.max(initial=0)))
            max_denominator = max(max_denominator, int(reduced_denominator.max(initial=0)))
            if max_numerator > np.iinfo(np.uint32).max or max_denominator > np.iinfo(np.uint32).max:
                raise OverflowError("reduced rational exceeds uint32")
            pairs[start:end] = (
                reduced_numerator.astype(np.uint64) << np.uint64(32)
            ) | reduced_denominator.astype(np.uint64)
            if start % 8_000_000 == 0:
                peak_rss = max(peak_rss, rss_bytes())
                print(f"[RPP] reduced {end:,}/{rows:,}", flush=True)
        pairs.flush()
        peak_rss = max(peak_rss, rss_bytes())

        pairs.sort(kind="quicksort")
        palette_pairs, frequencies = run_counts(pairs)
        pairs._mmap.close()
        del pairs
        gc.collect()
        peak_rss = max(peak_rss, rss_bytes())

        frequency_sum = int(frequencies.sum(dtype=np.uint64))
        order = np.argsort(frequencies, kind="stable")[::-1]
        ranked = frequencies[order].astype(np.uint64)
        palette_size = int(ranked.size)
        c0 = int(ranked[:16].sum(dtype=np.uint64))
        c1 = int(ranked[16:256].sum(dtype=np.uint64))
        c2 = int(ranked[256:65536].sum(dtype=np.uint64))
        c3 = int(ranked[65536:].sum(dtype=np.uint64))
        class_counts = [c0, c1, c2, c3]

        probabilities = ranked.astype(np.float64) / rows
        entropy_bits_per_row = float(-np.sum(probabilities * np.log2(probabilities)))
        entropy_total_bytes = int(math.ceil(rows * entropy_bits_per_row / 8.0))
        tag_bytes = 2 * math.ceil(rows / 64) * 8
        payload_bytes = math.ceil(c0 / 2) + c1 + 2 * c2 + 4 * c3
        cumulative_bytes = math.ceil(rows / 512) * 4 * 4
        palette_bytes = palette_size * 8
        container_allowance = 9 * 128 + 4096
        estimated_value_bytes = (
            tag_bytes + payload_bytes + cumulative_bytes + palette_bytes + container_allowance
        )
        estimated_combined_bytes = FIXED_SDTL_ADDRESS_PREFIX_BYTES + estimated_value_bytes
        reduction_vs_old = 1.0 - estimated_combined_bytes / OLD_COMBINED_BYTES
        top_coverage = {
            "top1": float(ranked[:1].sum(dtype=np.uint64) / rows),
            "top4": float(ranked[:4].sum(dtype=np.uint64) / rows),
            "top16": float(c0 / rows),
            "top256": float((c0 + c1) / rows),
            "top65536": float((c0 + c1 + c2) / rows),
        }
        elapsed = time.perf_counter() - started
        peak_rss = max(peak_rss, rss_bytes())
        gates = {
            "row_count_exact": rows == ROWS_EXPECTED,
            "frequency_conservation_exact": frequency_sum == rows,
            "rational_reduction_exact": reduction_exact,
            "uint32_fraction_components": (
                max_numerator <= np.iinfo(np.uint32).max
                and 0 < max_denominator <= np.iinfo(np.uint32).max
            ),
            "estimated_value_le_40m": estimated_value_bytes <= 40_000_000,
            "estimated_combined_le_80m": estimated_combined_bytes <= 80_000_000,
            "combined_reduction_ge_20pct": reduction_vs_old >= 0.20,
            "peak_rss_le_2gib": peak_rss <= 2 * (1 << 30),
            "elapsed_le_600s": elapsed <= 600.0,
        }
        verdict = "PASS_RPP_TRUE_100M_ORACLE" if all(gates.values()) else "KILL_RPP_TRUE_100M_ORACLE"
        result = {
            "schema": "GLIM4_A_RPP_TRUE_100M_ORACLE_RESULT_V1",
            "verdict": verdict,
            "source_manifest_sha256": sha256_file(source / "manifest.json"),
            "rows": rows,
            "palette_size": palette_size,
            "max_reduced_numerator": max_numerator,
            "max_reduced_denominator": max_denominator,
            "class_counts": class_counts,
            "top_coverage": top_coverage,
            "entropy_bits_per_row": entropy_bits_per_row,
            "entropy_total_bytes_lower_bound": entropy_total_bytes,
            "estimated_codec_bytes": {
                "tags": tag_bytes,
                "tier_payload": payload_bytes,
                "class_cumulative": cumulative_bytes,
                "palette": palette_bytes,
                "container_allowance": container_allowance,
                "value_total": estimated_value_bytes,
                "fixed_sdtl_address_prefix": FIXED_SDTL_ADDRESS_PREFIX_BYTES,
                "combined_total": estimated_combined_bytes,
                "old_actual_combined": OLD_COMBINED_BYTES,
                "reduction_vs_old_actual_combined": reduction_vs_old,
            },
            "peak_rss_bytes_observed": peak_rss,
            "elapsed_seconds": elapsed,
            "gates": gates,
            "claim_boundary": "Exact frozen KT-posterior palette oracle; no BPC, semantic, or canonical ownership claim.",
        }
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        gc.collect()
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
