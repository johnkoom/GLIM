from __future__ import annotations

import json

import numpy as np

from GLIM4_A_SDTL_TVC_TRUE_100M import (
    build_cumulative,
    classify,
    decode_counts_batch,
    pack_u64,
)


def main() -> None:
    rng = np.random.default_rng(418812)
    cases = 0
    rows = 0
    for size in (1, 2, 63, 64, 65, 511, 512, 513, 2049):
        for _ in range(12):
            classes = rng.integers(0, 4, size=size, dtype=np.uint8)
            zero = np.empty(size, dtype=np.uint32)
            one = np.empty(size, dtype=np.uint32)
            for index, cls in enumerate(classes):
                if cls == 0:
                    zero[index], one[index] = rng.integers(0, 16, size=2)
                elif cls == 1:
                    zero[index], one[index] = rng.integers(0, 256, size=2)
                    zero[index] = max(zero[index], 16)
                elif cls == 2:
                    zero[index], one[index] = rng.integers(0, 65536, size=2)
                    zero[index] = max(zero[index], 256)
                else:
                    zero[index], one[index] = rng.integers(0, 1_000_000, size=2)
                    zero[index] = max(zero[index], 65536)
            tags = classify(zero, one)
            if not np.array_equal(tags, classes):
                raise AssertionError("classification mismatch")
            c0 = ((zero[tags == 0] << 4) | one[tags == 0]).astype(np.uint8)
            c1z = zero[tags == 1].astype(np.uint8)
            c1o = one[tags == 1].astype(np.uint8)
            c2z = zero[tags == 2].astype(np.uint16)
            c2o = one[tags == 2].astype(np.uint16)
            c3z = zero[tags == 3]
            c3o = one[tags == 3]
            args = (
                pack_u64(tags & 1),
                pack_u64((tags >> 1) & 1),
                build_cumulative(tags),
                c0, c1z, c1o, c2z, c2o, c3z, c3o,
            )
            order = rng.permutation(size).astype(np.int64)
            got_zero, got_one = decode_counts_batch(order, *args)
            if not np.array_equal(got_zero, zero[order]) or not np.array_equal(got_one, one[order]):
                raise AssertionError("random-order decode mismatch")
            absent_zero, absent_one = decode_counts_batch(np.asarray([-1], dtype=np.int64), *args)
            if int(absent_zero[0]) != 0 or int(absent_one[0]) != 0:
                raise AssertionError("absent decode mismatch")
            cases += 1
            rows += size
    print(json.dumps({"verdict": "PASS_TVC_RANK_SELFTEST", "cases": cases, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
