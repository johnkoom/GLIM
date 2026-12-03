#!/usr/bin/env python3
"""Stream-audit the 450M cache before extending GLIM4-01 to 100M."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import BinaryIO

import numpy as np


ROOT = Path(__file__).resolve().parent
OLD = ROOT / "glim_61_corpus_cache_50m.npz"
NEW = ROOT / "glim_104_corpus_cache_450m.npz"
OUTPUT = ROOT / "GLIM4_01_100M_CACHE_AUDIT.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_header(handle: BinaryIO) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(handle)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(handle)
    if version == (3, 0):
        return np.lib.format.read_array_header_2_0(handle)
    raise RuntimeError(f"unsupported npy version {version}")


def stream_canonical_i64(path: Path, member: str, elements: int) -> tuple[str, dict]:
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
        shape, fortran_order, dtype = read_header(handle)
        if fortran_order or len(shape) != 1 or elements > shape[0]:
            raise RuntimeError(f"invalid array contract {path.name}:{member} {shape} F={fortran_order}")
        remaining = elements
        while remaining:
            count = min(remaining, 1 << 20)
            raw = handle.read(count * dtype.itemsize)
            if len(raw) != count * dtype.itemsize:
                raise EOFError(f"short npy payload {path.name}:{member}")
            values = np.frombuffer(raw, dtype=dtype).astype(np.int64, copy=False)
            digest.update(np.ascontiguousarray(values).tobytes())
            remaining -= count
    return digest.hexdigest(), {
        "shape": list(shape),
        "dtype": str(dtype),
        "fortran_order": bool(fortran_order),
        "canonical_dtype": "int64",
        "hashed_elements": elements,
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    old_50_sha, old_train = stream_canonical_i64(OLD, "train.npy", 50_000_000)
    new_50_sha, new_train_50 = stream_canonical_i64(NEW, "train.npy", 50_000_000)
    new_100_sha, new_train_100 = stream_canonical_i64(NEW, "train.npy", 100_000_000)
    old_val_sha, old_val = stream_canonical_i64(OLD, "val.npy", 200_000)
    new_val_sha, new_val = stream_canonical_i64(NEW, "val.npy", 200_000)
    with np.load(OLD, allow_pickle=True) as old_payload, np.load(NEW, allow_pickle=True) as new_payload:
        old_chars = [str(value) for value in old_payload["chars"].tolist()]
        new_chars = [str(value) for value in new_payload["chars"].tolist()]
    gates = {
        "new_cache_has_100m": new_train_100["shape"][0] >= 100_000_000,
        "first_50m_values_exact": old_50_sha == new_50_sha,
        "validation_first_200k_values_exact": old_val_sha == new_val_sha,
        "vocabulary_exact": old_chars == new_chars,
        "vocabulary_size_1817": len(new_chars) == 1817,
    }
    result = {
        "schema": "GLIM4_01_100M_CACHE_AUDIT_V1",
        "verdict": "PASS_100M_CACHE_EXTENSION" if all(gates.values()) else "FAIL_100M_CACHE_EXTENSION",
        "old_cache": {"path": str(OLD), "sha256": file_sha256(OLD)},
        "new_cache": {"path": str(NEW), "sha256": file_sha256(NEW)},
        "train_first_50m": {
            "old_canonical_i64_sha256": old_50_sha,
            "new_canonical_i64_sha256": new_50_sha,
            "old_contract": old_train,
            "new_contract": new_train_50,
        },
        "train_first_100m": {
            "canonical_i64_sha256": new_100_sha,
            "contract": new_train_100,
        },
        "validation_first_200k": {
            "old_canonical_i64_sha256": old_val_sha,
            "new_canonical_i64_sha256": new_val_sha,
            "old_contract": old_val,
            "new_contract": new_val,
        },
        "vocabulary": {
            "old_size": len(old_chars),
            "new_size": len(new_chars),
            "old_utf8_sha256": hashlib.sha256("\u0000".join(old_chars).encode("utf-8")).hexdigest(),
            "new_utf8_sha256": hashlib.sha256("\u0000".join(new_chars).encode("utf-8")).hexdigest(),
        },
        "gates": gates,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": result["verdict"], "gates": gates}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
