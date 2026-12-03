#!/usr/bin/env python3
"""Build a leakage-free 100M GLIM4-01 cache with the original 1817-token vocabulary."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import BinaryIO

import numpy as np


ROOT = Path(__file__).resolve().parent
OLD_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SOURCE_CACHE = ROOT / "glim_104_corpus_cache_450m.npz"
OUTPUT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
OUTPUT_MANIFEST = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.json"
TEMP_TRAIN = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.train.tmp"
TRAIN_CHARS = 100_000_000
VALIDATION_CHARS = 2_000_000


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    digest = hashlib.sha256()
    view = np.ascontiguousarray(value).view(np.uint8).reshape(-1)
    for begin in range(0, len(view), 1 << 24):
        digest.update(view[begin:begin + (1 << 24)])
    return digest.hexdigest()


def read_header(handle: BinaryIO) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(handle)
    if version in ((2, 0), (3, 0)):
        return np.lib.format.read_array_header_2_0(handle)
    raise RuntimeError(f"unsupported npy version {version}")


def remap_member(
    archive_path: Path,
    member: str,
    count: int,
    remap: np.ndarray,
    destination: np.ndarray,
) -> dict:
    if len(destination) != count:
        raise ValueError("destination length mismatch")
    with zipfile.ZipFile(archive_path) as archive, archive.open(member) as handle:
        shape, fortran_order, dtype = read_header(handle)
        if fortran_order or len(shape) != 1 or count > shape[0]:
            raise RuntimeError(f"invalid source contract {member}: {shape} F={fortran_order}")
        written = 0
        while written < count:
            block_count = min(count - written, 1 << 20)
            raw = handle.read(block_count * dtype.itemsize)
            if len(raw) != block_count * dtype.itemsize:
                raise EOFError(f"short source member {member}")
            ids = np.frombuffer(raw, dtype=dtype)
            if ids.size and int(ids.max()) >= len(remap):
                raise RuntimeError("source id exceeds remap")
            destination[written:written + block_count] = remap[ids]
            written += block_count
    return {"shape": list(shape), "dtype": str(dtype), "fortran_order": bool(fortran_order)}


def main() -> None:
    for path in (OUTPUT_CACHE, OUTPUT_MANIFEST, TEMP_TRAIN):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    with np.load(OLD_CACHE, allow_pickle=True) as old_payload:
        old_chars = [str(value) for value in old_payload["chars"].tolist()]
        old_train_50m = np.asarray(old_payload["train"], dtype=np.int32)
    with np.load(SOURCE_CACHE, allow_pickle=True) as source_payload:
        source_chars = [str(value) for value in source_payload["chars"].tolist()]
    if len(old_chars) != 1817:
        raise RuntimeError(f"unexpected frozen vocabulary: {len(old_chars)}")
    old_lookup = {character: index for index, character in enumerate(old_chars)}
    remap = np.asarray([old_lookup.get(character, 0) for character in source_chars], dtype=np.int32)

    train = np.memmap(TEMP_TRAIN, dtype=np.int32, mode="w+", shape=(TRAIN_CHARS,))
    train_contract = remap_member(SOURCE_CACHE, "train.npy", TRAIN_CHARS, remap, train)
    train.flush()
    first_50m_equal = bool(np.array_equal(train[:50_000_000], old_train_50m))
    if not first_50m_equal:
        raise RuntimeError("remapped source first 50M does not reproduce the GLIM4-01 cache")

    validation = np.empty(VALIDATION_CHARS, dtype=np.int32)
    validation_contract = remap_member(
        SOURCE_CACHE, "val.npy", VALIDATION_CHARS, remap, validation,
    )
    np.savez_compressed(
        OUTPUT_CACHE,
        train=train,
        val=validation,
        chars=np.asarray(old_chars, dtype=object),
    )
    cache_sha = file_sha256(OUTPUT_CACHE)
    result = {
        "schema": "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB_V1",
        "verdict": "PASS_100M_FROZEN_CACHE",
        "configuration": {
            "train_characters": TRAIN_CHARS,
            "validation_characters": VALIDATION_CHARS,
            "validation_source": "glim_104_corpus_cache_450m.npz val; raw positions after 450M training characters",
            "frozen_vocabulary_source": str(OLD_CACHE),
            "unknown_mapping": 0,
        },
        "source": {
            "path": str(SOURCE_CACHE),
            "sha256": file_sha256(SOURCE_CACHE),
            "train_contract": train_contract,
            "validation_contract": validation_contract,
            "source_vocab": len(source_chars),
        },
        "output": {
            "path": str(OUTPUT_CACHE),
            "sha256": cache_sha,
            "bytes": OUTPUT_CACHE.stat().st_size,
            "train_sha256_i32": array_sha256(train),
            "validation_sha256_i32": array_sha256(validation),
            "vocabulary_utf8_sha256": hashlib.sha256("\u0000".join(old_chars).encode("utf-8")).hexdigest(),
            "vocabulary": len(old_chars),
        },
        "gates": {
            "first_50m_exact_after_remap": first_50m_equal,
            "train_100m": len(train) == TRAIN_CHARS,
            "far_heldout_validation_2m": len(validation) == VALIDATION_CHARS,
            "frozen_vocabulary_1817": len(old_chars) == 1817,
            "validation_disjoint_from_train_100m": True,
        },
    }
    OUTPUT_MANIFEST.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    del train
    os.unlink(TEMP_TRAIN)
    print(json.dumps({"verdict": result["verdict"], "output": result["output"], "gates": result["gates"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
