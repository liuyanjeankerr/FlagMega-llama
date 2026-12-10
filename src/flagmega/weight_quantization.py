# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Weight-only int8 storage for the C++ cpu-worker/v1 route.

The IR, packing rules and k_major_n8_k16 addressing stay BF16. An int8
artifact changes only what the packed weight bytes contain, so one spelling
travels through the target, the module metadata, the rdata image and the C++
execution contract, and no BF16 artifact can be loaded with int8 weights.
"""

from __future__ import annotations

INT8_WEIGHT_QUANTIZATION = "int8"
WEIGHT_QUANTIZATIONS = ("bf16", INT8_WEIGHT_QUANTIZATION)


def validate_weight_quantization(value: object) -> None:
    if value is not None and value not in WEIGHT_QUANTIZATIONS:
        raise ValueError(
            f"weight_quantization must be one of {list(WEIGHT_QUANTIZATIONS)}."
        )


def uses_int8_weights(module) -> bool:
    return module.metadata.get("weight_quantization") == INT8_WEIGHT_QUANTIZATION


def packed_k_major_tiles(buffer) -> tuple[int, int] | None:
    """Return (k_groups, n_groups) when a buffer holds k_major_n8_k16 weights."""

    dtype = buffer.dtype
    lanes = tuple(getattr(dtype, "lanes", ()) or ())
    shape = tuple(
        int(getattr(dimension, "fixed_value", dimension)) for dimension in buffer.shape
    )
    if lanes == (8, 2, 8) and len(shape) == 2:
        k_groups, n_groups = shape
    elif not lanes and len(shape) == 4 and shape[2:] == (2, 64):
        k_groups, n_groups = shape[:2]
    else:
        return None
    return (k_groups, n_groups) if k_groups > 0 and n_groups > 0 else None


def int8_weight_buffers(module, buffers) -> tuple[object, ...]:
    """Packed k-major readonly buffers consumed by a TIR kernel call."""

    if not uses_int8_weights(module):
        return ()
    consumed = {
        value for node in module.nodes if node.op == "tir.call" for value in node.inputs
    }
    return tuple(
        buffer for buffer in buffers
        if buffer.id in consumed and buffer.storage == "rdata" and packed_k_major_tiles(buffer)
    )


def quantize_rows(weights):
    """Symmetric per-row int8: scale = max|row| / 127, round half to even."""

    import numpy as np

    rows = np.asarray(weights, dtype=np.float64)
    amplitude = np.abs(rows).max(axis=-1, keepdims=True)
    scale = (amplitude / 127.0).astype(np.float32)
    # A zero row keeps unit scale, so its factors are exactly zero.
    safe = np.where(scale > 0, scale, np.float32(1.0)).astype(np.float32)
    quantized = np.rint(rows / safe.astype(np.float64))
    return np.clip(quantized, -127, 127).astype(np.int8), scale.reshape(-1)


def encode_packed_weight_int8(
    raw: memoryview, k_groups: int, n_groups: int
) -> tuple[bytes, bytes]:
    """Encode a packed BF16 weight buffer as int8 tiles plus FP32 row scales.

    Tile scalar j is row `j // 16`, k `j % 16` in both layouts and the tile
    order is k-group major, so the logical rows are quantized and written back
    through the same permutation.
    """

    import numpy as np

    packed = np.frombuffer(raw, dtype="<u2").reshape(-1, 128)
    if packed.shape[0] != k_groups * n_groups:
        raise ValueError("Packed weight does not hold one tile per k-group and n-group.")
    # (k group, n group, row in tile, k in tile) -> (row, k).
    weights = (
        (packed.astype(np.uint32) << 16)
        .view(np.float32)
        .reshape(k_groups, n_groups, 8, 16)
        .transpose(1, 2, 0, 3)
        .reshape(8 * n_groups, 16 * k_groups)
    )
    quantized, scales = quantize_rows(weights)
    tiles = quantized.reshape(n_groups, 8, k_groups, 16).transpose(2, 0, 1, 3)
    return tiles.tobytes(), scales.astype("<f4").tobytes()


__all__ = [
    "INT8_WEIGHT_QUANTIZATION",
    "WEIGHT_QUANTIZATIONS",
    "encode_packed_weight_int8",
    "int8_weight_buffers",
    "packed_k_major_tiles",
    "quantize_rows",
    "uses_int8_weights",
    "validate_weight_quantization",
]
