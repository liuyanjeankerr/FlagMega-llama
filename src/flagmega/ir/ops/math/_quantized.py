# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Logical matrix width for native GGUF byte tensors."""

from flagmega.errors import IRSchemaError
from flagmega.ir.types import DType
from flagmega.ir.model import tensor_type

# Encoding -> (bytes, logical elements) of one GGML quantization block.
BLOCK_BYTES = {"IQ4_XS": 136, "Q4_K": 144, "Q4_0": 18, "Q4_1": 20, "Q5_0": 22, "Q6_K": 210, "Q8_0": 34}
BLOCK_ELEMENTS = {"IQ4_XS": 256, "Q4_K": 256, "Q4_0": 32, "Q4_1": 32, "Q5_0": 32, "Q6_K": 256, "Q8_0": 32}


def block_elements(encoding):
    return BLOCK_ELEMENTS[encoding]


def matrix_width(weight, encoding):
    if encoding is None:
        return weight.shape[1]
    if encoding not in BLOCK_BYTES or weight.dtype != DType.UINT8:
        raise IRSchemaError("Native GGUF weights require supported encoding and UINT8 storage.")
    width = weight.shape[1]
    block = BLOCK_BYTES[encoding]
    elements = block_elements(encoding)
    if not width.is_fixed or width.fixed_value % block:
        raise IRSchemaError(f"Native {encoding} rows must contain whole {elements}-element quantization blocks.")
    return tensor_type(DType.UINT8, (width.fixed_value // block * elements, )).shape[0]




def verify_native_scale_type(value, weight, scale, *, encoding, block_n, block_k, opname):
    """Native scale operands retain the logical FP8 schema, not its arithmetic."""
    if encoding is None:
        return
    k = matrix_width(weight, encoding)
    if not k.is_fixed or not weight.shape[0].is_fixed:
        raise IRSchemaError(f"{opname} native dimensions must be fixed.")
    expected = tensor_type(DType.FLOAT32, ((weight.shape[0].fixed_value + block_n - 1)//block_n,
                                         (k.fixed_value + block_k - 1)//block_k))
    if scale != expected or value.shape[-1] != k:
        raise IRSchemaError(f"{opname} native placeholder scales require logical-N/K FP32 shape {expected.shape}.")


def decode_native_rows(weight, encoding, *, logical_k=None):
    """Diagnostic Torch decoding of complete native GGML rows into FP32.

    Runtime/checkpoint storage remains native UINT8. Header scales are FP16
    widened to FP32; decoded weights never acquire a BF16 rounding boundary.
    """
    from flagmega.errors import EvaluationError
    from flagmega.ir.ops.math._block_scaled import _torch
    torch = _torch()
    block_bytes = BLOCK_BYTES.get(encoding)
    if (block_bytes is None or weight.dtype != torch.uint8 or weight.ndim != 2
            or weight.shape[1] % block_bytes):
        raise EvaluationError("Native GGUF decoding requires supported encoding and complete UINT8 rows.")
    k = weight.shape[1] // block_bytes * block_elements(encoding)
    if logical_k is not None and k != logical_k:
        raise EvaluationError(f"Native GGUF logical K mismatch: activation {logical_k}, weight {k}.")
    blocks = weight.contiguous().reshape(weight.shape[0], -1, block_bytes)
    if encoding == "Q6_K":
        position = torch.arange(256, device=weight.device)
        half, part, lane = position // 128, position % 128 // 32, position % 32
        low = blocks[..., half * 64 + (part % 2) * 32 + lane].long()
        high = blocks[..., 128 + half * 32 + lane].long()
        codes = ((low >> (4 * (part // 2))) & 15) | (((high >> (2 * part)) & 3) << 4)
        scales = blocks[..., 192 + position // 16].view(torch.int8).float()
        d = blocks[..., 208:210].contiguous().view(torch.float16).float()
        return ((d * scales) * (codes - 32).float()).reshape(weight.shape[0], k)
    d = blocks[..., :2].contiguous().view(torch.float16).float()
    if encoding == "Q8_0":
        return (d * blocks[..., 2:].view(torch.int8).float()).reshape(weight.shape[0], k)
    if encoding == "Q4_0":
        packed = blocks[..., 2:].long()
        # GGML packs features 0..15 in the low nibbles and 16..31 in the high.
        codes = torch.cat((packed & 15, packed >> 4), dim=-1)
        return (d * (codes.float() - 8)).reshape(weight.shape[0], k)
    if encoding == "Q4_1":
        minimum = blocks[..., 2:4].contiguous().view(torch.float16).float()
        packed = blocks[..., 4:].long()
        codes = torch.cat((packed & 15, packed >> 4), dim=-1)
        return (d * codes.float() + minimum).reshape(weight.shape[0], k)
    if encoding == "Q5_0":
        # d (2) | qh[4] (top bit of every 32-wide group) | qs[16] nibbles.
        packed = blocks[..., 6:].long()
        codes = torch.cat((packed & 15, packed >> 4), dim=-1)
        feature = torch.arange(32, device=weight.device)
        high = (blocks[..., 2 + feature // 8].long() >> feature % 8) & 1
        return (d * ((codes | (high << 4)).float() - 16)).reshape(weight.shape[0], k)
    if encoding == "Q8_0":
        payload = blocks[..., 2:].contiguous().view(torch.int8).float()
        return (d * payload).reshape(weight.shape[0], k)
    if encoding == "Q6_K":
        # ql holds the first 64 low nibbles, then 64 high nibbles, per 128
        # features; qh supplies the upper two bits of each code. d is the
        # trailing half, after the sixteen signed scales.
        delta = blocks[..., 208:210].contiguous().view(torch.float16).float()
        feature = torch.arange(256, device=weight.device)
        half, rest = feature // 128, feature % 128
        sub, lane = rest // 32, rest % 32
        low = (blocks[..., half * 64 + (sub % 2) * 32 + lane] >> (4 * (sub // 2))) & 15
        high = (blocks[..., 128 + half * 32 + lane] >> (2 * sub)) & 3
        code = (low.long() | (high.long() << 4)) - 32
        scales = blocks[..., 192:208].contiguous().view(torch.int8).float()[..., feature // 16]
        return ((delta * scales) * code.float()).reshape(weight.shape[0], k)
    group = torch.arange(8, device=weight.device)
    if encoding == "IQ4_XS":
        low = (blocks[..., 4:8].long()[..., group // 2] >> (4 * (group % 2))) & 15
        high_word = blocks[..., 2].long() | (blocks[..., 3].long() << 8)
        high = (high_word[..., None] >> (2 * group)) & 3
        scales = (low | (high << 4)) - 32
        packed = blocks[..., 8:].long().reshape(*blocks.shape[:2], 8, 16)
        codes = torch.cat((packed & 15, packed >> 4), dim=-1)
        values = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113], device=weight.device, dtype=torch.float32)
        decoded = (d * scales.float())[..., None] * values[codes]
    else:
        scales = blocks[..., 4:16].long()
        a, b, c = (scales[..., offset + group % 4] for offset in (0, 4, 8))
        scale = torch.where(group < 4, a & 63, (c & 15) | ((a >> 2) & 48))
        minimum = torch.where(group < 4, b & 63, (c >> 4) | ((b >> 2) & 48))
        packed = blocks[..., 16:].long().reshape(*blocks.shape[:2], 4, 32)[..., group // 2, :]
        codes = (packed >> (4 * (group % 2))[:, None]) & 15
        dmin = blocks[..., 2:4].contiguous().view(torch.float16).float()
        decoded = (d * scale.float())[..., None] * codes.float() - (dmin * minimum.float())[..., None]
    return decoded.reshape(weight.shape[0], k)


def native_linear(value, weight, encoding, *, output_dtype=None):
    from flagmega.ir.ops.math._block_scaled import _torch
    torch = _torch()
    decoded = decode_native_rows(weight, encoding, logical_k=value.shape[-1])
    result = torch.matmul(value.float(), decoded.transpose(0, 1))
    return result.to(output_dtype or value.dtype)
