# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Fused decode-1 MoE over native GGUF packed expert weights."""

from typing import Mapping, Sequence

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of
from flagmega.ir.model import DistributedType, IRType, Node, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, BLOCK_ELEMENTS
from flagmega.ir.types import DType
from flagmega.ir.type_pattern import has_rank, is_tensor


@op_definition(
    "nn.quantized_moe_decode",
    namespace="nn",
    functional_name="quantized_moe_decode",
    display_name="NN.QuantizedMoeDecode",
)
class QuantizedMoeDecode(OpDefinition):
    """Softmax top-k routing plus packed expert GLUs for one decoded token.

    The expert banks stay single 3D UINT8 nodes (physical byte layout); the
    expert stride arithmetic lives in the native kernel, not the IR.
    """

    value = input_parameter(is_tensor() & has_rank(2))
    router_weight = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter(is_tensor() & has_rank(3))
    up_weight = input_parameter(is_tensor() & has_rank(3))
    down_weight = input_parameter(is_tensor() & has_rank(3))
    top_k = attribute_parameter()
    activation = attribute_parameter(default="silu")
    gate_weight_encoding = attribute_parameter(default=None)
    up_weight_encoding = attribute_parameter(default=None)
    down_weight_encoding = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        values = {"top_k": attrs["top_k"]}
        if isinstance(values["top_k"], bool) or not isinstance(values["top_k"], int) or values["top_k"] <= 0:
            raise IRSchemaError("QuantizedMoeDecode top_k must be a positive integer.")
        if attrs["activation"] != "silu":
            raise IRSchemaError("QuantizedMoeDecode currently supports only SiLU.")
        for name in ("gate_weight_encoding", "up_weight_encoding", "down_weight_encoding"):
            encoding = attrs.get(name)
            if encoding is None or encoding not in BLOCK_BYTES:
                raise IRSchemaError(f"QuantizedMoeDecode {name} must name a supported GGUF encoding.")
            values[name] = encoding
        return values

    @classmethod
    def _logical_width(cls, weight: IRType, encoding: str) -> int:
        bytes_per_row = weight.shape[2].fixed_value
        block = BLOCK_BYTES[encoding]
        if bytes_per_row % block:
            raise IRSchemaError(
                f"QuantizedMoeDecode {encoding} expert rows must contain whole {block}-byte blocks."
            )
        return bytes_per_row // block * BLOCK_ELEMENTS[encoding]

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value_type = cls.value.type_of(inputs)
        value = tensor_of(value_type)
        router = tensor_of(cls.router_weight.type_of(inputs))
        gate = tensor_of(cls.gate_weight.type_of(inputs))
        up = tensor_of(cls.up_weight.type_of(inputs))
        down = tensor_of(cls.down_weight.type_of(inputs))
        if value.shape[0].fixed_value != 1:
            raise IRSchemaError("QuantizedMoeDecode serves decode-1 and requires exactly one token row.")
        experts = gate.shape[0].fixed_value
        if (up.shape[0].fixed_value != experts or down.shape[0].fixed_value != experts
                or router.shape[0].fixed_value != experts):
            raise IRSchemaError("QuantizedMoeDecode expert banks and router must agree on expert count.")
        if router.dtype != DType.FLOAT32 or router.shape[1].fixed_value != value.shape[1].fixed_value:
            raise IRSchemaError("QuantizedMoeDecode router must be FP32 with the hidden size as K.")
        if gate.dtype != DType.UINT8 or up.dtype != DType.UINT8 or down.dtype != DType.UINT8:
            raise IRSchemaError("QuantizedMoeDecode expert weights require packed UINT8 storage.")
        if up.shape != gate.shape:
            raise IRSchemaError("QuantizedMoeDecode gate/up expert banks must share shape.")
        hidden = cls._logical_width(gate, attrs["gate_weight_encoding"])
        intermediate = gate.shape[1].fixed_value
        if up.shape[1].fixed_value != intermediate or down.shape[1].fixed_value != value.shape[1].fixed_value:
            raise IRSchemaError("QuantizedMoeDecode down expert bank must map intermediate to hidden.")
        if hidden != value.shape[1].fixed_value:
            raise IRSchemaError("QuantizedMoeDecode expert gate/up K must equal the hidden size.")
        if (cls._logical_width(up, attrs["up_weight_encoding"]) != hidden
                or cls._logical_width(down, attrs["down_weight_encoding"]) != intermediate):
            raise IRSchemaError("QuantizedMoeDecode expert encodings must match their bank widths.")
        if attrs["top_k"] > experts:
            raise IRSchemaError("QuantizedMoeDecode top_k cannot exceed the expert bank.")
        result = tensor_type(value.dtype, (1, hidden))
        operand_types = (
            value_type, cls.router_weight.type_of(inputs), cls.gate_weight.type_of(inputs),
            cls.up_weight.type_of(inputs), cls.down_weight.type_of(inputs),
        )
        placement = placement_of(*operand_types)
        if placement is None:
            if any(isinstance(kind, DistributedType) for kind in operand_types):
                raise IRSchemaError(
                    "QuantizedMoeDecode requires every tensor operand to name one placement."
                )
            return result
        if not all(isinstance(kind, DistributedType) for kind in operand_types):
            raise IRSchemaError("QuantizedMoeDecode requires every tensor operand to name one placement.")
        if any(not all_broadcast(kind) or kind.partial is not None for kind in operand_types):
            # Routing reads the whole expert bank, so only broadcast rows are legal.
            raise IRSchemaError("QuantizedMoeDecode decode-1 operands must be broadcast distributed.")
        return broadcast_ir_type(result, placement)

    @classmethod
    def evaluate(cls, node, arguments, context):
        return quantized_moe_decode(
            value=cls.value.read(arguments),
            router_weight=cls.router_weight.read(arguments),
            gate_weight=cls.gate_weight.read(arguments),
            up_weight=cls.up_weight.read(arguments),
            down_weight=cls.down_weight.read(arguments),
            attrs=node.attrs,
            torch=context.torch,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(flops=None, bytes_read=None, bytes_written=tensor_nbytes(node.type),
                      notes=("fused-top-k-moe",))


def _decode_bank(weight, encoding, torch):
    from flagmega.ir.ops.math._quantized import decode_native_rows
    experts, rows, row_bytes = (int(size) for size in weight.shape)
    flat = weight.reshape(experts * rows, row_bytes)
    decoded = decode_native_rows(flat, encoding)
    return decoded.reshape(experts, rows, decoded.shape[1])


def quantized_moe_decode(*, value, router_weight, gate_weight, up_weight, down_weight, attrs, torch=None):
    torch = torch or _torch()
    top_k = int(attrs["top_k"])
    wide = value.float()
    logits = torch.matmul(wide, router_weight.float().transpose(0, 1))
    probabilities = torch.softmax(logits, dim=-1)
    scores, ids = torch.topk(probabilities, top_k, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    gate_bank = _decode_bank(gate_weight, attrs["gate_weight_encoding"], torch)
    up_bank = _decode_bank(up_weight, attrs["up_weight_encoding"], torch)
    down_bank = _decode_bank(down_weight, attrs["down_weight_encoding"], torch)
    output = torch.zeros((1, down_bank.shape[1]), dtype=torch.float32)
    for slot in range(top_k):
        expert = int(ids[0, slot])
        gate = torch.matmul(wide, gate_bank[expert].transpose(0, 1))
        up = torch.matmul(wide, up_bank[expert].transpose(0, 1))
        activated = torch.nn.functional.silu(gate) * up
        projection = torch.matmul(activated, down_bank[expert].transpose(0, 1))
        output = output + float(scores[0, slot]) * projection
    return output.to(value.dtype)


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("QuantizedMoeDecode evaluation requires PyTorch.") from error
    return torch


__all__ = ["QuantizedMoeDecode", "quantized_moe_decode"]
