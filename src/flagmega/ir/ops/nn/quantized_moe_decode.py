# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused decode-1 MoE over native GGUF packed expert weights."""

from typing import Mapping, Sequence

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of
from flagmega.ir.core.model import DistributedType, IRType, Node, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.formats.quantized import BLOCK_BYTES, BLOCK_ELEMENTS, matrix_width
from flagmega.ir.types import DType
from flagmega.ir.types.type_pattern import has_rank, is_tensor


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
        if value.shape[0].fixed_value < 1:
            raise IRSchemaError("QuantizedMoeDecode needs at least one token row (decode: 1, prefill: N, each routed independently).")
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
        result = tensor_type(value.dtype, (value.shape[0].fixed_value, hidden))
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


@op_definition(
    "nn.quantized_moe_shared_decode",
    namespace="nn",
    functional_name="quantized_moe_shared_decode",
    display_name="NN.QuantizedMoeSharedDecode",
)
class QuantizedMoeSharedDecode(OpDefinition):
    """``quantized_moe_decode`` plus the always-active sigmoid-gated shared expert.

    The result is ``bf16(routed + shared)`` where ``shared`` keeps every BF16
    boundary of the unfused graph it replaces: ``bf16(silu(G x) * (U x))``,
    the gate ``bf16(sigmoid(bf16(x . s)))``, their BF16 product, and the BF16
    down projection.  The shared expert shares the routed kernel's phases, so
    no separate kernel events or barriers run for it.
    """

    value = input_parameter(is_tensor() & has_rank(2))
    router_weight = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter(is_tensor() & has_rank(3))
    up_weight = input_parameter(is_tensor() & has_rank(3))
    down_weight = input_parameter(is_tensor() & has_rank(3))
    shared_gate_weight = input_parameter(is_tensor() & has_rank(2))
    shared_up_weight = input_parameter(is_tensor() & has_rank(2))
    shared_down_weight = input_parameter(is_tensor() & has_rank(2))
    shared_gate_row = input_parameter(is_tensor() & has_rank(2))
    top_k = attribute_parameter()
    activation = attribute_parameter(default="silu")
    gate_weight_encoding = attribute_parameter(default=None)
    up_weight_encoding = attribute_parameter(default=None)
    down_weight_encoding = attribute_parameter(default=None)
    shared_gate_weight_encoding = attribute_parameter(default=None)
    shared_up_weight_encoding = attribute_parameter(default=None)
    shared_down_weight_encoding = attribute_parameter(default=None)

    _ENCODINGS = ("gate_weight_encoding", "up_weight_encoding", "down_weight_encoding",
                  "shared_gate_weight_encoding", "shared_up_weight_encoding", "shared_down_weight_encoding")

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        values = {"top_k": attrs["top_k"]}
        if isinstance(values["top_k"], bool) or not isinstance(values["top_k"], int) or values["top_k"] <= 0:
            raise IRSchemaError("QuantizedMoeSharedDecode top_k must be a positive integer.")
        if attrs["activation"] != "silu":
            raise IRSchemaError("QuantizedMoeSharedDecode currently supports only SiLU.")
        for name in cls._ENCODINGS:
            encoding = attrs.get(name)
            if encoding is None or encoding not in BLOCK_BYTES:
                raise IRSchemaError(f"QuantizedMoeSharedDecode {name} must name a supported GGUF encoding.")
            values[name] = encoding
        if values["shared_gate_weight_encoding"] != values["shared_up_weight_encoding"]:
            raise IRSchemaError("QuantizedMoeSharedDecode shared gate/up encodings must match.")
        return values

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        routed_inputs = tuple(inputs[:5])
        routed_attrs = {name: attrs[name] for name in ("top_k", "gate_weight_encoding", "up_weight_encoding",
                                                       "down_weight_encoding")}
        routed_attrs["activation"] = attrs.get("activation", "silu")
        result = QuantizedMoeDecode.infer_type(routed_inputs, routed_attrs)
        value = tensor_of(cls.value.type_of(inputs))
        hidden = value.shape[1].fixed_value
        shared_gate = tensor_of(cls.shared_gate_weight.type_of(inputs))
        shared_up = tensor_of(cls.shared_up_weight.type_of(inputs))
        shared_down = tensor_of(cls.shared_down_weight.type_of(inputs))
        gate_row = tensor_of(cls.shared_gate_row.type_of(inputs))
        if any(weight.dtype != DType.UINT8 for weight in (shared_gate, shared_up, shared_down)):
            raise IRSchemaError("QuantizedMoeSharedDecode shared expert weights require packed UINT8 storage.")
        if shared_up.shape != shared_gate.shape:
            raise IRSchemaError("QuantizedMoeSharedDecode shared gate/up weights must share shape.")
        shared_intermediate = shared_gate.shape[0].fixed_value
        if matrix_width(shared_gate, attrs["shared_gate_weight_encoding"]).fixed_value != hidden:
            raise IRSchemaError("QuantizedMoeSharedDecode shared gate/up K must equal the hidden size.")
        if (shared_down.shape[0].fixed_value != hidden
                or matrix_width(shared_down, attrs["shared_down_weight_encoding"]).fixed_value
                != shared_intermediate):
            raise IRSchemaError("QuantizedMoeSharedDecode shared down must map shared intermediate to hidden.")
        if gate_row.dtype != DType.BFLOAT16 or tuple(dim.fixed_value for dim in gate_row.shape) != (1, hidden):
            raise IRSchemaError("QuantizedMoeSharedDecode shared gate row must be BF16 [1, hidden].")
        shared_types = tuple(parameter.type_of(inputs) for parameter in (
            cls.shared_gate_weight, cls.shared_up_weight, cls.shared_down_weight, cls.shared_gate_row))
        distributed = tuple(isinstance(kind, DistributedType) for kind in shared_types)
        if isinstance(result, DistributedType):
            if not all(distributed) or any(not all_broadcast(kind) or kind.partial is not None
                                           for kind in shared_types):
                raise IRSchemaError("QuantizedMoeSharedDecode decode-1 operands must be broadcast distributed.")
        elif any(distributed):
            raise IRSchemaError("QuantizedMoeSharedDecode requires every tensor operand to name one placement.")
        return result

    @classmethod
    def evaluate(cls, node, arguments, context):
        return quantized_moe_shared_decode(
            value=cls.value.read(arguments),
            router_weight=cls.router_weight.read(arguments),
            gate_weight=cls.gate_weight.read(arguments),
            up_weight=cls.up_weight.read(arguments),
            down_weight=cls.down_weight.read(arguments),
            shared_gate_weight=cls.shared_gate_weight.read(arguments),
            shared_up_weight=cls.shared_up_weight.read(arguments),
            shared_down_weight=cls.shared_down_weight.read(arguments),
            shared_gate_row=cls.shared_gate_row.read(arguments),
            attrs=node.attrs,
            context=context,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(flops=None, bytes_read=None, bytes_written=tensor_nbytes(node.type),
                      notes=("fused-top-k-moe", "shared-expert"))


def packed_expert_layout(hidden, intermediate, gate_encoding, down_encoding):
    """Byte geometry of one packed expert: I rows of (gate_i | up_i), then H down rows."""
    gate_row = hidden // BLOCK_ELEMENTS[gate_encoding] * BLOCK_BYTES[gate_encoding]
    down_row = intermediate // BLOCK_ELEMENTS[down_encoding] * BLOCK_BYTES[down_encoding]
    down_offset = intermediate * 2 * gate_row
    return gate_row, down_row, down_offset, down_offset + hidden * down_row


def unpack_expert_bank(bank, hidden, intermediate, gate_encoding, down_encoding):
    """Inverse of the packed layout: the three GGUF banks as [E, rows, row_bytes] views."""
    gate_row, down_row, down_offset, expert_bytes = packed_expert_layout(hidden, intermediate, gate_encoding,
                                                                         down_encoding)
    experts = int(bank.shape[0])
    gate_up = bank[:, :down_offset].reshape(experts, intermediate, 2, gate_row)
    down = bank[:, down_offset:expert_bytes].reshape(experts, hidden, down_row)
    return gate_up[:, :, 0, :], gate_up[:, :, 1, :], down


@op_definition(
    "nn.quantized_moe_packed_shared_decode",
    namespace="nn",
    functional_name="quantized_moe_packed_shared_decode",
    display_name="NN.QuantizedMoePackedSharedDecode",
)
class QuantizedMoePackedSharedDecode(OpDefinition):
    """``quantized_moe_shared_decode`` over one packed expert bank.

    ``expert_bank`` is UINT8 ``[experts, expert_bytes]``; expert ``e`` stores
    its I gate/up row pairs interleaved (``gate_i | up_i``) followed by its H
    down rows, all in native GGUF block bytes.  The packing is a pure byte
    permutation done offline in the constant island, so the arithmetic and
    the result equal the separate-bank op exactly; only the streams change:
    one contiguous block per expert instead of three blocks ~150 MB apart.
    """

    value = input_parameter(is_tensor() & has_rank(2))
    router_weight = input_parameter(is_tensor() & has_rank(2))
    expert_bank = input_parameter(is_tensor() & has_rank(2))
    shared_gate_weight = input_parameter(is_tensor() & has_rank(2))
    shared_up_weight = input_parameter(is_tensor() & has_rank(2))
    shared_down_weight = input_parameter(is_tensor() & has_rank(2))
    shared_gate_row = input_parameter(is_tensor() & has_rank(2))
    top_k = attribute_parameter()
    intermediate_size = attribute_parameter()
    activation = attribute_parameter(default="silu")
    gate_weight_encoding = attribute_parameter(default=None)
    up_weight_encoding = attribute_parameter(default=None)
    down_weight_encoding = attribute_parameter(default=None)
    shared_gate_weight_encoding = attribute_parameter(default=None)
    shared_up_weight_encoding = attribute_parameter(default=None)
    shared_down_weight_encoding = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        values = QuantizedMoeSharedDecode.normalize_attrs(
            {key: value for key, value in attributes.items() if key != "intermediate_size"})
        intermediate = attributes.get("intermediate_size")
        if isinstance(intermediate, bool) or not isinstance(intermediate, int) or intermediate <= 0:
            raise IRSchemaError("QuantizedMoePackedSharedDecode intermediate_size must be a positive integer.")
        if values["gate_weight_encoding"] != values["up_weight_encoding"]:
            raise IRSchemaError("QuantizedMoePackedSharedDecode interleaves gate/up rows, so their encodings must match.")
        values["intermediate_size"] = intermediate
        return values

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value_type = cls.value.type_of(inputs)
        value = tensor_of(value_type)
        router = tensor_of(cls.router_weight.type_of(inputs))
        bank = tensor_of(cls.expert_bank.type_of(inputs))
        if value.shape[0].fixed_value < 1:
            raise IRSchemaError("QuantizedMoePackedSharedDecode needs at least one token row (decode: 1, prefill: N, each routed independently).")
        hidden = value.shape[1].fixed_value
        intermediate = attrs["intermediate_size"]
        if router.dtype != DType.FLOAT32 or router.shape[1].fixed_value != hidden:
            raise IRSchemaError("QuantizedMoePackedSharedDecode router must be FP32 with the hidden size as K.")
        experts = router.shape[0].fixed_value
        if attrs["top_k"] > experts:
            raise IRSchemaError("QuantizedMoePackedSharedDecode top_k cannot exceed the expert bank.")
        for size, encoding in ((hidden, attrs["gate_weight_encoding"]), (intermediate, attrs["down_weight_encoding"])):
            if size % BLOCK_ELEMENTS[encoding]:
                raise IRSchemaError(f"QuantizedMoePackedSharedDecode {encoding} rows must be whole blocks.")
        *_, expert_bytes = packed_expert_layout(hidden, intermediate, attrs["gate_weight_encoding"],
                                                attrs["down_weight_encoding"])
        if bank.dtype != DType.UINT8 or tuple(dim.fixed_value for dim in bank.shape) != (experts, expert_bytes):
            raise IRSchemaError(
                f"QuantizedMoePackedSharedDecode expert bank must be UINT8 [{experts}, {expert_bytes}].")
        shared_gate = tensor_of(cls.shared_gate_weight.type_of(inputs))
        shared_up = tensor_of(cls.shared_up_weight.type_of(inputs))
        shared_down = tensor_of(cls.shared_down_weight.type_of(inputs))
        gate_row = tensor_of(cls.shared_gate_row.type_of(inputs))
        if any(weight.dtype != DType.UINT8 for weight in (shared_gate, shared_up, shared_down)):
            raise IRSchemaError("QuantizedMoePackedSharedDecode shared expert weights require packed UINT8 storage.")
        if shared_up.shape != shared_gate.shape:
            raise IRSchemaError("QuantizedMoePackedSharedDecode shared gate/up weights must share shape.")
        shared_intermediate = shared_gate.shape[0].fixed_value
        if matrix_width(shared_gate, attrs["shared_gate_weight_encoding"]).fixed_value != hidden:
            raise IRSchemaError("QuantizedMoePackedSharedDecode shared gate/up K must equal the hidden size.")
        if (shared_down.shape[0].fixed_value != hidden
                or matrix_width(shared_down, attrs["shared_down_weight_encoding"]).fixed_value
                != shared_intermediate):
            raise IRSchemaError("QuantizedMoePackedSharedDecode shared down must map shared intermediate to hidden.")
        if gate_row.dtype != DType.BFLOAT16 or tuple(dim.fixed_value for dim in gate_row.shape) != (1, hidden):
            raise IRSchemaError("QuantizedMoePackedSharedDecode shared gate row must be BF16 [1, hidden].")
        result = tensor_type(value.dtype, (value.shape[0].fixed_value, hidden))
        operand_types = tuple(parameter.type_of(inputs) for parameter in (
            cls.value, cls.router_weight, cls.expert_bank, cls.shared_gate_weight, cls.shared_up_weight,
            cls.shared_down_weight, cls.shared_gate_row))
        placement = placement_of(*operand_types)
        if placement is None:
            if any(isinstance(kind, DistributedType) for kind in operand_types):
                raise IRSchemaError("QuantizedMoePackedSharedDecode requires every tensor operand to name one placement.")
            return result
        if not all(isinstance(kind, DistributedType) for kind in operand_types):
            raise IRSchemaError("QuantizedMoePackedSharedDecode requires every tensor operand to name one placement.")
        if any(not all_broadcast(kind) or kind.partial is not None for kind in operand_types):
            raise IRSchemaError("QuantizedMoePackedSharedDecode decode-1 operands must be broadcast distributed.")
        return broadcast_ir_type(result, placement)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = cls.value.read(arguments)
        gate, up, down = unpack_expert_bank(cls.expert_bank.read(arguments), int(value.shape[1]),
                                            int(node.attrs["intermediate_size"]),
                                            node.attrs["gate_weight_encoding"], node.attrs["down_weight_encoding"])
        return quantized_moe_shared_decode(
            value=value,
            router_weight=cls.router_weight.read(arguments),
            gate_weight=gate,
            up_weight=up,
            down_weight=down,
            shared_gate_weight=cls.shared_gate_weight.read(arguments),
            shared_up_weight=cls.shared_up_weight.read(arguments),
            shared_down_weight=cls.shared_down_weight.read(arguments),
            shared_gate_row=cls.shared_gate_row.read(arguments),
            attrs=node.attrs,
            context=context,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(flops=None, bytes_read=None, bytes_written=tensor_nbytes(node.type),
                      notes=("fused-top-k-moe", "shared-expert", "packed-experts"))


def _decode_bank(weight, encoding, torch):
    from flagmega.ir.formats.quantized import decode_native_rows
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
    # each token row routes independently (decode: one row, prefill: N rows)
    output = torch.zeros((wide.shape[0], down_bank.shape[1]), dtype=torch.float32)
    for row in range(wide.shape[0]):
        token = wide[row:row + 1]
        for slot in range(top_k):
            expert = int(ids[row, slot])
            gate = torch.matmul(token, gate_bank[expert].transpose(0, 1))
            up = torch.matmul(token, up_bank[expert].transpose(0, 1))
            activated = torch.nn.functional.silu(gate) * up
            projection = torch.matmul(activated, down_bank[expert].transpose(0, 1))
            output[row:row + 1] = output[row:row + 1] + float(scores[row, slot]) * projection
    return output.to(value.dtype)


def quantized_moe_shared_decode(*, value, router_weight, gate_weight, up_weight, down_weight, shared_gate_weight,
                                shared_up_weight, shared_down_weight, shared_gate_row, attrs, context=None):
    """Reference: the unfused graph's op chain, boundary for boundary."""
    from flagmega.ir.formats.quantized import native_linear
    from flagmega.ir.ops.math.matmul import matmul_value
    torch = context.torch if context is not None else _torch()
    routed = quantized_moe_decode(value=value, router_weight=router_weight, gate_weight=gate_weight,
                                  up_weight=up_weight, down_weight=down_weight, attrs=attrs, torch=torch)
    # nn.matmul_glu (native): FP32 projections, one BF16 boundary after SiLU*up.
    gate = native_linear(value, shared_gate_weight, attrs["shared_gate_weight_encoding"], output_dtype=torch.float32)
    up = native_linear(value, shared_up_weight, attrs["shared_up_weight_encoding"], output_dtype=torch.float32)
    activated = (torch.nn.functional.silu(gate) * up).to(value.dtype)
    # math.matmul (BF16 out) -> math.sigmoid -> broadcast -> math.mul.
    if context is not None:
        signal = matmul_value(value, shared_gate_row.transpose(-2, -1), None, context)
    else:
        signal = (value @ shared_gate_row.transpose(-2, -1)).to(value.dtype)
    sigmoid = signal.float().sigmoid().to(value.dtype)
    gated = activated * sigmoid
    shared = native_linear(gated, shared_down_weight, attrs["shared_down_weight_encoding"])
    return routed + shared


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("QuantizedMoeDecode evaluation requires PyTorch.") from error
    return torch


__all__ = ["QuantizedMoeDecode", "QuantizedMoePackedSharedDecode", "QuantizedMoeSharedDecode",
           "packed_expert_layout", "quantized_moe_decode", "quantized_moe_shared_decode", "unpack_expert_bank"]
