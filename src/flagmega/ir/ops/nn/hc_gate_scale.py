# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 hyper-connection gate scale: one kernel for the gated outer product.

The explicit chain -- sigmoid on the (tokens, hc) inject, a doubling multiply,
two broadcast materializations, and the (tokens, hc, e) elementwise multiply --
spends its whole budget on launches and materialized broadcasts.  One operation
reads the two small operands and broadcasts inside the kernel:

    sig   = round_bf16(sigmoid(f32(inject[t, j])))
    gate  = round_bf16(f32(sig) * 2)
    out[t, j, k] = round_bf16(f32(gate) * f32(value[t, k]))

Every rounding matches the explicit chain bit for bit, so results are
unchanged; only qwen4's importer emits this operation.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.core.model import DistributedType, IRType, Node, SBP, TensorType
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_elements,
    tensor_nbytes,
)
from flagmega.ir.types.type_pattern import has_rank, is_tensor


@op_definition(
    "nn.hc_gate_scale",
    namespace="nn",
    functional_name="hc_gate_scale",
    display_name="NN.HcGateScale",
)
class HcGateScale(OpDefinition):
    inject = input_parameter(is_tensor() & has_rank(2))
    value = input_parameter(is_tensor() & has_rank(2))
    gate_multiplier = attribute_parameter(default=2.0)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        multiplier = attrs.get("gate_multiplier", 2.0)
        if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)):
            raise IRSchemaError("HcGateScale gate_multiplier must be a number.")
        multiplier = float(multiplier)
        if multiplier <= 0:
            raise IRSchemaError("HcGateScale gate_multiplier must be positive.")
        return {**attrs, "gate_multiplier": multiplier}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        inject_source = cls.inject.type_of(inputs)
        value_source = cls.value.type_of(inputs)
        inject = tensor_of(inject_source)
        value = tensor_of(value_source)
        if inject.rank != 2 or value.rank != 2:
            raise IRSchemaError("HcGateScale inject and value must be rank two.")
        if inject.dtype != value.dtype:
            raise IRSchemaError("HcGateScale inject and value must share a dtype.")
        tokens = inject.shape[0]
        if tokens != value.shape[0]:
            raise IRSchemaError("HcGateScale inject and value must share the token axis.")
        streams = inject.shape[1]
        if not streams.is_fixed:
            raise IRSchemaError("HcGateScale inject needs a fixed stream axis.")
        output = TensorType(value.dtype, (tokens, streams, value.shape[1]))
        if not isinstance(inject_source, DistributedType):
            return output
        if not isinstance(value_source, DistributedType):
            raise IRSchemaError("HcGateScale requires both operands to be distributed tensors.")
        placement = inject_source.placement
        if value_source.placement != placement:
            raise IRSchemaError("HcGateScale operand placements must be equal.")
        for source in (inject_source, value_source):
            if source.partial is not None or any(policy != SBP.broadcast() for policy in source.axis_policies):
                raise IRSchemaError("HcGateScale requires broadcast operands.")
        return DistributedType(output, tuple(SBP.broadcast() for _ in output.shape), placement)

    @classmethod
    def evaluate(cls, node, arguments, context):
        inject = cls.inject.read(arguments)
        value = cls.value.read(arguments)
        multiplier = float(node.attrs.get("gate_multiplier", 2.0))
        sigmoid = context.torch.sigmoid(inject.float()).to(inject.dtype)
        gate = (sigmoid.float() * multiplier).to(inject.dtype)
        output = gate.float().unsqueeze(-1) * value.float().unsqueeze(-2)
        return output.to(value.dtype)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        elements = tensor_elements(tensor_of(node.type))
        return OpCost(
            flops=None if elements is None else elements * 6,
            bytes_written=tensor_nbytes(tensor_of(node.type)),
            notes=("hc-gate-scale", ),
        )


__all__ = ["HcGateScale"]
