# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PLE gate: sigmoid(sign(s) * sqrt(max(|s|, epsilon)))."""

from typing import Mapping

from flagmega.errors import IRSchemaError
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.core.model import DistributedType
from flagmega.ir.ops.core import OpCost, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.pointwise import SameTypePointwiseOp
from flagmega.ir.types.type_pattern import is_tensor
from flagmega.ir.types import DType


@op_definition("nn.ple_gate", namespace="nn", functional_name="ple_gate", display_name="NN.PleGate")
class PleGate(SameTypePointwiseOp):
    const_evaluable = True
    value = input_parameter(is_tensor())
    floor_epsilon = attribute_parameter(default=1e-6)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        epsilon = float(attrs.get("floor_epsilon", 1e-6))
        if not epsilon > 0.0:
            raise IRSchemaError("PleGate floor_epsilon must be positive.")
        return {**attrs, "floor_epsilon": epsilon}

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = cls.value.type_of(inputs)
        if tensor_of(value).dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("PleGate requires scalar BF16/FP32 elements.")
        if isinstance(value, DistributedType) and value.partial is not None:
            raise IRSchemaError("PleGate requires materialized input.")
        return value

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = cls.value.read(arguments)
        epsilon = float(node.attrs.get("floor_epsilon", 1e-6))
        magnitude = value.float().abs().clamp(min=epsilon)
        return (torch_sign(value.float()) * magnitude.sqrt()).sigmoid().to(value.dtype)

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("ple-gate", ))


def torch_sign(x):
    return (x > 0).to(x.dtype) - (x < 0).to(x.dtype)


__all__ = ["PleGate"]
