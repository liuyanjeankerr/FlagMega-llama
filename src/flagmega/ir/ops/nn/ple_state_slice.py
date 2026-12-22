# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A one-layer, non-owning view of persistent PLE convolution history state.

The dynamic layer operand is part of the reusable decoder ABI. The result
field aliases the input field: field byte offset equals layer_id times the
field's single-layer byte size. Lowering must preserve this view, not
allocate or copy new state. This op itself does not read/write field data.
"""

from dataclasses import replace

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DType, RefType, TensorType, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, ParameterKind, input_parameter, op_definition
from flagmega.ir.ops.nn._ple_state import PleState
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition("nn.ple_state_slice", namespace="nn", functional_name="ple_state_slice",
               display_name="NN.PleStateSlice")
class PleStateSlice(OpDefinition):
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE, memory_effect=MemoryEffect.NONE)
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    reference_view_input_parameters = (state,)

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.state.type_of(inputs)
        if source.name != "qwen4_ple_state":
            raise IRSchemaError("PleStateSlice requires a configured PLE state reference.")
        fields = dict(source.fields)
        if set(fields) != {"history"}:
            raise IRSchemaError("PleStateSlice requires a history field.")
        field = fields["history"]
        if (not isinstance(field, TensorType) or field.rank != 3
                or field.dtype != DType.FLOAT32
                or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in field.shape)):
            raise IRSchemaError("PleStateSlice history requires the static F32 state ABI.")
        result = tensor_type(field.dtype, (1, *field.shape[1:]), layout=field.layout)
        return RefType(source.name, (("history", result),))

    @classmethod
    def evaluate(cls, node, arguments, context):
        state = cls.state.read(arguments)
        if not isinstance(state, PleState):
            raise EvaluationError("PleStateSlice requires PleState backing.")
        layer_id = int(cls.layer_id.read(arguments).item())
        state._validate_layer(layer_id)
        return PleState(state.history[layer_id:layer_id + 1],
                        replace(state.config, num_layers=1))

    @classmethod
    def cost(cls, node):
        return OpCost(flops=0, bytes_read=0, bytes_written=0, notes=("non-owning-state-layer-view", ))


__all__ = ["PleStateSlice"]
