# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn._ple_state import PleStateConfig, create_ple_state
from flagmega.ir.ops.nn.ple_state_slice import PleStateSlice
from tests.ir.ops.primitive_helpers import primitive_module


def config():
    return PleStateConfig(num_layers=3, channels=16, history=9)


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_state_slice_is_an_alias_of_exactly_one_layer(layer):
    c = config()
    module = primitive_module(PleStateSlice, (c.ref_type, fm.tensor_type("int32", ())))
    state = create_ple_state(c)
    view = TorchEvaluator(DictWeightResolver({})).run(
        module, {"state": state, "layer_id": torch.tensor(layer, dtype=torch.int32)})[0]
    assert view.config == replace(c, num_layers=1)
    assert view.history.untyped_storage().data_ptr() == state.history.untyped_storage().data_ptr()
    view.update_history_layer(torch.full((c.history, c.channels), 2.))
    for index in range(c.num_layers):
        assert torch.all(state.history_layer(index) == (2 if index == layer else 0))
    assert module.node_map["output"].type == view.config.ref_type


@pytest.mark.parametrize("layer", [-1, 3])
def test_state_slice_rejects_out_of_bounds_layer(layer):
    c = config()
    module = primitive_module(PleStateSlice, (c.ref_type, fm.tensor_type("int32", ())))
    with pytest.raises(EvaluationError, match="outside"):
        TorchEvaluator(DictWeightResolver({})).run(
            module, {"state": create_ple_state(c), "layer_id": torch.tensor(layer, dtype=torch.int32)})


def test_state_slice_python_resume_preserves_reference_type():
    module = primitive_module(PleStateSlice, (config().ref_type, fm.tensor_type("int32", ())))
    namespace = {}
    exec(fm.module_source(module), namespace)
    assert namespace["MODULE"].semantic_hash == module.semantic_hash


@pytest.mark.parametrize("state_type", [fm.RefType("opaque", ()), fm.RefType("qwen3_5_gated_delta_net_state", ())])
def test_state_slice_rejects_unconfigured_reference(state_type):
    with pytest.raises(IRSchemaError):
        primitive_module(PleStateSlice, (state_type, fm.tensor_type("int32", ())))