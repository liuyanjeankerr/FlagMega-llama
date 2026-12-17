# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.ops.nn._ple_state import PleStateConfig, create_ple_state


def config():
    return PleStateConfig(num_layers=2, channels=16, history=9)


def test_create_ple_state_is_zeroed_f32_history():
    c = config()
    state = create_ple_state(c)
    state.validate()
    assert state.history.dtype == torch.float32
    assert tuple(state.history.shape) == (2, 9, 16)
    assert torch.all(state.history == 0)
    assert c.ref_type.name == "qwen4_ple_state"
    assert dict(c.ref_type.fields)["history"].shape == c.history_type().shape


def test_clone_is_independent():
    state = create_ple_state(config())
    clone = state.clone()
    clone.history.fill_(3)
    assert torch.all(state.history == 0)


def test_history_layer_roundtrip_and_bounds():
    state = create_ple_state(config())
    value = torch.arange(9 * 16, dtype=torch.float32).reshape(9, 16)
    state.update_history_layer(value, 1)
    torch.testing.assert_close(state.history_layer(1), value, rtol=0, atol=0)
    assert torch.all(state.history_layer(0) == 0)
    with pytest.raises(EvaluationError, match="outside"):
        state.history_layer(2)
    with pytest.raises(EvaluationError, match="shape"):
        state.update_history_layer(torch.zeros(9, 8))


@pytest.mark.parametrize("field,value", [("num_layers", 0), ("channels", -1), ("history", 0),
                                         ("num_layers", True), ("channels", 2.0)])
def test_config_rejects_non_positive_or_non_integer_dimensions(field, value):
    with pytest.raises(IRSchemaError, match=field):
        PleStateConfig(**{**{"num_layers": 2, "channels": 16, "history": 9}, field: value})


def test_ref_slice_aliases_one_layer():
    state = create_ple_state(config())
    view = state.__flagmega_ref_slice__(1)
    assert view.config == PleStateConfig(1, 16, 9)
    assert view.history.untyped_storage().data_ptr() == state.history.untyped_storage().data_ptr()
    view.update_history_layer(torch.full((9, 16), 5.))
    assert torch.all(state.history_layer(1) == 5)
    assert torch.all(state.history_layer(0) == 0)
    with pytest.raises(EvaluationError, match="outside"):
        state.__flagmega_ref_slice__(2)