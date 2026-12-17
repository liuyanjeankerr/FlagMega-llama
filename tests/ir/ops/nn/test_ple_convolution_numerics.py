# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dilated PLE convolution taps, history shift, and SiLU are one IR contract."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn._ple_state import PleStateConfig, create_ple_state
from flagmega.ir.ops.nn.ple_convolution import PleConvolution
from tests.ir.ops.primitive_helpers import primitive_module


def _module(tokens=5, channels=16, kernel=4, dilation=3, weight_rank=3, history=None, layers=1):
    history = (kernel - 1) * dilation if history is None else history
    config = PleStateConfig(num_layers=layers, channels=channels, history=history)
    weight_shape = (channels, 1, kernel) if weight_rank == 3 else (channels, kernel)
    types = (fm.tensor_type("bfloat16", (tokens, channels)), config.ref_type,
             fm.tensor_type("bfloat16", weight_shape))
    return primitive_module(PleConvolution, types, conv_kernel_size=kernel, dilation=dilation), config


@pytest.mark.parametrize("kernel,dilation", [(2, 1), (4, 1), (4, 3), (3, 2)])
def test_dilated_taps_shift_and_silu_match_explicit_oracle(kernel, dilation):
    module, config = _module(kernel=kernel, dilation=dilation)
    generator = torch.Generator().manual_seed(214)
    tokens, channels = 5, config.channels
    normalized = torch.randn((tokens, channels), generator=generator).bfloat16()
    weight = torch.randn((channels, 1, kernel), generator=generator).bfloat16()
    history = torch.randn((config.history, channels), generator=generator).float()
    state = create_ple_state(config)
    state.update_history_layer(history)
    expected = []
    for current in normalized:
        window = torch.cat((history, current[None, :].float()), dim=0)
        history = window[1:]
        value = torch.zeros(channels)
        for k in range(kernel):
            row = window[-1 - (kernel - 1 - k) * dilation]
            value = (value.double() + (row * weight[:, 0, k].float()).double()).float()
        expected.append(torch.nn.functional.silu(value).bfloat16())
    (actual, returned_state), = TorchEvaluator(DictWeightResolver({})).run(
        module, {"normalized": normalized, "state": state, "conv_weight": weight})
    torch.testing.assert_close(actual, torch.stack(expected), rtol=0, atol=2e-6)
    torch.testing.assert_close(state.history_layer(), history, rtol=0, atol=0)
    assert returned_state is state


def test_zero_history_shifts_in_normalized_rows():
    module, config = _module(tokens=5, kernel=4, dilation=3)
    normalized = torch.arange(5 * config.channels, dtype=torch.bfloat16).reshape(5, config.channels)
    weight = torch.zeros((config.channels, 1, 4), dtype=torch.bfloat16)
    state = create_ple_state(config)
    (_, returned), = TorchEvaluator(DictWeightResolver({})).run(
        module, {"normalized": normalized, "state": state, "conv_weight": weight})
    expected = torch.cat((torch.zeros((config.history - 5, config.channels)), normalized.float()), dim=0)
    torch.testing.assert_close(state.history_layer(), expected, rtol=0, atol=0)
    assert returned is state


def test_checkpoint_rank3_and_rank2_weights_agree():
    generator = torch.Generator().manual_seed(7)
    normalized = torch.randn((3, 16), generator=generator).bfloat16()
    weight2 = torch.randn((16, 4), generator=generator).bfloat16()
    weight3 = weight2[:, None, :]
    outputs = []
    for rank, weight in ((2, weight2), (3, weight3)):
        module, config = _module(tokens=3, kernel=4, dilation=3, weight_rank=rank)
        state = create_ple_state(config)
        (actual, _), = TorchEvaluator(DictWeightResolver({})).run(
            module, {"normalized": normalized, "state": state, "conv_weight": weight})
        outputs.append(actual)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


@pytest.mark.parametrize("attrs,match", [({"kernel": 1, "history": 9}, "conv_kernel_size"),
                                         ({"dilation": 0, "history": 9}, "dilation")])
def test_invalid_kernel_or_dilation_is_rejected(attrs, match):
    with pytest.raises(IRSchemaError, match=match):
        _module(**attrs)


def test_channel_mismatch_is_rejected():
    config = PleStateConfig(1, 16, 9)
    types = (fm.tensor_type("bfloat16", (3, 8)), config.ref_type, fm.tensor_type("bfloat16", (16, 1, 4)))
    with pytest.raises(IRSchemaError, match="channels"):
        primitive_module(PleConvolution, types, conv_kernel_size=4, dilation=3)


@pytest.mark.parametrize("history,layers", [(8, 1), (10, 1), (9, 2)])
def test_state_shape_mismatch_is_rejected(history, layers):
    with pytest.raises(IRSchemaError):
        _module(history=history, layers=layers)


def test_python_resume_preserves_semantics():
    module, _ = _module()
    namespace = {}
    exec(fm.module_source(module), namespace)
    assert namespace["MODULE"].semantic_hash == module.semantic_hash